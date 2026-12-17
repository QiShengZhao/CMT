"""Phase 2 Part 2 Step 2: E5 Quality-Robustness Pareto Curve & E6 3-Image-Seed Stability.

Evaluates strictly out-of-sample on balanced N=200 (Test indices 0..99 COCO + 500..599 ChartQA),
reusing gamma=0.25 / seed0 outputs already computed in Phase 2B Test=1,000:
  1. E5 Pareto Curve: gamma_vis in {0.12, 0.18, 0.25, 0.32} across A_fixed, v4_robust, v4_fidelity,
     plus Tree-Ring & Gaussian Shading operating points on the exact same 200 indices.
  2. E6 Multi-Image-Seed Stability: 3 independent image noise seeds (20261200, 30261200, 40261200)
     across no_wm, v4_robust, v4_fidelity reporting mean +/- std of fidelity, robustness,
     empirical null FPR, and out-of-sample E3 binding using frozen Val thresholds (0.2730, 0.5000).
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from cmltw.attacks.image_attacks import center_or_random_crop, jpeg_compress
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import (
    CalibratedMaxStoufferDetector,
    compute_visual_fm_z_scores,
    sidak_early_exit_threshold,
    sync_z_to_equiv_z,
)
from cmltw.eval import compute_auroc_and_tpr_at_fpr
from cmltw.watermark import ContrastiveBitBinder, DualLayerKeyManager, VisualFMInjector
from cmltw.watermark.external_baselines import score_gaussian_shading_z, score_tree_ring_z
from diagnose_showo2_fm import compute_spatial_fidelity
from run_stage_d1_large200 import compute_lpips_batch


DENSE_GRID = tuple(round(float(a), 2) for a in np.arange(1.0, 0.299, -0.05))


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _batched_early_exit_sync_vis_scores(lats: torch.Tensor, km: DualLayerKeyManager, is_crop: bool) -> list[float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, c, h, w = lats.shape
    c_bind = max(1, min(c - 1, int(round(c * 0.375))))
    c_base = c - c_bind
    g_base = torch.Generator(device="cpu").manual_seed(km.get_vis_base_seed(0) & ((1 << 63) - 1))
    pat_base = torch.randn((1, c_base, h, w), generator=g_base, dtype=torch.float32).to(device)

    m_dense = 0
    for area in DENSE_GRID:
        lin = math.sqrt(float(area))
        ch = max(4, min(h, int(round(h * lin))))
        cw = max(4, min(w, int(round(w * lin))))
        m_dense += (h - ch + 1) * (w - cw + 1)
    z_exit = sidak_early_exit_threshold(2.7119, m_dense, margin=0.08)

    def _eval_scale(xb: torch.Tensor, area: float) -> float:
        lin = math.sqrt(float(area))
        ch = max(4, min(h, int(round(h * lin))))
        cw = max(4, min(w, int(round(w * lin))))
        xr = xb if (ch == h and cw == w) else F.interpolate(xb, size=(ch, cw), mode="bilinear", align_corners=False)
        xr = (xr - xr.mean()) / (xr.std() + 1e-8)
        corr = F.conv2d(pat_base, xr) / math.sqrt(float(c_base * ch * cw))
        return float(corr.max().item())

    out_zs = []
    x_gpu = lats[:, :c_base].float().to(device)
    for i in range(x_gpu.shape[0]):
        xb = x_gpu[i : i + 1]
        z1 = _eval_scale(xb, 1.0)
        if not is_crop:
            out_zs.append(z1)
            continue
        if z1 >= z_exit:
            out_zs.append(sync_z_to_equiv_z(z1, m_dense))
            continue
        best_z = z1
        for area in DENSE_GRID[1:]:
            z = _eval_scale(xb, area)
            if z > best_z:
                best_z = z
        out_zs.append(sync_z_to_equiv_z(best_z, m_dense))
    return out_zs


def _tfm(img: Image.Image, atk: str, idx_global: int) -> Image.Image:
    if atk == "clean":
        return img
    if atk == "jpeg15":
        return jpeg_compress(img, 15)
    if atk == "crop50":
        return center_or_random_crop(img, 0.50, seed=202612 + idx_global)
    raise ValueError(atk)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-dir", default="outputs/v4_scale")
    ap.add_argument("--bs-gen", type=int, default=15)
    ap.add_argument("--bs-inv", type=int, default=30)
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda")

    v4 = Path(args.v4_dir)
    p2 = v4 / "phase2"
    t_dir = p2 / "test1000"
    par_dir = p2 / "pareto"
    ms_dir = p2 / "multiseed"
    par_dir.mkdir(parents=True, exist_ok=True)
    ms_dir.mkdir(parents=True, exist_ok=True)

    splits = _load_json(v4 / "splits.json")["splits"]
    all_test = [it for it in splits["test"] if it["domain"] == "coco_nat"][:500] + [
        it for it in splits["test"] if it["domain"] == "chartqa_sci"
    ][:500]
    sub_idx = list(range(0, 100)) + list(range(500, 600))
    n = len(sub_idx)
    sub_prompts = [all_test[i]["image_prompt"] for i in sub_idx]
    sub_domains = [all_test[i]["domain"] for i in sub_idx]

    ref_var_median = float(_load_json(v4 / "val_ref_stats.json")["val_ref_var_median"])
    val_gate = _load_json(v4 / "val500_gate_summary.json")
    tau_sp = float(val_gate["e3_binding"]["calibrated_three_state_thresholds"]["tau_spliced"])
    tau_in = float(val_gate["e3_binding"]["calibrated_three_state_thresholds"]["tau_intact"])

    tx = _load_json(p2 / "test1000_texts.json")
    orig_strs = [tx["funi_d45"][i]["txt"] for i in sub_idx]
    rew1_strs = [tx["funi_d45"][i]["rew1_txt"] for i in sub_idx]
    nowm_strs = [tx["no_wm"][i]["txt"] for i in sub_idx]
    zt_orig = np.array([tx["funi_d45"][i]["zt_orig"] for i in sub_idx], dtype=np.float32)
    zt_rew1 = np.array([tx["funi_d45"][i]["zt_rew1"] for i in sub_idx], dtype=np.float32)
    zt_nowm = np.array([tx["no_wm"][i]["zt"] for i in sub_idx], dtype=np.float32)
    r_text_vals = [float(tx["funi_d45"][i].get("wm_ratio", 0.55)) for i in sub_idx]

    emb_dict = torch.load(p2 / "test1000_text_hidden.pt", map_location="cpu", weights_only=True)
    b_ckpt = torch.load(v4 / "checkpoints/binder_v4_pure64.pt", map_location="cpu", weights_only=False)
    binder = ContrastiveBitBinder(input_dim=3072, hidden_dim=1024, out_bits=64)
    binder.load_state_dict(b_ckpt["state_dict"])
    binder.eval()

    sub_idx_t = torch.tensor(sub_idx, dtype=torch.long)
    sig_lookup: dict[str, int] = {}
    for s_list, e_key in [(orig_strs, "test_orig"), (rew1_strs, "test_rew1"), (nowm_strs, "test_nowm")]:
        vecs = emb_dict[e_key][sub_idx_t]
        for st, ev in zip(s_list, vecs):
            if st not in sig_lookup:
                sig_lookup[st] = binder.encode_sig_int(ev, text=None, hybrid_lex_bits=0)

    km = DualLayerKeyManager(master_key=b"cm-ltw-v4-master-key", lsh_bits=64, direct_bit_encoder=lambda s: sig_lookup[s])
    cfg_sens_sub = torch.load(t_dir / "cfg_sens_test1000.pt", map_location="cpu", weights_only=True)[sub_idx_t]

    sys_kwargs = {
        "A_fixed": dict(wm_mode="mid_velocity", spatial_ablation_mode="uniform"),
        "v4_robust": dict(wm_mode="mid_velocity", spatial_ablation_mode="uniform", adaptive_gain_ref=ref_var_median, gain_min=0.82, gain_max=1.30),
        "v4_fidelity": dict(wm_mode="mid_velocity", spatial_ablation_mode="heuristic_cfg", preserve_energy=True, norm_mode="l1", p_v_floor=0.70, adaptive_gain_ref=ref_var_median, gain_min=0.82, gain_max=1.30),
    }

    gammas = (0.12, 0.18, 0.32)  # 0.25 reused from test1000
    pareto_systems = ("A_fixed", "v4_robust", "v4_fidelity")
    pareto_attacks = [("clean", False), ("jpeg15", False), ("crop50", True)]

    extra_seeds = (30261200, 40261200)  # seed0=20261200 reused from test1000
    ms_systems = ("no_wm", "v4_robust", "v4_fidelity")
    ms_attacks = [("clean", False), ("jpeg15", False), ("crop50", True)]

    seed0_nowm_j15 = ms_dir / "seed_20261200" / "latents" / "no_wm__jpeg15.pt"
    # Check if GPU work needed
    need_gpu = (not seed0_nowm_j15.exists()) or any(
        len(list((par_dir / f"g_{g:.2f}" / "images" / s).glob("*.png"))) < n
        or any(not (par_dir / f"g_{g:.2f}" / "latents" / f"{s}__{atk}.pt").exists() for atk, _ in pareto_attacks)
        for g in gammas
        for s in pareto_systems
    ) or any(
        len(list((ms_dir / f"seed_{sd}" / "images" / s).glob("*.png"))) < n
        or any(not (ms_dir / f"seed_{sd}" / "latents" / f"{s}__{atk}.pt").exists() for atk, _ in ms_attacks)
        for sd in extra_seeds
        for s in ms_systems
    )

    if need_gpu:
        adapter = ShowO2Adapter(num_inference_steps=20)
        adapter.load(eager_attention=False)
        h_lat = adapter.latent_h * adapter.patch_size
        w_lat = adapter.latent_w * adapter.patch_size

        def _make_z0(seed_base: int) -> torch.Tensor:
            return torch.cat(
                [
                    torch.randn((1, adapter.image_latent_dim, h_lat, w_lat), generator=torch.Generator(device="cpu").manual_seed(seed_base + gi), dtype=torch.float32)
                    for gi in sub_idx
                ],
                dim=0,
            )

        # 1. E5 Pareto runs (gamma=0.12, 0.18, 0.32)
        z0_base = _make_z0(20261200)
        for g_val in gammas:
            vis_inj = VisualFMInjector(km, gamma_vis=g_val, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True)
            g_root = par_dir / f"g_{g_val:.2f}"
            (g_root / "latents").mkdir(parents=True, exist_ok=True)
            for s_name in pareto_systems:
                img_d = g_root / "images" / s_name
                img_d.mkdir(parents=True, exist_ok=True)
                if len(list(img_d.glob("*.png"))) < n:
                    t0 = time.time()
                    for s in range(0, n, args.bs_gen):
                        e = min(n, s + args.bs_gen)
                        if all((img_d / f"{j:04d}.png").exists() for j in range(s, e)):
                            continue
                        res = adapter.generate_image_batch_selective(
                            sub_prompts[s:e], orig_strs[s:e], guidance_scale=5.0,
                            vis_injector=vis_inj, key_manager=km, init_noise=z0_base[s:e], r_text_values=r_text_vals[s:e], **sys_kwargs[s_name]
                        )
                        for k, it in enumerate(res):
                            it["image"].save(img_d / f"{s + k:04d}.png")
                    print(f"[Pareto Gen] gamma={g_val:.2f} {s_name:12s} ({time.time()-t0:.1f}s)", flush=True)

                for atk, _ in pareto_attacks:
                    lf = g_root / "latents" / f"{s_name}__{atk}.pt"
                    if lf.exists():
                        continue
                    t0 = time.time()
                    chunks = []
                    for s in range(0, n, args.bs_inv):
                        e = min(n, s + args.bs_inv)
                        imgs_b = [_tfm(Image.open(img_d / f"{j:04d}.png").convert("RGB"), atk, sub_idx[j]) for j in range(s, e)]
                        chunks.append(adapter.invert_image_batch(imgs_b, sub_prompts[s:e], steps=15).to(torch.bfloat16))
                    torch.save(torch.cat(chunks, dim=0), lf)
                    print(f"  [Pareto Inv] gamma={g_val:.2f} {s_name:12s} / {atk:7s} ({time.time()-t0:.1f}s)", flush=True)

        # 2. E6 Multi-Seed runs (seed1=30261200, seed2=40261200)
        vis_inj_25 = VisualFMInjector(km, gamma_vis=0.25, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True)
        for sd in extra_seeds:
            z0_sd = _make_z0(sd)
            s_root = ms_dir / f"seed_{sd}"
            (s_root / "latents").mkdir(parents=True, exist_ok=True)
            cfg_sd_path = s_root / "cfg_sens.pt"
            cfg_chunks = []
            for s_name in ms_systems:
                img_d = s_root / "images" / s_name
                img_d.mkdir(parents=True, exist_ok=True)
                if len(list(img_d.glob("*.png"))) < n or (s_name == "no_wm" and not cfg_sd_path.exists()):
                    t0 = time.time()
                    for s in range(0, n, args.bs_gen):
                        e = min(n, s + args.bs_gen)
                        if len(list(img_d.glob("*.png"))) == n and not (s_name == "no_wm" and not cfg_sd_path.exists()):
                            continue
                        kw = dict(wm_mode="no_wm") if s_name == "no_wm" else sys_kwargs[s_name]
                        res = adapter.generate_image_batch_selective(
                            sub_prompts[s:e], orig_strs[s:e], guidance_scale=5.0,
                            vis_injector=None if s_name == "no_wm" else vis_inj_25,
                            key_manager=None if s_name == "no_wm" else km,
                            init_noise=z0_sd[s:e], r_text_values=r_text_vals[s:e], **kw
                        )
                        if s_name == "no_wm":
                            cfg_chunks.append(torch.cat([it["cfg_sens_map"].cpu() for it in res], dim=0))
                        for k, it in enumerate(res):
                            it["image"].save(img_d / f"{s + k:04d}.png")
                    if s_name == "no_wm" and cfg_chunks:
                        torch.save(torch.cat(cfg_chunks, dim=0), cfg_sd_path)
                    print(f"[MultiSeed Gen] seed={sd} {s_name:12s} ({time.time()-t0:.1f}s)", flush=True)

                for atk, _ in ms_attacks:
                    lf = s_root / "latents" / f"{s_name}__{atk}.pt"
                    if lf.exists():
                        continue
                    t0 = time.time()
                    chunks = []
                    for s in range(0, n, args.bs_inv):
                        e = min(n, s + args.bs_inv)
                        imgs_b = [_tfm(Image.open(img_d / f"{j:04d}.png").convert("RGB"), atk, sub_idx[j]) for j in range(s, e)]
                        chunks.append(adapter.invert_image_batch(imgs_b, sub_prompts[s:e], steps=15).to(torch.bfloat16))
                    torch.save(torch.cat(chunks, dim=0), lf)
                    print(f"  [MultiSeed Inv] seed={sd} {s_name:12s} / {atk:7s} ({time.time()-t0:.1f}s)", flush=True)

        if not seed0_nowm_j15.exists():
            seed0_nowm_j15.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            chunks = []
            for s in range(0, n, args.bs_inv):
                e = min(n, s + args.bs_inv)
                imgs_b = [_tfm(Image.open(t_dir / "images/no_wm" / f"{sub_idx[j]:04d}.png").convert("RGB"), "jpeg15", sub_idx[j]) for j in range(s, e)]
                chunks.append(adapter.invert_image_batch(imgs_b, sub_prompts[s:e], steps=15).to(torch.bfloat16))
            torch.save(torch.cat(chunks, dim=0), seed0_nowm_j15)
            print(f"  [MultiSeed Inv] seed=20261200 no_wm        / jpeg15  ({time.time()-t0:.1f}s)", flush=True)

        del adapter.model, adapter.vae
        del adapter
        gc.collect()
        torch.cuda.empty_cache()

    # Evaluation helper on N=200 images/latents
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval()
    det_base = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    det_frozen = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak", rho_spliced_thresh=tau_sp, rho_intact_thresh=tau_in)
    tau = det_base.threshold

    def _eval_imgs_and_lats(wm_imgs: list[Image.Image], ref_imgs: list[Image.Image], cfg_t: torch.Tensor, lat_dict: dict[str, torch.Tensor], is_nowm: bool = False) -> dict:
        lp_m = float(np.mean(compute_lpips_batch(lpips_fn, wm_imgs, ref_imgs, device=device, batch_size=32))) if not is_nowm else 0.0
        fg_m = float(np.mean([compute_spatial_fidelity(wm_imgs[i], ref_imgs[i], cfg_t[i : i + 1])["fg_ssim"] for i in range(n)])) if not is_nowm else 1.0
        out = {"lpips": round(lp_m, 4), "fg_ssim": round(fg_m, 4)}
        for atk, is_crop in pareto_attacks:
            zvs = _batched_early_exit_sync_vis_scores(lat_dict[atk], km, is_crop=is_crop)
            vtpr = float(np.mean([zv > tau for zv in zvs]))
            jtpr = float(np.mean([
                det_base.score(float(zt_nowm[i]) if is_nowm else float(zt_rew1[i]), float(zvs[i]), 0.0).is_watermarked
                for i in range(n)
            ]))
            out[atk] = {"mean_zv": round(float(np.mean(zvs)), 3), "vis_only_tpr": round(vtpr, 4), "joint_rew1_tpr": round(jtpr, 4)}
        return out

    # Gather E5 Pareto table
    nowm_ref_s0 = [Image.open(t_dir / "images/no_wm" / f"{i:04d}.png").convert("RGB") for i in sub_idx]
    pareto_res: dict = {}
    for s_name in pareto_systems:
        pareto_res[s_name] = {}
        for g_val in (0.12, 0.18, 0.25, 0.32):
            if abs(g_val - 0.25) < 1e-6:
                wm_imgs = [Image.open(t_dir / "images" / s_name / f"{i:04d}.png").convert("RGB") for i in sub_idx]
                lats = {atk: torch.load(t_dir / "latents" / f"{s_name}__{atk}.pt", map_location="cpu", weights_only=True)[sub_idx_t] for atk, _ in pareto_attacks}
            else:
                g_root = par_dir / f"g_{g_val:.2f}"
                wm_imgs = [Image.open(g_root / "images" / s_name / f"{j:04d}.png").convert("RGB") for j in range(n)]
                lats = {atk: torch.load(g_root / "latents" / f"{s_name}__{atk}.pt", map_location="cpu", weights_only=True) for atk, _ in pareto_attacks}
            pareto_res[s_name][f"gamma_{g_val:.2f}"] = _eval_imgs_and_lats(wm_imgs, nowm_ref_s0, cfg_sens_sub, lats)

    # Overlay Tree-Ring & Gaussian Shading on exact same 200 indices if ext_sota outputs exist
    ext_dir = t_dir / "ext_sota"
    for s_name, sc_fn in [("tree_ring", score_tree_ring_z), ("gaussian_shading", score_gaussian_shading_z)]:
        if not (ext_dir / "latents" / f"{s_name}__crop50.pt").exists():
            continue
        wm_imgs = [Image.open(ext_dir / "images" / s_name / f"{i:04d}.png").convert("RGB") for i in sub_idx]
        lp_m = float(np.mean(compute_lpips_batch(lpips_fn, wm_imgs, nowm_ref_s0, device=device, batch_size=32)))
        fg_m = float(np.mean([compute_spatial_fidelity(wm_imgs[i], nowm_ref_s0[i], cfg_sens_sub[i : i + 1])["fg_ssim"] for i in range(n)]))
        pt = {"lpips": round(lp_m, 4), "fg_ssim": round(fg_m, 4)}
        for atk, _ in pareto_attacks:
            lt = torch.load(ext_dir / "latents" / f"{s_name}__{atk}.pt", map_location="cpu", weights_only=True)[sub_idx_t]
            zs = [sc_fn(lt[j : j + 1]) for j in range(n)]
            pt[atk] = {"mean_zv": round(float(np.mean(zs)), 3), "vis_only_tpr": round(float(np.mean([z > tau for z in zs])), 4)}
        pareto_res[s_name] = pt

    # Gather E6 Multi-Seed (3 image seeds: 20261200, 30261200, 40261200)
    sub_orig_np = emb_dict["test_orig"][sub_idx_t].numpy()
    sim_m = sub_orig_np @ sub_orig_np.T
    hard_idx = np.zeros(n, dtype=np.int64)
    for i in range(n):
        row = sim_m[i].copy()
        for j in range(n):
            if j == i or sub_domains[j] != sub_domains[i]:
                row[j] = -1e9
        hard_idx[i] = int(np.argmax(row))

    ms_per_seed = {}
    for sd in (20261200, 30261200, 40261200):
        sd_key = f"seed_{sd}"
        ms_per_seed[sd_key] = {}
        if sd == 20261200:
            ref_imgs = nowm_ref_s0
            cfg_t = cfg_sens_sub
        else:
            s_root = ms_dir / sd_key
            ref_imgs = [Image.open(s_root / "images/no_wm" / f"{j:04d}.png").convert("RGB") for j in range(n)]
            cfg_t = torch.load(s_root / "cfg_sens.pt", map_location="cpu", weights_only=True)

        for s_name in ms_systems:
            if sd == 20261200:
                wm_imgs = [Image.open(t_dir / "images" / s_name / f"{i:04d}.png").convert("RGB") for i in sub_idx]
                lats = {}
                for atk, _ in ms_attacks:
                    if s_name == "no_wm" and atk == "jpeg15":
                        lats[atk] = torch.load(seed0_nowm_j15, map_location="cpu", weights_only=True)
                    else:
                        lats[atk] = torch.load(t_dir / "latents" / f"{s_name}__{atk}.pt", map_location="cpu", weights_only=True)[sub_idx_t]
            else:
                s_root = ms_dir / sd_key
                wm_imgs = [Image.open(s_root / "images" / s_name / f"{j:04d}.png").convert("RGB") for j in range(n)]
                lats = {atk: torch.load(s_root / "latents" / f"{s_name}__{atk}.pt", map_location="cpu", weights_only=True) for atk, _ in ms_attacks}

            res_s = _eval_imgs_and_lats(wm_imgs, ref_imgs, cfg_t, lats, is_nowm=(s_name == "no_wm"))
            if s_name != "no_wm":
                lc = lats["clean"]
                def _sc_rho(txts, zts):
                    rhos, spl = [], []
                    for i in range(n):
                        zv, zb = compute_visual_fm_z_scores(lc[i : i + 1].float(), txts[i], km, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True)
                        r = det_frozen.score(float(zts[i]), float(zv), float(zb))
                        rhos.append(r.rho_bind)
                        spl.append(1.0 if r.integrity_state == "spliced" else 0.0)
                    return np.asarray(rhos, dtype=np.float32), float(np.mean(spl))
                r_orig, spl_orig = _sc_rho(orig_strs, zt_orig)
                r_rew1, spl_rew1 = _sc_rho(rew1_strs, zt_rew1)
                r_hard, spl_hard = _sc_rho([orig_strs[i] for i in hard_idx], zt_orig[hard_idx])
                auc_oh, _, _ = compute_auroc_and_tpr_at_fpr(-r_hard, -r_orig, target_fpr=0.01)
                auc_rh, _, _ = compute_auroc_and_tpr_at_fpr(-r_hard, -r_rew1, target_fpr=0.01)
                res_s["e3_clean"] = {
                    "orig_vs_hard_auroc": round(float(auc_oh), 4),
                    "rew1_vs_hard_auroc": round(float(auc_rh), 4),
                    "rew1_false_splice": round(spl_rew1, 4),
                    "hard_splice_recall": round(spl_hard, 4),
                }
            ms_per_seed[sd_key][s_name] = res_s

    # Aggregate 3-seed mean +/- std
    ms_agg = {}
    for s_name in ms_systems:
        agg = {}
        keys_flat = [("lpips", lambda d: d["lpips"]), ("fg_ssim", lambda d: d["fg_ssim"])]
        for atk, _ in ms_attacks:
            keys_flat.append((f"{atk}_vis", lambda d, a=atk: d[a]["vis_only_tpr"]))
            keys_flat.append((f"{atk}_joint", lambda d, a=atk: d[a]["joint_rew1_tpr"]))
        if s_name != "no_wm":
            keys_flat.extend([
                ("e3_orig_vs_hard_auroc", lambda d: d["e3_clean"]["orig_vs_hard_auroc"]),
                ("e3_rew1_vs_hard_auroc", lambda d: d["e3_clean"]["rew1_vs_hard_auroc"]),
                ("e3_rew1_false_splice", lambda d: d["e3_clean"]["rew1_false_splice"]),
                ("e3_hard_splice_recall", lambda d: d["e3_clean"]["hard_splice_recall"]),
            ])
        for lbl, fn in keys_flat:
            vals = [fn(ms_per_seed[f"seed_{sd}"][s_name]) for sd in (20261200, 30261200, 40261200)]
            agg[lbl] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
        ms_agg[s_name] = agg

    del lpips_fn
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "n_sub": n,
        "e5_pareto": pareto_res,
        "e6_multiseed": {"per_seed": ms_per_seed, "aggregate_mean_std": ms_agg},
        "elapsed_s": round(time.time() - t_all, 1),
    }
    _dump_json(p2 / "v4_pareto_multiseed_summary.json", summary)
    _dump_json(Path("docs/results/v4_pareto_multiseed_summary.json"), summary)
    print(f"[Phase 2 Part 2 Pareto+MultiSeed DONE] in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
