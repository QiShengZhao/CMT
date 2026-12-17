"""Phase 2B: Frozen CM-LTW v4 Held-Out Test=1,000 Core Benchmark & Out-of-Sample E3 Matrix.

Evaluates 4 frozen systems on strictly untouched Test=1,000 (500 COCO + 500 ChartQA, shared z0):
  1. no_wm         : unwatermarked baseline (exact empirical null FPR on N=1,000)
  2. A_fixed       : Freq-Unigram + uniform mid-velocity fixed carrier
  3. v4_robust     : Freq-Unigram + Gain-Only + ContrastiveBitBinder v4_pure64
  4. v4_fidelity   : Freq-Unigram + Heuristic+Gain + ContrastiveBitBinder v4_pure64

All thresholds (Freq-Unigram seed, ref_var_median=0.027499, E4 z_exit>=4.8124,
and 3-state rho_bind thresholds 0.2730/0.5000) were frozen strictly on Val=500.
"""
import argparse
import gc
import json
import math
import re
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
    compute_binding_ratio,
    compute_visual_fm_z_scores,
    sidak_early_exit_threshold,
    sync_z_to_equiv_z,
)
from cmltw.eval import CLIPScoreEvaluator, compute_auroc_and_tpr_at_fpr
from cmltw.watermark import ContrastiveBitBinder, DualLayerKeyManager, VisualFMInjector
from diagnose_showo2_fm import compute_spatial_fidelity
from run_stage_d1_large200 import compute_clip_fid, compute_lpips_batch


DENSE_GRID = tuple(round(float(a), 2) for a in np.arange(1.0, 0.299, -0.05))


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _tamper_digits(txt: str) -> str:
    return re.sub(r"[0-9]", lambda m: str((int(m.group(0)) + 3) % 10), txt)


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def _apply_adv_white_bg(img: Image.Image, cfg_sens_1hw: torch.Tensor) -> Image.Image:
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    h_im, w_im = arr.shape[:2]
    m_up = F.interpolate(cfg_sens_1hw.float().unsqueeze(0), size=(h_im, w_im), mode="bilinear", align_corners=False)[0, 0].numpy()
    thresh = float(np.quantile(m_up, 0.60))
    arr[m_up <= thresh] = 255
    return Image.fromarray(arr)


def _probe_gen_bs(adapter: ShowO2Adapter, prompts: list[str]) -> tuple[int, float]:
    best_bs, best_gb = 12, 0.0
    for bs in (12, 14, 15, 16, 17):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            _ = adapter.generate_image_batch_selective(
                [prompts[i % len(prompts)] for i in range(bs)], [""] * bs, wm_mode="no_wm"
            )
            torch.cuda.synchronize()
            res_gb = torch.cuda.max_memory_reserved() / 1e9
            alloc_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"  [Probe Test1000 Gen] bs={bs}: max_alloc={alloc_gb:.2f}GB, max_reserved={res_gb:.2f}GB", flush=True)
            if res_gb > 22.8:
                torch.cuda.empty_cache()
                break
            best_bs, best_gb = bs, res_gb
            if res_gb >= 20.0:
                break
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                break
            raise
    torch.cuda.empty_cache()
    return best_bs, best_gb


def _probe_inv_bs(adapter: ShowO2Adapter, imgs: list[Image.Image], prompts: list[str]) -> tuple[int, float]:
    best_bs, best_gb = 24, 0.0
    for bs in (24, 28, 30, 32, 36):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            _ = adapter.invert_image_batch(
                [imgs[i % len(imgs)] for i in range(bs)],
                [prompts[i % len(prompts)] for i in range(bs)],
                steps=15,
            )
            torch.cuda.synchronize()
            res_gb = torch.cuda.max_memory_reserved() / 1e9
            alloc_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"  [Probe Test1000 Inv] bs={bs}: max_alloc={alloc_gb:.2f}GB, max_reserved={res_gb:.2f}GB", flush=True)
            if res_gb > 22.8:
                torch.cuda.empty_cache()
                break
            best_bs, best_gb = bs, res_gb
            if res_gb >= 20.0:
                break
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                break
            raise
    torch.cuda.empty_cache()
    return best_bs, best_gb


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-dir", default="outputs/v4_scale")
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda")

    v4 = Path(args.v4_dir)
    p2 = v4 / "phase2"
    t_dir = p2 / "test1000"
    t_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir = t_dir / "cfg_chunks"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    lat_dir = t_dir / "latents"
    lat_dir.mkdir(parents=True, exist_ok=True)

    splits = _load_json(v4 / "splits.json")["splits"]
    test_coco = [it for it in splits["test"] if it["domain"] == "coco_nat"][:500]
    test_cqa = [it for it in splits["test"] if it["domain"] == "chartqa_sci"][:500]
    test_items = test_coco + test_cqa
    n = len(test_items)
    assert n == 1000
    domains = [it["domain"] for it in test_items]

    ref_var_median = float(_load_json(v4 / "val_ref_stats.json")["val_ref_var_median"])
    val_gate = _load_json(v4 / "val500_gate_summary.json")
    tau_sp = float(val_gate["e3_binding"]["calibrated_three_state_thresholds"]["tau_spliced"])
    tau_in = float(val_gate["e3_binding"]["calibrated_three_state_thresholds"]["tau_intact"])
    print(f"[Frozen Val Thresholds] ref_var={ref_var_median:.6f}, tau_spliced={tau_sp}, tau_intact={tau_in}", flush=True)

    tx = _load_json(p2 / "test1000_texts.json")
    orig_strs = [x["txt"] for x in tx["funi_d45"]]
    rew1_strs = [x["rew1_txt"] for x in tx["funi_d45"]]
    nowm_strs = [x["txt"] for x in tx["no_wm"]]
    num_strs = [_tamper_digits(s) for s in orig_strs]
    zt_orig = np.array([x["zt_orig"] for x in tx["funi_d45"]], dtype=np.float32)
    zt_rew1 = np.array([x["zt_rew1"] for x in tx["funi_d45"]], dtype=np.float32)
    zt_nowm = np.array([x["zt"] for x in tx["no_wm"]], dtype=np.float32)
    r_text_vals = [float(x.get("wm_ratio", 0.55)) for x in tx["funi_d45"]]

    emb_dict = torch.load(p2 / "test1000_text_hidden.pt", map_location="cpu", weights_only=True)
    b_ckpt = torch.load(v4 / "checkpoints/binder_v4_pure64.pt", map_location="cpu", weights_only=False)
    binder = ContrastiveBitBinder(input_dim=3072, hidden_dim=1024, out_bits=64)
    binder.load_state_dict(b_ckpt["state_dict"])
    binder.eval()

    sig_lookup: dict[str, int] = {}
    for s_list, e_key in [
        (orig_strs, "test_orig"),
        (rew1_strs, "test_rew1"),
        (nowm_strs, "test_nowm"),
        (num_strs, "test_num_tampered"),
    ]:
        for s_txt, ev in zip(s_list, emb_dict[e_key]):
            if s_txt not in sig_lookup:
                sig_lookup[s_txt] = binder.encode_sig_int(ev, text=None, hybrid_lex_bits=0)

    km = DualLayerKeyManager(master_key=b"cm-ltw-v4-master-key", lsh_bits=64, direct_bit_encoder=lambda s: sig_lookup[s])
    vis_inj = VisualFMInjector(km, gamma_vis=0.25, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True)

    systems = [
        ("no_wm", dict(wm_mode="no_wm")),
        ("A_fixed", dict(wm_mode="mid_velocity", spatial_ablation_mode="uniform")),
        (
            "v4_robust",
            dict(
                wm_mode="mid_velocity",
                spatial_ablation_mode="uniform",
                adaptive_gain_ref=ref_var_median,
                gain_min=0.82,
                gain_max=1.30,
            ),
        ),
        (
            "v4_fidelity",
            dict(
                wm_mode="mid_velocity",
                spatial_ablation_mode="heuristic_cfg",
                preserve_energy=True,
                norm_mode="l1",
                p_v_floor=0.70,
                adaptive_gain_ref=ref_var_median,
                gain_min=0.82,
                gain_max=1.30,
            ),
        ),
    ]

    # Define inversions per system
    all_attacks = [
        ("clean", False),
        ("jpeg50", False),
        ("jpeg15", False),
        ("crop75", True),
        ("crop50", True),
        ("crop30", True),
        ("crop50_jpeg50", True),
        ("adv_white_bg", False),
    ]
    sys_attacks = {
        "no_wm": [("clean", False), ("jpeg50", False), ("crop50", True), ("adv_white_bg", False)],
        "A_fixed": [x for x in all_attacks if x[0] != "jpeg50"],
        "v4_robust": all_attacks,
        "v4_fidelity": all_attacks,
    }

    # Check if ALL generation + inversion already cached on disk
    all_imgs_done = all(
        len(list((t_dir / "images" / s_name).glob("*.png"))) == n and (t_dir / f"meta_{s_name}.json").exists()
        for s_name, _ in systems
    )
    all_invs_done = all(
        (lat_dir / f"{s_name}__{atk}.pt").exists()
        for s_name, atks in sys_attacks.items()
        for atk, _ in atks
    )
    cfg_all_path = t_dir / "cfg_sens_test1000.pt"

    vram_log = {}
    arm_meta: dict[str, list[dict]] = {}
    test_prompts_all = [it["image_prompt"] for it in test_items]

    if not (all_imgs_done and all_invs_done and cfg_all_path.exists()):
        adapter = ShowO2Adapter(num_inference_steps=20)
        adapter.load(eager_attention=False)
        h_lat = adapter.latent_h * adapter.patch_size
        w_lat = adapter.latent_w * adapter.patch_size
        z0_all = torch.cat(
            [
                torch.randn((1, adapter.image_latent_dim, h_lat, w_lat), generator=torch.Generator(device="cpu").manual_seed(20261200 + i), dtype=torch.float32)
                for i in range(n)
            ],
            dim=0,
        )

        if not all_imgs_done or not cfg_all_path.exists():
            bs_gen, v_gen = _probe_gen_bs(adapter, test_prompts_all[:16])
            vram_log["gen_bs"] = bs_gen
            vram_log["gen_probed_reserved_gb"] = round(v_gen, 3)
            torch.cuda.reset_peak_memory_stats()

            for s_name, s_kw in systems:
                img_d = t_dir / "images" / s_name
                img_d.mkdir(parents=True, exist_ok=True)
                meta_f = t_dir / f"meta_{s_name}.json"
                part_f = t_dir / f"meta_{s_name}_partial.jsonl"
                if len(list(img_d.glob("*.png"))) == n and meta_f.exists() and (s_name != "A_fixed" or cfg_all_path.exists()):
                    print(f"[Test1000 Gen {s_name}] Resuming existing {n} images", flush=True)
                    arm_meta[s_name] = _load_json(meta_f)
                    continue

                part_map = {}
                if part_f.exists():
                    for ln in part_f.read_text(encoding="utf-8").splitlines():
                        if ln.strip():
                            r = json.loads(ln)
                            part_map[int(r["idx"])] = r

                print(f"[Test1000 Gen {s_name}] Generating {n} images (bs={bs_gen}) ...", flush=True)
                t0 = time.time()
                with part_f.open("a", encoding="utf-8") as pf:
                    for s in range(0, n, bs_gen):
                        e = min(n, s + bs_gen)
                        cfg_chunk_f = cfg_dir / f"cfg_{s:04d}_{e:04d}.pt"
                        have_imgs = all((img_d / f"{idx:04d}.png").exists() and idx in part_map for idx in range(s, e))
                        if have_imgs and (s_name != "A_fixed" or cfg_chunk_f.exists()):
                            continue
                        res = adapter.generate_image_batch_selective(
                            test_prompts_all[s:e],
                            orig_strs[s:e],
                            guidance_scale=5.0,
                            vis_injector=None if s_name == "no_wm" else vis_inj,
                            key_manager=None if s_name == "no_wm" else km,
                            init_noise=z0_all[s:e],
                            r_text_values=r_text_vals[s:e],
                            **s_kw,
                        )
                        if s_name == "A_fixed":
                            torch.save(torch.cat([it["cfg_sens_map"].to(torch.float16) for it in res], dim=0), cfg_chunk_f)
                        for j, it in enumerate(res):
                            idx = s + j
                            it["image"].save(img_d / f"{idx:04d}.png")
                            rec = {
                                "idx": idx,
                                "gain": round(it["applied_gain"], 5),
                                "l1": round(it["p_v_l1"], 5),
                                "rms": round(it["p_v_rms"], 5),
                                "raw_var": round(it["x1_raw_var"], 6),
                            }
                            part_map[idx] = rec
                            pf.write(json.dumps(rec) + "\n")
                        pf.flush()
                        if (e % (bs_gen * 15) == 0) or (e == n):
                            print(f"  {s_name}: {e}/{n} ({time.time()-t0:.1f}s)", flush=True)
                arm_meta[s_name] = [{k: v for k, v in part_map[i].items() if k != "idx"} for i in range(n)]
                _dump_json(meta_f, arm_meta[s_name])

                if s_name == "A_fixed" and not cfg_all_path.exists():
                    chunks_cfg = [torch.load(p, map_location="cpu", weights_only=True).float() for p in sorted(cfg_dir.glob("cfg_*.pt"))]
                    cfg_sens_all = torch.cat(chunks_cfg, dim=0)
                    assert cfg_sens_all.shape[0] == n
                    torch.save(cfg_sens_all, cfg_all_path)
            vram_log["gen_actual_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 3)

        cfg_sens_all = torch.load(cfg_all_path, map_location="cpu", weights_only=True)

        if not all_invs_done:
            sample_imgs = [Image.open(t_dir / "images/no_wm" / f"{i:04d}.png").convert("RGB") for i in range(24)]
            bs_inv, v_inv = _probe_inv_bs(adapter, sample_imgs, test_prompts_all[:24])
            vram_log["inv_bs"] = bs_inv
            vram_log["inv_probed_reserved_gb"] = round(v_inv, 3)
            torch.cuda.reset_peak_memory_stats()

            def _tfm(img: Image.Image, atk: str, idx: int) -> Image.Image:
                if atk == "clean":
                    return img
                if atk == "jpeg50":
                    return jpeg_compress(img, 50)
                if atk == "jpeg15":
                    return jpeg_compress(img, 15)
                if atk == "crop75":
                    return center_or_random_crop(img, 0.75, seed=202612 + idx)
                if atk == "crop50":
                    return center_or_random_crop(img, 0.50, seed=202612 + idx)
                if atk == "crop30":
                    return center_or_random_crop(img, 0.30, seed=202612 + idx)
                if atk == "crop50_jpeg50":
                    return jpeg_compress(center_or_random_crop(img, 0.50, seed=202612 + idx), 50)
                if atk == "adv_white_bg":
                    return _apply_adv_white_bg(img, cfg_sens_all[idx])
                raise ValueError(atk)

            for s_name, atks in sys_attacks.items():
                src_d = t_dir / "images" / s_name
                for atk, _ in atks:
                    lf = lat_dir / f"{s_name}__{atk}.pt"
                    if lf.exists():
                        continue
                    t0 = time.time()
                    chunks = []
                    for s in range(0, n, bs_inv):
                        e = min(n, s + bs_inv)
                        imgs_b = [_tfm(Image.open(src_d / f"{i:04d}.png").convert("RGB"), atk, i) for i in range(s, e)]
                        chunks.append(adapter.invert_image_batch(imgs_b, test_prompts_all[s:e], steps=15).to(torch.bfloat16))
                    torch.save(torch.cat(chunks, dim=0), lf)
                    print(f"  [Test1000 Inv] {s_name:12s} / {atk:13s}: {time.time()-t0:.1f}s", flush=True)
            vram_log["inv_actual_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 3)

        del adapter.model, adapter.vae
        del adapter
        gc.collect()
        torch.cuda.empty_cache()
    else:
        for s_name, _ in systems:
            arm_meta[s_name] = _load_json(t_dir / f"meta_{s_name}.json")
        cfg_sens_all = torch.load(cfg_all_path, map_location="cpu", weights_only=True)

    # Fidelity Metrics (N=1,000 + COCO-500 + ChartQA-500 + CLIP-FID)
    nowm_imgs = [Image.open(t_dir / "images/no_wm" / f"{i:04d}.png").convert("RGB") for i in range(n)]
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval()
    clip_eval = CLIPScoreEvaluator()
    clip_eval.load()
    nowm_clip_embs = clip_eval.get_image_embeddings(nowm_imgs, batch_size=32)
    nowm_cs = clip_eval.score_batch(nowm_imgs, test_prompts_all, batch_size=32)

    fidelity = {"no_wm_clip_score": round(float(np.mean(nowm_cs)), 4)}
    for s_name, _ in systems:
        if s_name == "no_wm":
            continue
        wm_imgs = [Image.open(t_dir / "images" / s_name / f"{i:04d}.png").convert("RGB") for i in range(n)]
        lp_vals = np.asarray(compute_lpips_batch(lpips_fn, wm_imgs, nowm_imgs, device=device, batch_size=32), dtype=np.float64)
        fg_s, bg_s, psnrs = [], [], []
        for i in range(n):
            sf = compute_spatial_fidelity(wm_imgs[i], nowm_imgs[i], cfg_sens_all[i : i + 1])
            fg_s.append(sf["fg_ssim"])
            bg_s.append(sf["bg_ssim"])
            psnrs.append(sf["psnr"])
        fg_arr = np.asarray(fg_s, dtype=np.float64)
        bg_arr = np.asarray(bg_s, dtype=np.float64)
        psnr_arr = np.asarray(psnrs, dtype=np.float64)
        wm_embs = clip_eval.get_image_embeddings(wm_imgs, batch_size=32)
        cs_arr = np.asarray(clip_eval.score_batch(wm_imgs, test_prompts_all, batch_size=32), dtype=np.float64)
        ml = arm_meta[s_name]
        fidelity[s_name] = {
            "overall": {
                "lpips": round(float(lp_vals.mean()), 4),
                "lpips_ci95": _bootstrap_ci(lp_vals),
                "fg_ssim": round(float(fg_arr.mean()), 4),
                "fg_ssim_ci95": _bootstrap_ci(fg_arr),
                "bg_ssim": round(float(bg_arr.mean()), 4),
                "psnr": round(float(psnr_arr.mean()), 2),
                "clip_score": round(float(cs_arr.mean()), 4),
                "clip_fid": round(float(compute_clip_fid(wm_embs, nowm_clip_embs)), 4),
                "mean_l1": round(float(np.mean([m["l1"] for m in ml])), 4),
                "mean_rms": round(float(np.mean([m["rms"] for m in ml])), 4),
                "mean_gain": round(float(np.mean([m["gain"] for m in ml])), 4),
            },
            "coco_500": {
                "lpips": round(float(lp_vals[:500].mean()), 4),
                "fg_ssim": round(float(fg_arr[:500].mean()), 4),
                "gain": round(float(np.mean([m["gain"] for m in ml[:500]])), 4),
            },
            "chartqa_500": {
                "lpips": round(float(lp_vals[500:].mean()), 4),
                "fg_ssim": round(float(fg_arr[500:].mean()), 4),
                "gain": round(float(np.mean([m["gain"] for m in ml[500:]])), 4),
            },
        }
    clip_eval.unload()
    del lpips_fn, clip_eval
    gc.collect()
    torch.cuda.empty_cache()

    # Robustness with fixed Early-Exit Dense + B=2000 95% CIs
    det_base = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    tau_vis = det_base.threshold
    robustness = {}
    for s_name, atks in sys_attacks.items():
        robustness[s_name] = {}
        for atk, is_crop in atks:
            lats = torch.load(lat_dir / f"{s_name}__{atk}.pt", map_location="cpu", weights_only=True)
            zvs = _batched_early_exit_sync_vis_scores(lats, km, is_crop=is_crop)
            vis_hits = np.asarray([1.0 if zv > tau_vis else 0.0 for zv in zvs], dtype=np.float64)
            j_hits = []
            for i, zv in enumerate(zvs):
                zt = float(zt_nowm[i]) if s_name == "no_wm" else float(zt_rew1[i])
                j_hits.append(1.0 if det_base.score(zt, float(zv), 0.0).is_watermarked else 0.0)
            j_arr = np.asarray(j_hits, dtype=np.float64)
            robustness[s_name][atk] = {
                "mean_zv": round(float(np.mean(zvs)), 3),
                "vis_only_tpr": round(float(vis_hits.mean()), 4),
                "vis_only_ci95": _bootstrap_ci(vis_hits),
                "joint_rew1_tpr": round(float(j_arr.mean()), 4),
                "joint_rew1_ci95": _bootstrap_ci(j_arr),
                "coco_joint_rew1": round(float(j_arr[:500].mean()), 4),
                "chartqa_joint_rew1": round(float(j_arr[500:].mean()), 4),
            }

    # Out-of-Sample E3 9-Scenario Binding Matrix using STRICTLY FROZEN Val thresholds (0.2730, 0.5000)
    test_orig_np = emb_dict["test_orig"].numpy()
    sim_mat = test_orig_np @ test_orig_np.T
    hard_idx = np.zeros(n, dtype=np.int64)
    for i in range(n):
        row = sim_mat[i].copy()
        for j in range(n):
            if j == i or domains[j] != domains[i]:
                row[j] = -1e9
        hard_idx[i] = int(np.argmax(row))
    rng_sw = np.random.default_rng(202612)
    rand_idx = np.array([int(rng_sw.choice([j for j in range(n) if j != i])) for i in range(n)], dtype=np.int64)
    d_idx = [i for i, s in enumerate(orig_strs) if re.search(r"[0-9]", s)]

    det_frozen = CalibratedMaxStoufferDetector(
        target_fpr=0.01, correction="sidak", rho_spliced_thresh=tau_sp, rho_intact_thresh=tau_in
    )

    e3_out = {"frozen_val_thresholds": {"tau_spliced": tau_sp, "tau_intact": tau_in}, "n_digits": len(d_idx)}
    for v4_sys in ("v4_robust", "v4_fidelity"):
        e3_out[v4_sys] = {}
        for atk in ("clean", "jpeg50"):
            lat_wm = torch.load(lat_dir / f"{v4_sys}__{atk}.pt", map_location="cpu", weights_only=True)
            lat_nw = torch.load(lat_dir / f"no_wm__{atk}.pt", map_location="cpu", weights_only=True)

            def _eval_sc(lats_t: torch.Tensor, txts: list[str], zts: np.ndarray, idxs=None):
                u_idx = list(range(n)) if idxs is None else idxs
                rhos, zvs, zbs = [], [], []
                counts = {"intact": 0, "uncertain": 0, "spliced": 0, "unattributed": 0}
                for i in u_idx:
                    zv, zb = compute_visual_fm_z_scores(
                        lats_t[i : i + 1].float(), txts[i], km, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True
                    )
                    zvs.append(zv)
                    zbs.append(zb)
                    r = det_frozen.score(float(zts[i]), float(zv), float(zb))
                    rhos.append(r.rho_bind)
                    counts[r.integrity_state] += 1
                m = float(len(u_idx))
                return {
                    "stats": {
                        "n": len(u_idx),
                        "mean_zv": round(float(np.mean(zvs)), 3),
                        "mean_zb": round(float(np.mean(zbs)), 3),
                        "mean_rho": round(float(np.mean(rhos)), 4),
                        "frozen_three_state": {k: round(v / m, 4) for k, v in counts.items()},
                    },
                    "rho_arr": np.asarray(rhos, dtype=np.float32),
                }

            sc = {
                "intact_orig": _eval_sc(lat_wm, orig_strs, zt_orig),
                "paraphrase_rew1": _eval_sc(lat_wm, rew1_strs, zt_rew1),
                "dual_wm_rand_swap": _eval_sc(lat_wm, [orig_strs[i] for i in rand_idx], zt_orig[rand_idx]),
                "hard_same_topic_swap": _eval_sc(lat_wm, [orig_strs[i] for i in hard_idx], zt_orig[hard_idx]),
                "human_text_swap": _eval_sc(lat_wm, nowm_strs, zt_nowm),
                "human_img_swap": _eval_sc(lat_nw, orig_strs, zt_orig),
                "num_tampered": _eval_sc(lat_wm, num_strs, zt_orig, idxs=d_idx),
                "unwatermarked": _eval_sc(lat_nw, nowm_strs, zt_nowm),
            }
            pairs = {}
            for pn, nk, pk in [
                ("orig_vs_rand", "intact_orig", "dual_wm_rand_swap"),
                ("orig_vs_hard", "intact_orig", "hard_same_topic_swap"),
                ("rew1_vs_rand", "paraphrase_rew1", "dual_wm_rand_swap"),
                ("rew1_vs_hard", "paraphrase_rew1", "hard_same_topic_swap"),
                ("orig_vs_num_tampered", "intact_orig", "num_tampered"),
            ]:
                rn = sc[nk]["rho_arr"][d_idx] if pk == "num_tampered" else sc[nk]["rho_arr"]
                rp = sc[pk]["rho_arr"]
                auroc, tpr1, _ = compute_auroc_and_tpr_at_fpr(-rp, -rn, target_fpr=0.01)
                pairs[pn] = {"auroc_rho": round(float(auroc), 4), "tpr_at_1pct_far_rho": round(float(tpr1), 4)}
            e3_out[v4_sys][atk] = {
                "scenarios": {k: v["stats"] for k, v in sc.items()},
                "pair_auroc": pairs,
            }

    summary = {
        "n_test": n,
        "vram": vram_log,
        "fidelity": fidelity,
        "robustness": robustness,
        "e3_out_of_sample": e3_out,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    _dump_json(p2 / "v4_test1000_core_summary.json", summary)
    _dump_json(Path("docs/results/v4_test1000_core_summary.json"), summary)
    print(f"[Phase 2B Test=1,000 Core DONE] in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
