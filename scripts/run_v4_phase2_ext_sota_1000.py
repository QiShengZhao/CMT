"""Phase 2 Part 2 Step 1: Paired External SOTA on Test=1,000 + N=200 Regeneration.

Reuses exact Test=1,000 benchmark (splits["test"][:500] COCO + splits["test"][600:1100] ChartQA,
shared z0 seed 20261200+i, existing no_wm images/latents & cfg_sens_test1000.pt):
  1. Tree-Ring (NeurIPS 2023) & Gaussian Shading (CVPR 2024) on full Test=1,000:
     - Fidelity (LPIPS, FG_SSIM, BG_SSIM, PSNR, CLIPScore, CLIP-FID) with B=2000 95% CIs
     - 5 image attacks (clean, jpeg15, crop75, crop50, crop30) + empirical N=1,000 no_wm FPR
  2. Flow-Matching Regeneration (regen_t75, regen_t50; guidance=3.0, 20 steps) on N=200
     (100 COCO + 100 ChartQA: Test indices 0..99 and 500..599) across:
     no_wm, tree_ring, gaussian_shading, v4_robust, v4_fidelity.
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
    sidak_early_exit_threshold,
    sync_z_to_equiv_z,
)
from cmltw.eval import CLIPScoreEvaluator
from cmltw.watermark import DualLayerKeyManager
from cmltw.watermark.external_baselines import (
    embed_gaussian_shading,
    embed_tree_ring,
    score_gaussian_shading_z,
    score_tree_ring_z,
)
from diagnose_showo2_fm import compute_spatial_fidelity
from run_stage_d1_large200 import compute_clip_fid, compute_lpips_batch


DENSE_GRID = tuple(round(float(a), 2) for a in np.arange(1.0, 0.299, -0.05))


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


@torch.inference_mode()
def regenerate_image_batch_safe(
    adapter: ShowO2Adapter,
    images: list[Image.Image],
    prompts: list[str],
    t_start: float = 0.75,
    guidance_scale: float = 3.0,
    num_steps: int = 20,
    seed: int = 999,
) -> list[Image.Image]:
    """Chunked-VAE Flow-Matching regeneration preventing Windows shared-VRAM spill."""
    b = len(images)
    img_tensors = []
    for image in images:
        resized = image.convert("RGB").resize((adapter.resolution, adapter.resolution), resample=Image.BICUBIC)
        arr = (np.asarray(resized, dtype=np.float32) / 255.0) * 2.0 - 1.0
        img_tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    batch_img = torch.stack(img_tensors, dim=0).to(device=adapter.device, dtype=adapter.dtype)
    z1_chunks = [adapter.vae.sample(batch_img[s : s + 4].unsqueeze(2)).squeeze(2).float() for s in range(0, b, 4)]
    z_1 = torch.cat(z1_chunks, dim=0)
    del batch_img

    g = torch.Generator(device="cpu").manual_seed(seed)
    eps = torch.randn(z_1.shape, generator=g, dtype=torch.float32).to(adapter.device)
    z_cur = (float(t_start) * z_1 + (1.0 - float(t_start)) * eps).to(adapter.dtype)

    text_tokens, mod_pos, block_mask, seq_len = adapter._prepare_t2i_inputs(prompts, guidance_scale)
    t_grid = adapter._build_time_grid(num_steps, time_shifting_factor=3.0)
    for s in range(len(t_grid) - 1):
        t_a = float(t_grid[s].item())
        t_b = float(t_grid[s + 1].item())
        if t_b <= t_start:
            continue
        t_cur = max(t_a, t_start)
        dt = t_b - t_cur
        z_in = torch.cat([z_cur, z_cur], dim=0) if guidance_scale > 0 else z_cur
        t_vec = torch.full((z_in.shape[0],), t_cur, device=adapter.device, dtype=adapter.dtype)
        _, v_out = adapter.model(
            text_tokens,
            image_latents=z_in,
            t=t_vec,
            attention_mask=block_mask,
            modality_positions=mod_pos,
            first_frame_as_cond=False,
            only_denoise_last_image=False,
            guidance_scale=guidance_scale,
            output_hidden_states=True,
            max_seq_len=seq_len,
        )
        if guidance_scale > 0:
            v_cond, v_uncond = torch.chunk(v_out, 2, dim=0)
            v_cfg = v_uncond + guidance_scale * (v_cond - v_uncond)
        else:
            v_cfg = v_out
        z_cur = (z_cur.float() + dt * v_cfg.float()).to(adapter.device, dtype=adapter.dtype)

    del text_tokens, mod_pos, block_mask
    dec_chunks = [adapter.vae.batch_decode(z_cur[s : s + 4].unsqueeze(2)).squeeze(2).float().cpu() for s in range(0, b, 4)]
    decoded = torch.cat(dec_chunks, dim=0)
    imgs_np = torch.clamp((decoded + 1.0) / 2.0 * 255.0, 0.0, 255.0).permute(0, 2, 3, 1).numpy().astype(np.uint8)
    return [Image.fromarray(imgs_np[i]) for i in range(b)]


def _probe_regen_bs(adapter: ShowO2Adapter, imgs: list[Image.Image], prompts: list[str]) -> int:
    best_bs = 8
    for bs in (8, 10, 11, 12):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            _ = regenerate_image_batch_safe(adapter, [imgs[i % len(imgs)] for i in range(bs)], [prompts[i % len(prompts)] for i in range(bs)], t_start=0.50)
            torch.cuda.synchronize()
            res_gb = torch.cuda.max_memory_reserved() / 1e9
            alloc_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"  [Probe Regen] bs={bs}: max_alloc={alloc_gb:.2f}GB, max_reserved={res_gb:.2f}GB", flush=True)
            if res_gb > 22.8:
                torch.cuda.empty_cache()
                break
            best_bs = bs
            if res_gb >= 20.0:
                break
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                break
            raise
    torch.cuda.empty_cache()
    return best_bs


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
    ext_dir = t_dir / "ext_sota"
    (ext_dir / "images").mkdir(parents=True, exist_ok=True)
    (ext_dir / "latents").mkdir(parents=True, exist_ok=True)
    (ext_dir / "regen" / "latents").mkdir(parents=True, exist_ok=True)

    splits = _load_json(v4 / "splits.json")["splits"]
    test_items = [it for it in splits["test"] if it["domain"] == "coco_nat"][:500] + [
        it for it in splits["test"] if it["domain"] == "chartqa_sci"
    ][:500]
    n = len(test_items)
    img_prompts = [it["image_prompt"] for it in test_items]
    tx = _load_json(p2 / "test1000_texts.json")
    nowm_texts = [x["txt"] for x in tx["no_wm"]]
    zt_rew1 = np.array([x["zt_rew1"] for x in tx["funi_d45"]], dtype=np.float32)
    zt_nowm = np.array([x["zt"] for x in tx["no_wm"]], dtype=np.float32)

    cfg_sens_all = torch.load(t_dir / "cfg_sens_test1000.pt", map_location="cpu", weights_only=True)
    km = DualLayerKeyManager(master_key=b"cm-ltw-v4-master-key", lsh_bits=64)

    ext_systems = [("tree_ring", embed_tree_ring, score_tree_ring_z), ("gaussian_shading", embed_gaussian_shading, score_gaussian_shading_z)]
    ext_attacks = [("clean", False), ("jpeg15", False), ("crop75", True), ("crop50", True), ("crop30", True)]

    regen_idx = list(range(0, 100)) + list(range(500, 600))
    regen_systems = ["no_wm", "tree_ring", "gaussian_shading", "v4_robust", "v4_fidelity"]
    regen_specs = [("regen_t75", 0.75), ("regen_t50", 0.50)]

    need_ext_gen = any(len(list((ext_dir / "images" / s).glob("*.png"))) < n for s, _, _ in ext_systems)
    need_ext_inv = any(not (ext_dir / "latents" / f"{s}__{atk}.pt").exists() for s, _, _ in ext_systems for atk, _ in ext_attacks)
    need_regen_img = any(
        len(list((ext_dir / "regen" / "images" / rk / s).glob("*.png"))) < len(regen_idx)
        for rk, _ in regen_specs
        for s in regen_systems
    )
    need_regen_inv = any(
        not (ext_dir / "regen" / "latents" / f"{s}__{rk}.pt").exists()
        for rk, _ in regen_specs
        for s in regen_systems
    )

    if need_ext_gen or need_ext_inv or need_regen_img or need_regen_inv:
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

        # 1. Generate paired Test=1,000 for Tree-Ring & Gaussian Shading (embed whole bank once so draws are unique!)
        for s_name, embed_fn, _ in ext_systems:
            img_d = ext_dir / "images" / s_name
            img_d.mkdir(parents=True, exist_ok=True)
            if len(list(img_d.glob("*.png"))) == n:
                continue
            print(f"[Ext Gen {s_name}] Generating {n} images (bs={args.bs_gen}) ...", flush=True)
            z_wm = embed_fn(z0_all)
            t0 = time.time()
            for s in range(0, n, args.bs_gen):
                e = min(n, s + args.bs_gen)
                if all((img_d / f"{idx:04d}.png").exists() for idx in range(s, e)):
                    continue
                res = adapter.generate_image_batch_selective(
                    img_prompts[s:e], nowm_texts[s:e], wm_mode="no_wm", init_noise=z_wm[s:e]
                )
                for j, it in enumerate(res):
                    it["image"].save(img_d / f"{s + j:04d}.png")
                if (e % (args.bs_gen * 15) == 0) or (e == n):
                    print(f"  {s_name}: {e}/{n} ({time.time()-t0:.1f}s)", flush=True)

        # 2. Invert paired Test=1,000 across 5 attacks
        def _tfm(img: Image.Image, atk: str, idx: int) -> Image.Image:
            if atk == "clean":
                return img
            if atk == "jpeg15":
                return jpeg_compress(img, 15)
            if atk == "crop75":
                return center_or_random_crop(img, 0.75, seed=202612 + idx)
            if atk == "crop50":
                return center_or_random_crop(img, 0.50, seed=202612 + idx)
            if atk == "crop30":
                return center_or_random_crop(img, 0.30, seed=202612 + idx)
            raise ValueError(atk)

        for s_name, _, _ in ext_systems:
            src_d = ext_dir / "images" / s_name
            for atk, _ in ext_attacks:
                lf = ext_dir / "latents" / f"{s_name}__{atk}.pt"
                if lf.exists():
                    continue
                t0 = time.time()
                chunks = []
                for s in range(0, n, args.bs_inv):
                    e = min(n, s + args.bs_inv)
                    imgs_b = [_tfm(Image.open(src_d / f"{i:04d}.png").convert("RGB"), atk, i) for i in range(s, e)]
                    chunks.append(adapter.invert_image_batch(imgs_b, img_prompts[s:e], steps=15).to(torch.bfloat16))
                torch.save(torch.cat(chunks, dim=0), lf)
                print(f"  [Ext Inv] {s_name:17s} / {atk:7s}: {time.time()-t0:.1f}s", flush=True)

        # 3. N=200 Flow-Matching Regeneration (t75, t50)
        def _src_img_dir(s_name: str) -> Path:
            if s_name in ("tree_ring", "gaussian_shading"):
                return ext_dir / "images" / s_name
            return t_dir / "images" / s_name

        if need_regen_img:
            sample_r_imgs = [Image.open(_src_img_dir("no_wm") / f"{i:04d}.png").convert("RGB") for i in regen_idx[:12]]
            bs_reg = _probe_regen_bs(adapter, sample_r_imgs, [img_prompts[i] for i in regen_idx[:12]])
            for rk, t_st in regen_specs:
                for s_name in regen_systems:
                    r_d = ext_dir / "regen" / "images" / rk / s_name
                    r_d.mkdir(parents=True, exist_ok=True)
                    if len(list(r_d.glob("*.png"))) == len(regen_idx):
                        continue
                    t0 = time.time()
                    src_d = _src_img_dir(s_name)
                    for s in range(0, len(regen_idx), bs_reg):
                        e = min(len(regen_idx), s + bs_reg)
                        sub_i = regen_idx[s:e]
                        if all((r_d / f"{idx:04d}.png").exists() for idx in sub_i):
                            continue
                        in_imgs = [Image.open(src_d / f"{idx:04d}.png").convert("RGB") for idx in sub_i]
                        out_imgs = regenerate_image_batch_safe(
                            adapter, in_imgs, [img_prompts[idx] for idx in sub_i], t_start=t_st, guidance_scale=3.0, num_steps=20, seed=999
                        )
                        for idx, im in zip(sub_i, out_imgs):
                            im.save(r_d / f"{idx:04d}.png")
                    print(f"  [Regen Gen] {rk} / {s_name:17s} ({time.time()-t0:.1f}s)", flush=True)

        if need_regen_inv:
            for rk, _ in regen_specs:
                for s_name in regen_systems:
                    lf = ext_dir / "regen" / "latents" / f"{s_name}__{rk}.pt"
                    if lf.exists():
                        continue
                    r_d = ext_dir / "regen" / "images" / rk / s_name
                    t0 = time.time()
                    chunks = []
                    for s in range(0, len(regen_idx), args.bs_inv):
                        e = min(len(regen_idx), s + args.bs_inv)
                        sub_i = regen_idx[s:e]
                        imgs_b = [Image.open(r_d / f"{idx:04d}.png").convert("RGB") for idx in sub_i]
                        chunks.append(adapter.invert_image_batch(imgs_b, [img_prompts[idx] for idx in sub_i], steps=15).to(torch.bfloat16))
                    torch.save(torch.cat(chunks, dim=0), lf)
                    print(f"  [Regen Inv] {rk} / {s_name:17s} ({time.time()-t0:.1f}s)", flush=True)

        del adapter.model, adapter.vae
        del adapter
        gc.collect()
        torch.cuda.empty_cache()

    # 4. Evaluate Test=1,000 Fidelity & Attack Robustness for External SOTA
    nowm_imgs = [Image.open(t_dir / "images/no_wm" / f"{i:04d}.png").convert("RGB") for i in range(n)]
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval()
    clip_eval = CLIPScoreEvaluator()
    clip_eval.load()
    nowm_clip_embs = clip_eval.get_image_embeddings(nowm_imgs, batch_size=32)

    ext_fidelity = {}
    for s_name, _, _ in ext_systems:
        wm_imgs = [Image.open(ext_dir / "images" / s_name / f"{i:04d}.png").convert("RGB") for i in range(n)]
        lp_arr = np.asarray(compute_lpips_batch(lpips_fn, wm_imgs, nowm_imgs, device=device, batch_size=32), dtype=np.float64)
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
        cs_arr = np.asarray(clip_eval.score_batch(wm_imgs, img_prompts, batch_size=32), dtype=np.float64)
        ext_fidelity[s_name] = {
            "overall": {
                "lpips": round(float(lp_arr.mean()), 4),
                "lpips_ci95": _bootstrap_ci(lp_arr),
                "fg_ssim": round(float(fg_arr.mean()), 4),
                "fg_ssim_ci95": _bootstrap_ci(fg_arr),
                "bg_ssim": round(float(bg_arr.mean()), 4),
                "psnr": round(float(psnr_arr.mean()), 2),
                "clip_score": round(float(cs_arr.mean()), 4),
                "clip_fid": round(float(compute_clip_fid(wm_embs, nowm_clip_embs)), 4),
            },
            "coco_500": {"lpips": round(float(lp_arr[:500].mean()), 4), "fg_ssim": round(float(fg_arr[:500].mean()), 4)},
            "chartqa_500": {"lpips": round(float(lp_arr[500:].mean()), 4), "fg_ssim": round(float(fg_arr[500:].mean()), 4)},
        }

    clip_eval.unload()
    del clip_eval

    tau = 2.7119
    ext_robustness = {}
    lat_nw_clean = torch.load(t_dir / "latents/no_wm__clean.pt", map_location="cpu", weights_only=True)
    lat_nw_crop = torch.load(t_dir / "latents/no_wm__crop50.pt", map_location="cpu", weights_only=True)
    for s_name, _, score_fn in ext_systems:
        ext_robustness[s_name] = {
            "null_fpr_clean": round(float(np.mean([score_fn(lat_nw_clean[i : i + 1]) > tau for i in range(n)])), 4),
            "null_fpr_crop50": round(float(np.mean([score_fn(lat_nw_crop[i : i + 1]) > tau for i in range(n)])), 4),
        }
        for atk, _ in ext_attacks:
            lats = torch.load(ext_dir / "latents" / f"{s_name}__{atk}.pt", map_location="cpu", weights_only=True)
            zs = [score_fn(lats[i : i + 1]) for i in range(n)]
            hits = np.asarray([1.0 if z > tau else 0.0 for z in zs], dtype=np.float64)
            ext_robustness[s_name][atk] = {
                "mean_z": round(float(np.mean(zs)), 3),
                "vis_only_tpr": round(float(hits.mean()), 4),
                "vis_only_ci95": _bootstrap_ci(hits),
                "coco_tpr": round(float(hits[:500].mean()), 4),
                "chartqa_tpr": round(float(hits[500:].mean()), 4),
            }

    # 5. Evaluate N=200 Regeneration (vis_only, joint_rew1, LPIPS_regen)
    det_base = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    ref_200 = [nowm_imgs[i] for i in regen_idx]
    regen_out = {}
    for rk, _ in regen_specs:
        regen_out[rk] = {}
        for s_name in regen_systems:
            r_d = ext_dir / "regen" / "images" / rk / s_name
            reg_imgs = [Image.open(r_d / f"{idx:04d}.png").convert("RGB") for idx in regen_idx]
            lp_reg = float(np.mean(compute_lpips_batch(lpips_fn, reg_imgs, ref_200, device=device, batch_size=32)))
            lats = torch.load(ext_dir / "regen" / "latents" / f"{s_name}__{rk}.pt", map_location="cpu", weights_only=True)
            if s_name == "tree_ring":
                zvs = [score_tree_ring_z(lats[j : j + 1]) for j in range(len(regen_idx))]
                vhits = np.asarray([1.0 if z > tau else 0.0 for z in zvs], dtype=np.float64)
                regen_out[rk][s_name] = {
                    "lpips_vs_nowm": round(lp_reg, 4),
                    "mean_zv": round(float(np.mean(zvs)), 3),
                    "vis_only_tpr": round(float(vhits.mean()), 4),
                    "vis_only_ci95": _bootstrap_ci(vhits),
                }
            elif s_name == "gaussian_shading":
                zvs = [score_gaussian_shading_z(lats[j : j + 1]) for j in range(len(regen_idx))]
                vhits = np.asarray([1.0 if z > tau else 0.0 for z in zvs], dtype=np.float64)
                regen_out[rk][s_name] = {
                    "lpips_vs_nowm": round(lp_reg, 4),
                    "mean_zv": round(float(np.mean(zvs)), 3),
                    "vis_only_tpr": round(float(vhits.mean()), 4),
                    "vis_only_ci95": _bootstrap_ci(vhits),
                }
            else:
                zvs = _batched_early_exit_sync_vis_scores(lats, km, is_crop=False)
                vhits = np.asarray([1.0 if z > tau else 0.0 for z in zvs], dtype=np.float64)
                jhits = np.asarray(
                    [
                        1.0
                        if det_base.score(
                            float(zt_nowm[idx]) if s_name == "no_wm" else float(zt_rew1[idx]),
                            float(zv),
                            0.0,
                        ).is_watermarked
                        else 0.0
                        for idx, zv in zip(regen_idx, zvs)
                    ],
                    dtype=np.float64,
                )
                regen_out[rk][s_name] = {
                    "lpips_vs_nowm": round(lp_reg, 4),
                    "mean_zv": round(float(np.mean(zvs)), 3),
                    "vis_only_tpr": round(float(vhits.mean()), 4),
                    "vis_only_ci95": _bootstrap_ci(vhits),
                    "joint_rew1_tpr": round(float(jhits.mean()), 4),
                    "joint_rew1_ci95": _bootstrap_ci(jhits),
                }

    del lpips_fn
    gc.collect()
    torch.cuda.empty_cache()

    summary = {
        "n_test": n,
        "n_regen": len(regen_idx),
        "ext_fidelity": ext_fidelity,
        "ext_robustness": ext_robustness,
        "regen_eval": regen_out,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    _dump_json(p2 / "v4_test1000_ext_sota_summary.json", summary)
    _dump_json(Path("docs/results/v4_test1000_ext_sota_summary.json"), summary)
    print(f"[Phase 2 Part 2 Ext-SOTA+Regen DONE] in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
