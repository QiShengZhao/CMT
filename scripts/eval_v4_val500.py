"""Milestone 4: Disjoint Val=500 Real End-to-End Show-o2 Gate Benchmark.

Runs real 20-step Show-o2 T2I generation + real 15-step ODE inversion (>=20 GB VRAM probed)
comparing 5 arms on Val=500 (250 COCO + 250 ChartQA, shared z0 seed 202604):
  1. no_wm
  2. A_fixed
  3. C_gain_only
  4. G_heuristic_plus_gain
  5. V4_learned_allocator
Also evaluates E3 9-scenario real-latent binding using V4 ContrastiveBitBinder, fixes E4
Early-Exit Dense threshold (>= sidak_early_exit_threshold), tests white-box adv_white_bg,
and calibrates & freezes 3-state rho_bind thresholds strictly on Val=500.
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
from cmltw.selector.latent_allocator import LatentAwareAllocator
from cmltw.watermark import (
    ContrastiveBitBinder,
    DualLayerKeyManager,
    VisualFMInjector,
    lexical_numeric_simhash_bits,
)
from diagnose_showo2_fm import compute_spatial_fidelity
from eval_freq_unigram_long import score_unigram
from run_stage_d1_large200 import compute_lpips_batch


DENSE_GRID = tuple(round(float(a), 2) for a in np.arange(1.0, 0.299, -0.05))


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _tamper_digits(txt: str) -> str:
    return re.sub(r"[0-9]", lambda m: str((int(m.group(0)) + 3) % 10), txt)


def _apply_adv_white_bg(img: Image.Image, cfg_sens_1hw: torch.Tensor) -> Image.Image:
    """Erase bottom 60% least prompt-sensitive background pixels to white (255)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    h_im, w_im = arr.shape[:2]
    m_up = F.interpolate(cfg_sens_1hw.float().unsqueeze(0), size=(h_im, w_im), mode="bilinear", align_corners=False)[0, 0].numpy()
    thresh = float(np.quantile(m_up, 0.60))
    arr[m_up <= thresh] = 255
    return Image.fromarray(arr)


def _probe_inv_batch_size(adapter: ShowO2Adapter, sample_imgs: list[Image.Image], sample_prompts: list[str]) -> tuple[int, float]:
    best_bs = 12
    best_gb = 0.0
    for bs in (12, 16, 18, 20, 22, 24):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            imgs = [sample_imgs[i % len(sample_imgs)] for i in range(bs)]
            prs = [sample_prompts[i % len(sample_prompts)] for i in range(bs)]
            _ = adapter.invert_image_batch(imgs, prs, steps=15)
            torch.cuda.synchronize()
            res_gb = torch.cuda.max_memory_reserved() / 1e9
            alloc_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"  [Probe Inv] bs={bs}: max_alloc={alloc_gb:.2f}GB, max_reserved={res_gb:.2f}GB", flush=True)
            if res_gb > 22.8:
                print(f"  [Probe Inv] bs={bs} exceeded 22.8GB guard, stopping", flush=True)
                torch.cuda.empty_cache()
                break
            best_bs, best_gb = bs, res_gb
            if res_gb >= 20.0:
                break
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"  [Probe Inv] bs={bs}: OOM, stopping probe", flush=True)
                torch.cuda.empty_cache()
                break
            raise
    torch.cuda.empty_cache()
    return best_bs, best_gb


def _probe_gen_batch_size(adapter: ShowO2Adapter, sample_prompts: list[str]) -> tuple[int, float]:
    best_bs = 8
    best_gb = 0.0
    for bs in (8, 9, 10, 11):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            _ = adapter.generate_image_batch_selective(
                [sample_prompts[i % len(sample_prompts)] for i in range(bs)],
                [""] * bs,
                wm_mode="no_wm",
            )
            torch.cuda.synchronize()
            res_gb = torch.cuda.max_memory_reserved() / 1e9
            alloc_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"  [Probe Gen] bs={bs}: max_alloc={alloc_gb:.2f}GB, max_reserved={res_gb:.2f}GB", flush=True)
            if res_gb > 22.8:
                print(f"  [Probe Gen] bs={bs} exceeded 22.8GB guard, stopping", flush=True)
                torch.cuda.empty_cache()
                break
            best_bs, best_gb = bs, res_gb
            if res_gb >= 20.0:
                break
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"  [Probe Gen] bs={bs}: OOM, stopping probe", flush=True)
                torch.cuda.empty_cache()
                break
            raise
    torch.cuda.empty_cache()
    return best_bs, best_gb


def _batched_early_exit_sync_vis_scores(
    lats: torch.Tensor,
    km: DualLayerKeyManager,
    bind_frac: float = 0.375,
    is_crop: bool = False,
) -> list[float]:
    """Evaluate GPU cached Early-Exit Dense sync visual Z-scores with provable exact threshold."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, c, h, w = lats.shape
    c_bind = max(1, min(c - 1, int(round(c * bind_frac))))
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

    out_zs: list[float] = []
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


def _select_best_binder_ckpt(v4: Path) -> tuple[Path, int]:
    bsum_path = v4 / "binder_val500_summary.json"
    if bsum_path.exists():
        bsum = _load_json(bsum_path)["val_results"]
        p_pure = bsum["v4_pure64"]
        p_hyb = bsum["v4_hybrid48_16"]
        # Pick pure64 if it already detects numeric tampering accurately (>=0.95) and achieves higher rew1_vs_hard TPR@1%FAR
        if (
            p_pure["orig_vs_num_tampered"]["auroc"] >= 0.95
            and p_pure["rew1_vs_hard"]["tpr_at_1pct_far"] >= p_hyb["rew1_vs_hard"]["tpr_at_1pct_far"]
        ):
            return v4 / "checkpoints/binder_v4_pure64.pt", 0
        if (
            p_hyb["rew1_vs_hard"]["tpr_at_1pct_far"] > p_pure["rew1_vs_hard"]["tpr_at_1pct_far"]
            and p_hyb["orig_vs_num_tampered"]["auroc"] >= 0.72
        ):
            return v4 / "checkpoints/binder_v4_hybrid48_16.pt", 16
        return v4 / "checkpoints/binder_v4_pure64.pt", 0
    return v4 / "checkpoints/binder_v4_pure64.pt", 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-dir", default="outputs/v4_scale")
    ap.add_argument("--n-val", type=int, default=500)
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    v4 = Path(args.v4_dir)
    eval_dir = v4 / "val500_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    splits = _load_json(v4 / "splits.json")["splits"]
    val_items = splits["val_cal"][: args.n_val]
    n = len(val_items)
    val_domains = [it["domain"] for it in val_items]

    calib = _load_json(v4 / "funi_calib_val500.json")
    vocab_size = int(calib["vocab_size"])
    funi_mask_cpu = torch.zeros(vocab_size, dtype=torch.bool)
    funi_mask_cpu[torch.tensor(calib["funi_green_indices"], dtype=torch.long)] = True

    ref_var_median = float(_load_json(v4 / "val_ref_stats.json")["val_ref_var_median"])
    tx = _load_json(v4 / "train_val_texts.json")
    va_funi = tx["val_funi"][:n]
    va_nowm = tx["val_nowm"][:n]
    orig_strs = [x["txt"] for x in va_funi]
    rew1_strs = [x["rew1_txt"] for x in va_funi]
    nowm_strs = [x["txt"] for x in va_nowm]
    num_strs = [_tamper_digits(s) for s in orig_strs]

    zt_orig = np.array([score_unigram(x["ids"], funi_mask_cpu, gamma=0.5) for x in va_funi], dtype=np.float32)
    zt_nowm = np.array([score_unigram(x["ids"], funi_mask_cpu, gamma=0.5) for x in va_nowm], dtype=np.float32)

    emb_dict = torch.load(v4 / "text_hidden_train_val.pt", map_location="cpu", weights_only=True)
    binder_ckpt_path, hyb_lex_bits = _select_best_binder_ckpt(v4)
    b_ckpt = torch.load(binder_ckpt_path, map_location="cpu", weights_only=False)
    binder = ContrastiveBitBinder(input_dim=3072, hidden_dim=1024, out_bits=int(b_ckpt["out_bits"]))
    binder.load_state_dict(b_ckpt["state_dict"])
    binder.eval()
    print(f"Selected Binder: {binder_ckpt_path.name} (hybrid_lex_bits={hyb_lex_bits})", flush=True)

    # Precompute 64-bit integer signature lookup table for all Val=500 strings
    sig_lookup: dict[str, int] = {}
    for split_strs, emb_key in [
        (orig_strs, "val_orig"),
        (rew1_strs, "val_rew1"),
        (nowm_strs, "val_nowm"),
        (num_strs, "val_num_tampered"),
    ]:
        e_tensor = emb_dict[emb_key][:n]
        for s_txt, e_vec in zip(split_strs, e_tensor):
            if s_txt not in sig_lookup:
                sig_lookup[s_txt] = binder.encode_sig_int(e_vec, text=s_txt, hybrid_lex_bits=hyb_lex_bits)

    km = DualLayerKeyManager(
        master_key=b"cm-ltw-v4-master-key",
        lsh_bits=64,
        direct_bit_encoder=lambda s: sig_lookup[s],
    )
    vis_inj = VisualFMInjector(
        km, gamma_vis=0.25, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True
    )

    alloc_ckpt = torch.load(v4 / "checkpoints/latent_allocator_v4.pt", map_location="cpu", weights_only=False)
    acfg = alloc_ckpt["config"]
    allocator = LatentAwareAllocator(
        latent_channels=int(acfg["latent_channels"]),
        base_channels=int(acfg["base_channels"]),
        p_v_floor=float(acfg["p_v_floor"]),
        p_v_ceil=float(acfg["p_v_ceil"]),
        gain_min=float(acfg["gain_min"]),
        gain_max=float(acfg["gain_max"]),
    )
    allocator.load_state_dict(alloc_ckpt["state_dict"])
    allocator.eval()

    device = torch.device("cuda")
    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)
    tok = adapter.tokenizer
    zt_rew1 = np.array(
        [score_unigram(tok(s, add_special_tokens=False)["input_ids"], funi_mask_cpu, gamma=0.5) for s in rew1_strs],
        dtype=np.float32,
    )

    allocator = allocator.to(device)
    bs_gen, vram_gen = _probe_gen_batch_size(adapter, [it["image_prompt"] for it in val_items[:16]])
    vram_log = {"gen_bs": bs_gen, "gen_probed_reserved_gb": round(vram_gen, 3)}

    # Shared initial noise z0 matching training seed
    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    z0_all = []
    for idx in range(n):
        g = torch.Generator(device="cpu").manual_seed(20260400 + 1600 + idx)
        z0_all.append(torch.randn((1, adapter.image_latent_dim, h_lat, w_lat), generator=g, dtype=torch.float32))
    z0_tensor = torch.cat(z0_all, dim=0)
    r_text_vals = [float(x.get("wm_ratio", 0.55)) for x in va_funi]

    arms = [
        ("no_wm", dict(wm_mode="no_wm")),
        ("A_fixed", dict(wm_mode="mid_velocity", spatial_ablation_mode="uniform")),
        (
            "C_gain_only",
            dict(
                wm_mode="mid_velocity",
                spatial_ablation_mode="uniform",
                adaptive_gain_ref=ref_var_median,
                gain_min=0.82,
                gain_max=1.30,
            ),
        ),
        (
            "G_heuristic_plus_gain",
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
        ("V4_learned_allocator", dict(wm_mode="mid_velocity", latent_allocator=allocator)),
    ]

    # 1. Resumable real Show-o2 T2I image generation across all 5 arms
    # Load cached val_cal latents & cfg_sens directly from Milestone 2 shards for instant no_wm decode
    val_z_end_list, val_cfg_list, val_rvar_list = [], [], []
    for sp_path in sorted((v4 / "cache").glob("shard_*.pt")):
        sd = torch.load(sp_path, map_location="cpu", weights_only=True)
        idx_v = [i for i, sp in enumerate(sd["split"]) if sp == "val_cal"]
        if not idx_v:
            continue
        idx_t = torch.tensor(idx_v, dtype=torch.long)
        val_z_end_list.append(sd["z_clean_end"][idx_t])
        val_cfg_list.append(sd["cfg_sens"][idx_t].float())
        val_rvar_list.append(sd["x1_raw_var"][idx_t])
    val_z_clean_end = torch.cat(val_z_end_list, dim=0)[:n]
    cfg_sens_all = torch.cat(val_cfg_list, dim=0)[:n]
    val_rvar_vec = torch.cat(val_rvar_list, dim=0)[:n]
    cfg_maps_path = eval_dir / "cfg_sens_maps_val500.pt"
    torch.save(cfg_sens_all, cfg_maps_path)

    torch.cuda.reset_peak_memory_stats()
    arm_meta: dict[str, list[dict]] = {}

    for arm_name, arm_kw in arms:
        arm_img_dir = eval_dir / "images" / arm_name
        arm_img_dir.mkdir(parents=True, exist_ok=True)
        meta_file = eval_dir / f"meta_{arm_name}.json"
        partial_file = eval_dir / f"meta_{arm_name}_partial.jsonl"
        done_imgs = len(list(arm_img_dir.glob("*.png"))) == n
        if done_imgs and meta_file.exists():
            print(f"[Gen {arm_name}] Resuming existing {n} images", flush=True)
            arm_meta[arm_name] = _load_json(meta_file)
            continue

        if arm_name == "no_wm":
            print(f"[Gen no_wm] Instant chunked WanVAE decode from cached val_cal shards (n={n}) ...", flush=True)
            t0 = time.time()
            meta_list = []
            with torch.inference_mode():
                for s in range(0, n, 4):
                    e = min(n, s + 4)
                    imgs_t = adapter.vae.batch_decode(
                        val_z_clean_end[s:e].to(device=device, dtype=adapter.dtype).unsqueeze(2)
                    ).squeeze(2).float().cpu()
                    arr_u8 = torch.clamp((imgs_t + 1.0) / 2.0 * 255.0, 0.0, 255.0).permute(0, 2, 3, 1).numpy().astype(np.uint8)
                    for j in range(e - s):
                        idx = s + j
                        Image.fromarray(arr_u8[j]).save(arm_img_dir / f"{idx:04d}.png")
                        meta_list.append({
                            "gain": 1.0,
                            "l1": 0.0,
                            "rms": 0.0,
                            "raw_var": round(float(val_rvar_vec[idx].item()), 6),
                        })
            _dump_json(meta_file, meta_list)
            arm_meta[arm_name] = meta_list
            print(f"  no_wm decoded in {time.time()-t0:.1f}s", flush=True)
            continue

        # Load any completed partial per-sample meta for resumable generation
        partial_map: dict[int, dict] = {}
        if partial_file.exists():
            for line in partial_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    partial_map[int(rec["idx"])] = rec

        print(f"[Gen {arm_name}] Generating {n} images (bs={bs_gen}) ...", flush=True)
        t0 = time.time()
        with partial_file.open("a", encoding="utf-8") as pf:
            for s in range(0, n, bs_gen):
                e = min(n, s + bs_gen)
                if all((arm_img_dir / f"{idx:04d}.png").exists() and idx in partial_map for idx in range(s, e)):
                    continue
                batch_prompts = [val_items[i]["image_prompt"] for i in range(s, e)]
                batch_texts = orig_strs[s:e]
                res = adapter.generate_image_batch_selective(
                    batch_prompts,
                    batch_texts,
                    guidance_scale=5.0,
                    vis_injector=vis_inj,
                    key_manager=km,
                    init_noise=z0_tensor[s:e],
                    r_text_values=r_text_vals[s:e],
                    **arm_kw,
                )
                for j, item in enumerate(res):
                    idx = s + j
                    item["image"].save(arm_img_dir / f"{idx:04d}.png")
                    rec = {
                        "idx": idx,
                        "gain": round(item["applied_gain"], 5),
                        "l1": round(item["p_v_l1"], 5),
                        "rms": round(item["p_v_rms"], 5),
                        "raw_var": round(item["x1_raw_var"], 6),
                    }
                    partial_map[idx] = rec
                    pf.write(json.dumps(rec) + "\n")
                pf.flush()
                if (e % (bs_gen * 10) == 0) or (e == n):
                    print(f"  {arm_name}: {e}/{n} ({time.time()-t0:.1f}s)", flush=True)
        meta_list = [{k: v for k, v in partial_map[i].items() if k != "idx"} for i in range(n)]
        _dump_json(meta_file, meta_list)
        arm_meta[arm_name] = meta_list

    vram_log["gen_actual_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 3)

    # 2. Resumable real 15-step ODE inversion across decisive gate attacks
    sample_nowm_imgs = [Image.open(eval_dir / "images/no_wm" / f"{i:04d}.png").convert("RGB") for i in range(16)]
    bs_inv, vram_inv = _probe_inv_batch_size(adapter, sample_nowm_imgs, [it["image_prompt"] for it in val_items[:16]])
    vram_log["inv_bs"] = bs_inv
    vram_log["inv_probed_reserved_gb"] = round(vram_inv, 3)

    img_attacks = [
        ("clean", False),
        ("jpeg15", False),
        ("crop75", True),
        ("crop50", True),
        ("crop30", True),
        ("adv_white_bg", False),
    ]

    def _transform_img(img: Image.Image, atk: str, idx: int) -> Image.Image:
        if atk == "clean":
            return img
        if atk == "jpeg15":
            return jpeg_compress(img, 15)
        if atk == "jpeg50":
            return jpeg_compress(img, 50)
        if atk == "crop75":
            return center_or_random_crop(img, 0.75, seed=2026 + idx)
        if atk == "crop50":
            return center_or_random_crop(img, 0.50, seed=2026 + idx)
        if atk == "crop30":
            return center_or_random_crop(img, 0.30, seed=2026 + idx)
        if atk == "crop50_jpeg50":
            return jpeg_compress(center_or_random_crop(img, 0.50, seed=2026 + idx), 50)
        if atk == "adv_white_bg":
            return _apply_adv_white_bg(img, cfg_sens_all[idx])
        raise ValueError(atk)

    lat_dir = eval_dir / "latents"
    lat_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    needed_inversions = [
        (arm_name, atk) for arm_name, _ in arms if arm_name != "no_wm" for atk, _ in img_attacks
    ]
    needed_inversions.extend(
        [
            ("V4_learned_allocator", "jpeg50"),
            ("no_wm", "clean"),
            ("no_wm", "jpeg50"),
            ("no_wm", "crop50"),
            ("no_wm", "adv_white_bg"),
        ]
    )

    val_prompts_all = [it["image_prompt"] for it in val_items]
    for arm_name, atk in needed_inversions:
        lat_file = lat_dir / f"{arm_name}__{atk}.pt"
        if lat_file.exists():
            continue
        t0 = time.time()
        src_dir = eval_dir / "images" / arm_name
        chunks = []
        for s in range(0, n, bs_inv):
            e = min(n, s + bs_inv)
            imgs_b = [
                _transform_img(Image.open(src_dir / f"{i:04d}.png").convert("RGB"), atk, i)
                for i in range(s, e)
            ]
            chunks.append(adapter.invert_image_batch(imgs_b, val_prompts_all[s:e], steps=15).to(torch.bfloat16))
        torch.save(torch.cat(chunks, dim=0), lat_file)
        print(f"  [Inv] {arm_name} / {atk}: {time.time()-t0:.1f}s", flush=True)

    vram_log["inv_actual_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 3)

    # Offload Show-o2 before fidelity/CLIP evaluation to avoid fragmentation
    del adapter.model, adapter.vae
    del adapter
    allocator = allocator.cpu()
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Evaluate Fidelity across all 4 watermarked arms vs no_wm
    nowm_imgs = [Image.open(eval_dir / "images/no_wm" / f"{i:04d}.png").convert("RGB") for i in range(n)]
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval()
    clip_eval = CLIPScoreEvaluator()
    clip_eval.load()
    val_img_prompts = [it["image_prompt"] for it in val_items]

    fidelity_summary = {
        "no_wm_clip_score": round(float(np.mean(clip_eval.score_batch(nowm_imgs, val_img_prompts, batch_size=32))), 4)
    }
    for arm_name, _ in arms:
        if arm_name == "no_wm":
            continue
        wm_imgs = [Image.open(eval_dir / "images" / arm_name / f"{i:04d}.png").convert("RGB") for i in range(n)]
        lp_vals = compute_lpips_batch(lpips_fn, wm_imgs, nowm_imgs, device=device, batch_size=32)
        fg_ssims, bg_ssims, psnrs = [], [], []
        for i in range(n):
            sf = compute_spatial_fidelity(wm_imgs[i], nowm_imgs[i], cfg_sens_all[i : i + 1])
            fg_ssims.append(sf["fg_ssim"])
            bg_ssims.append(sf["bg_ssim"])
            psnrs.append(sf["psnr"])
        cs_vals = clip_eval.score_batch(wm_imgs, val_img_prompts, batch_size=32)
        meta_l = arm_meta[arm_name]
        fidelity_summary[arm_name] = {
            "lpips": round(float(np.mean(lp_vals)), 4),
            "fg_ssim": round(float(np.mean(fg_ssims)), 4),
            "bg_ssim": round(float(np.mean(bg_ssims)), 4),
            "psnr": round(float(np.mean(psnrs)), 2),
            "clip_score": round(float(np.mean(cs_vals)), 4),
            "mean_l1": round(float(np.mean([m["l1"] for m in meta_l])), 4),
            "mean_rms": round(float(np.mean([m["rms"] for m in meta_l])), 4),
            "mean_gain": round(float(np.mean([m["gain"] for m in meta_l])), 4),
            "coco_gain": round(float(np.mean([m["gain"] for m in meta_l[: n // 2]])), 4),
            "chartqa_gain": round(float(np.mean([m["gain"] for m in meta_l[n // 2 :]])), 4),
        }
    clip_eval.unload()
    del lpips_fn, clip_eval
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Evaluate Robustness & Early-Exit Sync across all 5 arms
    det_base = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    tau_vis = det_base.threshold
    robustness_summary = {}
    for arm_name, _ in arms:
        robustness_summary[arm_name] = {}
        for atk, is_crop in img_attacks:
            lat_file = lat_dir / f"{arm_name}__{atk}.pt"
            if not lat_file.exists():
                continue
            lats = torch.load(lat_file, map_location="cpu", weights_only=True)
            zvs = _batched_early_exit_sync_vis_scores(lats, km, bind_frac=0.375, is_crop=is_crop)
            vis_tpr = float(np.mean([zv > tau_vis for zv in zvs]))
            joint_rew1_hits = 0
            for i, zv in enumerate(zvs):
                zt = float(zt_nowm[i]) if arm_name == "no_wm" else float(zt_rew1[i])
                res = det_base.score(zt, float(zv), 0.0)
                if res.is_watermarked:
                    joint_rew1_hits += 1
            robustness_summary[arm_name][atk] = {
                "mean_zv": round(float(np.mean(zvs)), 3),
                "vis_only_tpr": round(vis_tpr, 4),
                "joint_rew1_tpr": round(joint_rew1_hits / float(n), 4),
            }

    # 5. Evaluate E3 9-Scenario Binding Matrix on real V4 inverted latents & calibrate 3-state thresholds
    val_orig_np = emb_dict["val_orig"][:n].numpy()
    sim_mat = val_orig_np @ val_orig_np.T
    hard_idx = np.zeros(n, dtype=np.int64)
    for i in range(n):
        row = sim_mat[i].copy()
        for j in range(n):
            if j == i or val_domains[j] != val_domains[i]:
                row[j] = -1e9
        hard_idx[i] = int(np.argmax(row))
    rng_sw = np.random.default_rng(2026)
    rand_idx = np.array([int(rng_sw.choice([j for j in range(n) if j != i])) for i in range(n)], dtype=np.int64)
    d_idx = [i for i, s in enumerate(orig_strs) if re.search(r"[0-9]", s)]

    e3_summary: dict = {"binder_ckpt": binder_ckpt_path.name, "hybrid_lex_bits": hyb_lex_bits, "n_digits": len(d_idx)}
    for atk in ("clean", "jpeg50"):
        lat_v4 = torch.load(lat_dir / f"V4_learned_allocator__{atk}.pt", map_location="cpu", weights_only=True)
        lat_nw = torch.load(lat_dir / f"no_wm__{atk}.pt", map_location="cpu", weights_only=True)

        def _eval_e3(lats_t: torch.Tensor, txt_list: list[str], zt_arr: np.ndarray, idxs=None):
            use_idx = list(range(n)) if idxs is None else idxs
            rhos, zvs, zbs = [], [], []
            for i in use_idx:
                zv, zb = compute_visual_fm_z_scores(
                    lats_t[i : i + 1].float(), txt_list[i], km, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True
                )
                zvs.append(zv)
                zbs.append(zb)
                rhos.append(compute_binding_ratio(zv, zb, c_base=10, c_bind=6))
            return {
                "mean_zv": round(float(np.mean(zvs)), 3),
                "mean_zb": round(float(np.mean(zbs)), 3),
                "mean_rho": round(float(np.mean(rhos)), 4),
                "rho_arr": np.asarray(rhos, dtype=np.float32),
                "zb_arr": np.asarray(zbs, dtype=np.float32),
                "zv_arr": np.asarray(zvs, dtype=np.float32),
                "zt_arr": np.asarray([zt_arr[i] for i in use_idx], dtype=np.float32),
            }

        sc = {
            "intact_orig": _eval_e3(lat_v4, orig_strs, zt_orig),
            "paraphrase_rew1": _eval_e3(lat_v4, rew1_strs, zt_rew1),
            "dual_wm_rand_swap": _eval_e3(lat_v4, [orig_strs[i] for i in rand_idx], zt_orig[rand_idx]),
            "hard_same_topic_swap": _eval_e3(lat_v4, [orig_strs[i] for i in hard_idx], zt_orig[hard_idx]),
            "human_text_swap": _eval_e3(lat_v4, nowm_strs, zt_nowm),
            "human_img_swap": _eval_e3(lat_nw, orig_strs, zt_orig),
            "num_tampered": _eval_e3(lat_v4, num_strs, zt_orig, idxs=d_idx),
            "unwatermarked": _eval_e3(lat_nw, nowm_strs, zt_nowm),
        }

        pair_eval = {}
        for pname, neg_k, pos_k in [
            ("orig_vs_rand", "intact_orig", "dual_wm_rand_swap"),
            ("orig_vs_hard", "intact_orig", "hard_same_topic_swap"),
            ("rew1_vs_rand", "paraphrase_rew1", "dual_wm_rand_swap"),
            ("rew1_vs_hard", "paraphrase_rew1", "hard_same_topic_swap"),
            ("orig_vs_num_tampered", "intact_orig", "num_tampered"),
        ]:
            # Only match digit-containing intact_orig when comparing num_tampered
            r_neg = sc[neg_k]["rho_arr"][d_idx] if pos_k == "num_tampered" else sc[neg_k]["rho_arr"]
            r_pos = sc[pos_k]["rho_arr"]
            auroc_rho, tpr1_rho, tau1_rho = compute_auroc_and_tpr_at_fpr(-r_pos, -r_neg, target_fpr=0.01)
            pair_eval[pname] = {
                "auroc_rho": round(float(auroc_rho), 4),
                "tpr_at_1pct_far_rho": round(float(tpr1_rho), 4),
                "tau_rho_1pct_far": round(float(-tau1_rho), 4),
            }

        # Calibrate unified three-state thresholds strictly on clean Val=500
        if atk == "clean":
            rew_rho = sc["paraphrase_rew1"]["rho_arr"]
            hard_rho = sc["hard_same_topic_swap"]["rho_arr"]
            # Keep rew1 false-splice rate <= 3% while setting upper intact threshold above 90% of hard_same_topic
            tau_spliced = float(np.clip(np.quantile(rew_rho, 0.025), 0.25, 0.55))
            tau_intact = float(np.clip(max(tau_spliced + 0.15, np.quantile(hard_rho, 0.90)), 0.50, 0.85))
            e3_summary["calibrated_three_state_thresholds"] = {
                "tau_spliced": round(tau_spliced, 4),
                "tau_intact": round(tau_intact, 4),
            }

        e3_summary[atk] = {
            "scenarios": {
                k: {kk: vv for kk, vv in v.items() if not isinstance(vv, np.ndarray)} for k, v in sc.items()
            },
            "pair_auroc": pair_eval,
        }

    # Apply the frozen Val-calibrated 3-state detector to report unified triage rates
    tau_sp = e3_summary["calibrated_three_state_thresholds"]["tau_spliced"]
    tau_in = e3_summary["calibrated_three_state_thresholds"]["tau_intact"]
    det_v4 = CalibratedMaxStoufferDetector(
        target_fpr=0.01,
        correction="sidak",
        rho_spliced_thresh=tau_sp,
        rho_intact_thresh=tau_in,
    )
    for atk in ("clean", "jpeg50"):
        lat_v4 = torch.load(lat_dir / f"V4_learned_allocator__{atk}.pt", map_location="cpu", weights_only=True)
        lat_nw = torch.load(lat_dir / f"no_wm__{atk}.pt", map_location="cpu", weights_only=True)
        tri_res = {}
        for sname, lats_t, txts, zts in [
            ("intact_orig", lat_v4, orig_strs, zt_orig),
            ("paraphrase_rew1", lat_v4, rew1_strs, zt_rew1),
            ("dual_wm_rand_swap", lat_v4, [orig_strs[i] for i in rand_idx], zt_orig[rand_idx]),
            ("hard_same_topic_swap", lat_v4, [orig_strs[i] for i in hard_idx], zt_orig[hard_idx]),
            ("human_text_swap", lat_v4, nowm_strs, zt_nowm),
            ("human_img_swap", lat_nw, orig_strs, zt_orig),
        ]:
            counts = {"intact": 0, "uncertain": 0, "spliced": 0, "unattributed": 0}
            for i in range(n):
                zv, zb = compute_visual_fm_z_scores(
                    lats_t[i : i + 1].float(), txts[i], km, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True
                )
                r = det_v4.score(float(zts[i]), float(zv), float(zb))
                counts[r.integrity_state] += 1
            tri_res[sname] = {k: round(v / float(n), 4) for k, v in counts.items()}
        e3_summary[atk]["unified_three_state_rates"] = tri_res

    final_summary = {
        "n_val": n,
        "vram": vram_log,
        "fidelity": fidelity_summary,
        "robustness": robustness_summary,
        "e3_binding": e3_summary,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    _dump_json(v4 / "val500_gate_summary.json", final_summary)
    _dump_json(Path("docs/results/v4_val500_gate_summary.json"), final_summary)
    print(f"\n[Milestone 4 Val=500 Gate DONE] in {final_summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
