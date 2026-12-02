import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
from PIL import Image
from scipy.stats import norm
import torch
import torch.nn.functional as F

from cmltw.attacks import apply_image_attack
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import compute_visual_fm_z_scores, compute_visual_fm_z_scores_sync
from cmltw.eval import CLIPScoreEvaluator, compute_auroc_and_tpr_at_fpr
from cmltw.watermark import DualLayerKeyManager, VisualFMInjector
from diagnose_showo2_fm import DIAG_PROMPTS, compute_spatial_fidelity


def _summarize_fidelity(fid_list: list[dict], clip_list: list[float], pv_fg: list[float], pv_bg: list[float]) -> dict:
    return {
        "clip_score": round(float(np.mean(clip_list)), 3),
        "psnr_db": round(float(np.mean([f["psnr"] for f in fid_list])), 2),
        "ssim": round(float(np.mean([f["ssim"] for f in fid_list])), 4),
        "fg_ssim": round(float(np.mean([f["fg_ssim"] for f in fid_list])), 4),
        "bg_ssim": round(float(np.mean([f["bg_ssim"] for f in fid_list])), 4),
        "fg_bg_l1_ratio": round(float(np.mean([f["fg_bg_l1_ratio"] for f in fid_list])), 3),
        "p_v_fg": round(float(np.mean(pv_fg)), 3),
        "p_v_bg": round(float(np.mean(pv_bg)), 3),
    }


@torch.inference_mode()
def run_null_calibration_gpu(
    no_wm_latents_by_atk: dict[str, list[torch.Tensor]],
    prec_texts: list[str],
    num_null_keys: int = 50,
    area_scales: tuple[float, ...] = (1.0, 0.75, 0.50),
    bind_channel_frac: float = 0.375,
) -> dict:
    """
    Evaluate 24 * 50 = 1200 null-hypothesis trials per attack on CUDA to calibrate
    raw and multi-scale sync distributions without bias.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    first_x = next(iter(no_wm_latents_by_atk.values()))[0]
    _, c, h, w = first_x.shape
    c_bind = max(1, min(c - 1, int(round(c * bind_channel_frac))))
    c_base = c - c_bind

    # Precompute 50 random base patterns on CUDA
    null_kms = [DualLayerKeyManager(master_key=f"null-key-{k}".encode()) for k in range(num_null_keys)]
    pat_list = []
    for km_k in null_kms:
        g_base = torch.Generator(device="cpu").manual_seed(km_k.get_vis_base_seed(0) & ((1 << 63) - 1))
        pat_list.append(torch.randn((1, c_base, h, w), generator=g_base, dtype=torch.float32))
    pats = torch.cat(pat_list, dim=0).to(device)  # [K, c_base, H, W]
    pats_flat = pats.view(num_null_keys, -1)

    # Precompute total hypotheses M
    total_m = 0
    scale_shapes = []
    for area in area_scales:
        lin = math.sqrt(float(area))
        ch = max(4, min(h, int(round(h * lin))))
        cw = max(4, min(w, int(round(w * lin))))
        scale_shapes.append((ch, cw))
        total_m += (h - ch + 1) * (w - cw + 1)
    tau_sync = float(norm.isf(1.0 - (1.0 - 0.01) ** (1.0 / max(1, total_m))))

    null_summary = {"num_trials_per_atk": len(prec_texts) * num_null_keys, "M": total_m, "tau_sync": round(tau_sync, 4)}
    n_base = float(c_base * h * w)

    for atk_name, lat_list in no_wm_latents_by_atk.items():
        raw_vals = []
        sync_vals = []
        for x_cpu in lat_list:
            x = x_cpu.to(device=device, dtype=torch.float32)[:, :c_base]  # [1, c_base, H, W]
            xf = x.reshape(-1)
            xf = (xf - xf.mean()) / (xf.std() + 1e-8)
            z_raw = (pats_flat @ xf) / math.sqrt(n_base)
            raw_vals.extend(z_raw.cpu().tolist())

            max_per_key = torch.full((num_null_keys,), -1e9, device=device, dtype=torch.float32)
            for ch, cw in scale_shapes:
                xb = x if (ch == h and cw == w) else F.interpolate(x, size=(ch, cw), mode="bilinear", align_corners=False)
                xb = (xb - xb.mean()) / (xb.std() + 1e-8)
                # [1, K, H-ch+1, W-cw+1] using weight=[K, c_base, ch, cw]? Easier: conv2d(pats [K,c_base,H,W], xb [1,c_base,ch,cw]) -> [K, 1, oh, ow]
                corr = F.conv2d(pats, xb) / math.sqrt(float(c_base * ch * cw))
                cur_max = corr.view(num_null_keys, -1).max(dim=1).values
                max_per_key = torch.maximum(max_per_key, cur_max)
            sync_vals.extend(max_per_key.cpu().tolist())

        raw_arr = np.asarray(raw_vals, dtype=np.float64)
        sync_arr = np.asarray(sync_vals, dtype=np.float64)
        null_summary[atk_name] = {
            "raw_mean": round(float(raw_arr.mean()), 4),
            "raw_std": round(float(raw_arr.std()), 4),
            "raw_fpr_2326": round(float(np.mean(raw_arr > 2.3263)), 4),
            "raw_fpr_2712": round(float(np.mean(raw_arr > 2.712)), 4),
            "sync_mean": round(float(sync_arr.mean()), 4),
            "sync_std": round(float(sync_arr.std()), 4),
            "sync_fpr_tau_sync": round(float(np.mean(sync_arr > tau_sync)), 4),
        }
    return null_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage A2: Disentangle Mid-Step vs CFG Selectivity + Null Calibration + Crop Sync")
    parser.add_argument("--num-samples", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--gamma-vis", type=float, default=0.25)
    parser.add_argument("--invert-steps", type=int, default=15)
    parser.add_argument("--out-dir", type=str, default="outputs/stage_a2_ablation")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prompts = DIAG_PROMPTS[: args.num_samples]
    n = len(prompts)
    nat_idx = [i for i, p in enumerate(prompts) if p[0].startswith("nat_")]
    sci_idx = [i for i, p in enumerate(prompts) if p[0].startswith("sci_")]

    adapter = ShowO2Adapter(num_inference_steps=20)
    print("[Stage A2] Loading Show-o2-1.5B...", flush=True)
    adapter.load(eager_attention=False)
    clip_eval = CLIPScoreEvaluator()
    clip_eval.load()

    km = DualLayerKeyManager(master_key=b"cm-ltw-stage-a2-ablation-key")
    vis_inj = VisualFMInjector(
        km,
        gamma_vis=args.gamma_vis,
        orthogonal_channels=True,
        bind_channel_frac=0.375,
    )

    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    g_noise = torch.Generator(device="cpu").manual_seed(2026)
    fixed_z0 = torch.randn((n, adapter.image_latent_dim, h_lat, w_lat), generator=g_noise, dtype=torch.float32)

    modes = [
        ("no_wm", "no_wm", False),
        ("static_z0", "static_z0", False),
        ("static_mid_velocity", "static_mid_velocity", False),
        ("mid_velocity", "mid_velocity", False),
        ("mid_velocity_eq", "mid_velocity", True),
    ]

    ref_images: list[Image.Image] = []
    ref_cfg_maps: list[torch.Tensor] = []
    summary = {"config": vars(args), "modes": {}}
    no_wm_latents_by_atk: dict[str, list[torch.Tensor]] = {}

    t_all = time.time()
    for label, wm_mode, preserve_energy in modes:
        t0 = time.time()
        gen_items = []
        for start in range(0, n, args.batch_size):
            end = min(n, start + args.batch_size)
            chunk = prompts[start:end]
            res = adapter.generate_image_batch_selective(
                image_prompts=[c[1] for c in chunk],
                preceding_texts=[c[2] for c in chunk],
                wm_mode=wm_mode,
                vis_injector=vis_inj if wm_mode != "no_wm" else None,
                key_manager=km,
                init_noise=fixed_z0[start:end],
                mid_start_step=4,
                mid_end_step=14,
                preserve_energy=preserve_energy,
            )
            gen_items.extend(res)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        imgs = [g["image"] for g in gen_items]
        if label == "no_wm":
            ref_images = imgs
            ref_cfg_maps = [g["cfg_sens_map"] for g in gen_items]

        img_prompts = [p[1] for p in prompts]
        prec_texts = [p[2] for p in prompts]
        attack_imgs = {
            "clean": imgs,
            "jpg50": [apply_image_attack(im, "jpeg_50", seed=200 + i) for i, im in enumerate(imgs)],
            "noise": [apply_image_attack(im, "noise_03", seed=300 + i) for i, im in enumerate(imgs)],
            "crop75": [apply_image_attack(im, "crop_75", seed=400 + i) for i, im in enumerate(imgs)],
        }

        z_raw = {k: {"vis": [], "bind": []} for k in attack_imgs}
        z_sync = {k: {"vis": [], "bind": []} for k in attack_imgs}
        z_bind_spliced_clean = []
        z_bind_spliced_jpg50 = []
        total_m = 1

        for atk_name, atk_list in attack_imgs.items():
            lat_cpu_list = []
            for start in range(0, n, args.batch_size):
                end = min(n, start + args.batch_size)
                z0_hat_batch = adapter.invert_image_batch(
                    atk_list[start:end], img_prompts[start:end], steps=args.invert_steps
                )
                for j in range(end - start):
                    idx = start + j
                    lat = z0_hat_batch[j : j + 1]
                    lat_cpu_list.append(lat)
                    zv, zb = compute_visual_fm_z_scores(
                        lat, prec_texts[idx], km, orthogonal_channels=True, bind_channel_frac=0.375
                    )
                    zv_s, zb_s, total_m = compute_visual_fm_z_scores_sync(
                        lat.to(adapter.device), prec_texts[idx], km, orthogonal_channels=True, bind_channel_frac=0.375
                    )
                    z_raw[atk_name]["vis"].append(zv)
                    z_raw[atk_name]["bind"].append(zb)
                    z_sync[atk_name]["vis"].append(zv_s)
                    z_sync[atk_name]["bind"].append(zb_s)
                    if atk_name in ("clean", "jpg50"):
                        wrong_txt = prec_texts[(idx + 7) % n]
                        _, zb_sp = compute_visual_fm_z_scores(
                            lat, wrong_txt, km, orthogonal_channels=True, bind_channel_frac=0.375
                        )
                        if atk_name == "clean":
                            z_bind_spliced_clean.append(zb_sp)
                        else:
                            z_bind_spliced_jpg50.append(zb_sp)
            if label == "no_wm":
                no_wm_latents_by_atk[atk_name] = lat_cpu_list
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        tau_sync = float(norm.isf(1.0 - (1.0 - 0.01) ** (1.0 / max(1, total_m))))

        clip_scores = clip_eval.score_batch(imgs, img_prompts)
        fid_list = [compute_spatial_fidelity(ref_images[i], imgs[i], ref_cfg_maps[i]) for i in range(n)]

        pv_fg_list, pv_bg_list = [], []
        for i in range(n):
            pv = gen_items[i]["p_v_map"][0, 0].numpy()
            cs = ref_cfg_maps[i][0, 0].numpy()
            pv_fg_list.append(float(pv[cs >= np.quantile(cs, 0.70)].mean()))
            pv_bg_list.append(float(pv[cs <= np.quantile(cs, 0.30)].mean()))

        sp_auroc_clean, _, _ = compute_auroc_and_tpr_at_fpr(z_raw["clean"]["bind"], z_bind_spliced_clean, target_fpr=0.05)
        sp_auroc_jpg50, _, _ = compute_auroc_and_tpr_at_fpr(z_raw["jpg50"]["bind"], z_bind_spliced_jpg50, target_fpr=0.05)

        m_sum = {
            "fidelity_all": _summarize_fidelity(fid_list, clip_scores, pv_fg_list, pv_bg_list),
            "fidelity_nat": _summarize_fidelity(
                [fid_list[i] for i in nat_idx],
                [clip_scores[i] for i in nat_idx],
                [pv_fg_list[i] for i in nat_idx],
                [pv_bg_list[i] for i in nat_idx],
            ),
            "fidelity_sci": _summarize_fidelity(
                [fid_list[i] for i in sci_idx],
                [clip_scores[i] for i in sci_idx],
                [pv_fg_list[i] for i in sci_idx],
                [pv_bg_list[i] for i in sci_idx],
            ),
            "raw_z": {
                "vis_clean": round(float(np.mean(z_raw["clean"]["vis"])), 2),
                "vis_jpg50": round(float(np.mean(z_raw["jpg50"]["vis"])), 2),
                "vis_noise": round(float(np.mean(z_raw["noise"]["vis"])), 2),
                "vis_crop75": round(float(np.mean(z_raw["crop75"]["vis"])), 2),
                "bind_clean": round(float(np.mean(z_raw["clean"]["bind"])), 2),
                "bind_jpg50": round(float(np.mean(z_raw["jpg50"]["bind"])), 2),
                "splice_auroc_clean": round(float(sp_auroc_clean), 4),
                "splice_auroc_jpg50": round(float(sp_auroc_jpg50), 4),
                "tpr_clean_2712": round(float(np.mean([z > 2.712 for z in z_raw["clean"]["vis"]])), 4),
                "tpr_jpg50_2712": round(float(np.mean([z > 2.712 for z in z_raw["jpg50"]["vis"]])), 4),
                "tpr_noise_2712": round(float(np.mean([z > 2.712 for z in z_raw["noise"]["vis"]])), 4),
                "tpr_crop75_2712": round(float(np.mean([z > 2.712 for z in z_raw["crop75"]["vis"]])), 4),
            },
            "sync_z": {
                "M": total_m,
                "tau_sync": round(tau_sync, 4),
                "vis_clean": round(float(np.mean(z_sync["clean"]["vis"])), 2),
                "vis_jpg50": round(float(np.mean(z_sync["jpg50"]["vis"])), 2),
                "vis_noise": round(float(np.mean(z_sync["noise"]["vis"])), 2),
                "vis_crop75": round(float(np.mean(z_sync["crop75"]["vis"])), 2),
                "tpr_clean_sync": round(float(np.mean([z > tau_sync for z in z_sync["clean"]["vis"]])), 4),
                "tpr_jpg50_sync": round(float(np.mean([z > tau_sync for z in z_sync["jpg50"]["vis"]])), 4),
                "tpr_noise_sync": round(float(np.mean([z > tau_sync for z in z_sync["noise"]["vis"]])), 4),
                "tpr_crop75_sync": round(float(np.mean([z > tau_sync for z in z_sync["crop75"]["vis"]])), 4),
            },
            "elapsed_s": round(time.time() - t0, 1),
        }
        summary["modes"][label] = m_sum
        fa = m_sum["fidelity_all"]
        fs = m_sum["fidelity_sci"]
        rz = m_sum["raw_z"]
        sz = m_sum["sync_z"]
        print(
            f"[A2] {label:20s} | ALL SSIM={fa['ssim']:.4f} FG_SSIM={fa['fg_ssim']:.4f} PSNR={fa['psnr_db']:.2f} | "
            f"SCI FG_SSIM={fs['fg_ssim']:.4f} FG/BG={fs['fg_bg_l1_ratio']:.2f} | "
            f"Raw Zv={rz['vis_clean']:.2f}/J50={rz['vis_jpg50']:.2f}/N={rz['vis_noise']:.2f} SpJ50={rz['splice_auroc_jpg50']:.4f} | "
            f"Sync Crop75 Z={sz['vis_crop75']:.2f} TPR={sz['tpr_crop75_sync']:.2f} ({m_sum['elapsed_s']}s)",
            flush=True,
        )

    print("[Stage A2] Running 1200-trial null calibration on CUDA...", flush=True)
    summary["null_calibration_1200"] = run_null_calibration_gpu(
        no_wm_latents_by_atk, [p[2] for p in prompts], num_null_keys=50
    )
    summary["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    summary["total_elapsed_s"] = round(time.time() - t_all, 1)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Stage A2] Null calibration:", json.dumps(summary["null_calibration_1200"], indent=2), flush=True)
    print(f"[Stage A2] Done in {summary['total_elapsed_s']}s | Peak VRAM={summary['peak_vram_gb']} GB", flush=True)


if __name__ == "__main__":
    main()
