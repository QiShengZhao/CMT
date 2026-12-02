import argparse
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim
import torch
import torch.nn.functional as F

from cmltw.attacks import apply_image_attack
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import compute_visual_fm_z_scores
from cmltw.eval import CLIPScoreEvaluator, compute_auroc_and_tpr_at_fpr, compute_psnr
from cmltw.watermark import DualLayerKeyManager, VisualFMInjector


DIAG_PROMPTS = [
    # 12 natural foreground/background scenes
    ("nat_01", "A golden retriever sitting on green grass in front of a blurred autumn forest", "The retriever sits calmly on the sunlit lawn."),
    ("nat_02", "A red vintage sports car parked on a coastal highway with ocean waves behind", "The 1967 coupe is parked near the cliff overlook."),
    ("nat_03", "A snowy owl perched on a pine branch against a dark starry winter sky", "The owl watches silently from the frosted pine."),
    ("nat_04", "A ceramic teapot and two teacups on a wooden table near a sunlit window", "Fresh oolong tea steams in the afternoon light."),
    ("nat_05", "An astronaut standing on red Martian sand with distant rocky mountains", "The crew member collects a basalt core sample."),
    ("nat_06", "A monarch butterfly resting on a bright purple lavender flower in a garden", "The butterfly feeds on nectar in warm sunlight."),
    ("nat_07", "A lighthouse on a rocky cliff surrounded by stormy grey sea waves", "The beacon rotates every twelve seconds in fog."),
    ("nat_08", "A chef plating gourmet pasta on a white porcelain dish in a cozy kitchen", "The dish is garnished with fresh basil leaves."),
    ("nat_09", "A traditional Japanese red torii gate standing in calm lake water at sunrise", "Morning mist drifts across the mountain lake."),
    ("nat_10", "A Siberian tiger walking through a bamboo forest with dappled sunlight", "The tiger patrols its territory near the stream."),
    ("nat_11", "A hot air balloon floating above Cappadocia valleys during golden hour", "Dozens of balloons rise into the cool dawn air."),
    ("nat_12", "A violin resting on antique sheet music on a dark mahogany desk", "The spruce top shows fine handcrafted varnish."),
    # 12 structured / text-bearing / scientific scenes
    ("sci_01", "A clean scientific bar chart showing global temperature anomaly from 1980 to 2024 on white background", "Global anomaly reached +1.48 C in 2024."),
    ("sci_02", "A street sign reading STOP in bold white letters on a red octagon against a blue sky", "The red octagonal sign stands at the intersection."),
    ("sci_03", "A detailed technical blueprint diagram of a jet turbine engine on dark blue paper", "The compressor achieves a 32:1 pressure ratio."),
    ("sci_04", "A wooden coffee shop chalkboard sign with the word COFFEE written neatly in chalk", "Fresh espresso is brewed every morning at 7 AM."),
    ("sci_05", "A minimalist line graph of quarterly revenue growth on a clean grid with axis labels", "Quarterly revenue increased by 24.5 percent."),
    ("sci_06", "A vintage book cover with bold gold typography on a deep navy leather binding", "First edition printed in London in 1894."),
    ("sci_07", "A chemistry laboratory flask with glowing blue solution next to a digital pH meter reading 7.4", "Buffer solution stabilized at pH 7.40."),
    ("sci_08", "A modern airport departure board displaying flight numbers and times in crisp yellow text", "Flight LH401 departs from Gate B12 at 14:30."),
    ("sci_09", "An architectural elevation drawing of a glass museum building with clean geometric lines", "The atrium spans 48 meters in clear width."),
    ("sci_10", "A medical MRI brain scan displayed on a clinical monitor in a radiology room", "No acute abnormalities detected in the scan."),
    ("sci_11", "A colorful infographic pie chart showing renewable energy share on a light grey background", "Solar and wind account for 41.2 percent total."),
    ("sci_12", "A neon storefront sign reading OPEN glowing in pink and cyan against a brick wall", "The bakery stays open until 10 PM daily."),
]


def compute_spatial_fidelity(
    ref_img: Image.Image,
    wm_img: Image.Image,
    cfg_sens_map: torch.Tensor,
) -> dict:
    ref_np = np.asarray(ref_img.convert("RGB"), dtype=np.float32) / 255.0
    wm_np = np.asarray(wm_img.convert("RGB"), dtype=np.float32) / 255.0
    full_ssim = float(ssim(ref_np, wm_np, channel_axis=2, data_range=1.0))
    psnr = float(compute_psnr(ref_img, wm_img))

    # Upsample cfg_sens_map [1, 1, H_lat, W_lat] -> [H_img, W_img]
    h_img, w_img = ref_np.shape[:2]
    sens_up = F.interpolate(cfg_sens_map.float(), size=(h_img, w_img), mode="bilinear", align_corners=False)[0, 0].numpy()
    q70 = float(np.quantile(sens_up, 0.70))
    q30 = float(np.quantile(sens_up, 0.30))
    fg_mask = sens_up >= q70
    bg_mask = sens_up <= q30

    diff_l1 = np.abs(ref_np - wm_np).mean(axis=2)
    fg_l1 = float(diff_l1[fg_mask].mean()) if fg_mask.any() else 0.0
    bg_l1 = float(diff_l1[bg_mask].mean()) if bg_mask.any() else 0.0
    fg_bg_ratio = fg_l1 / (bg_l1 + 1e-6)

    # Local SSIM map to isolate FG SSIM vs BG SSIM
    _, ssim_map = ssim(ref_np, wm_np, channel_axis=2, data_range=1.0, full=True)
    ssim_2d = ssim_map.mean(axis=2)
    fg_ssim = float(ssim_2d[fg_mask].mean()) if fg_mask.any() else full_ssim
    bg_ssim = float(ssim_2d[bg_mask].mean()) if bg_mask.any() else full_ssim

    return {
        "ssim": full_ssim,
        "fg_ssim": fg_ssim,
        "bg_ssim": bg_ssim,
        "psnr": psnr,
        "fg_l1": fg_l1,
        "bg_l1": bg_l1,
        "fg_bg_l1_ratio": fg_bg_ratio,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage A1: Show-o2 Flow Matching Mechanism Diagnostic")
    parser.add_argument("--num-samples", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--gamma-vis", type=float, default=0.25)
    parser.add_argument("--invert-steps", type=int, default=15)
    parser.add_argument("--out-dir", type=str, default="outputs/stage_a1_showo2_diag")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    prompts = DIAG_PROMPTS[: args.num_samples]
    n = len(prompts)

    adapter = ShowO2Adapter(num_inference_steps=20)
    print("[Stage A1] Loading Show-o2-1.5B...", flush=True)
    adapter.load(eager_attention=False)
    clip_eval = CLIPScoreEvaluator()
    clip_eval.load()

    km = DualLayerKeyManager(master_key=b"cm-ltw-stage-a1-diag-key")
    vis_inj = VisualFMInjector(
        km,
        gamma_vis=args.gamma_vis,
        orthogonal_channels=True,
        bind_channel_frac=0.375,  # 10 base channels + 6 bind channels (out of 16)
    )

    # Fixed initial noises per prompt for exact apples-to-apples comparison
    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    g_noise = torch.Generator(device="cpu").manual_seed(2026)
    fixed_z0 = torch.randn((n, adapter.image_latent_dim, h_lat, w_lat), generator=g_noise, dtype=torch.float32)

    modes = [
        ("no_wm", "no_wm", False),
        ("static_z0", "static_z0", False),
        ("old_random_z0", "old_random_z0", False),
        ("probe_z0", "probe_z0", False),
        ("probe_z0_eq", "probe_z0", True),
        ("mid_velocity", "mid_velocity", False),
        ("mid_velocity_eq", "mid_velocity", True),
    ]

    ref_images: list[Image.Image] = []
    ref_cfg_maps: list[torch.Tensor] = []
    summary = {"config": vars(args), "modes": {}}
    all_records = []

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
                probe_steps=4,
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

        # Save first 4 prompts for visual inspection
        for i in range(min(4, n)):
            imgs[i].save(img_dir / f"{prompts[i][0]}_{label}.png")

        # Batched reverse ODE inversion on Clean, JPEG-70, JPEG-50, Noise, Crop-75
        img_prompts = [p[1] for p in prompts]
        prec_texts = [p[2] for p in prompts]
        attack_imgs = {
            "clean": imgs,
            "jpg70": [apply_image_attack(im, "jpeg_70", seed=100 + i) for i, im in enumerate(imgs)],
            "jpg50": [apply_image_attack(im, "jpeg_50", seed=200 + i) for i, im in enumerate(imgs)],
            "noise": [apply_image_attack(im, "noise_03", seed=300 + i) for i, im in enumerate(imgs)],
            "crop75": [apply_image_attack(im, "crop_75", seed=400 + i) for i, im in enumerate(imgs)],
        }

        z_scores = {k: {"vis": [], "bind": []} for k in attack_imgs}
        z_bind_spliced = []

        for atk_name, atk_list in attack_imgs.items():
            for start in range(0, n, args.batch_size):
                end = min(n, start + args.batch_size)
                z0_hat_batch = adapter.invert_image_batch(
                    atk_list[start:end], img_prompts[start:end], steps=args.invert_steps
                )
                for j in range(end - start):
                    idx = start + j
                    zv, zb = compute_visual_fm_z_scores(
                        z0_hat_batch[j : j + 1],
                        prec_texts[idx],
                        km,
                        orthogonal_channels=True,
                        bind_channel_frac=0.375,
                    )
                    z_scores[atk_name]["vis"].append(zv)
                    z_scores[atk_name]["bind"].append(zb)
                    if atk_name == "clean":
                        wrong_txt = prec_texts[(idx + 7) % n]
                        _, zb_sp = compute_visual_fm_z_scores(
                            z0_hat_batch[j : j + 1],
                            wrong_txt,
                            km,
                            orthogonal_channels=True,
                            bind_channel_frac=0.375,
                        )
                        z_bind_spliced.append(zb_sp)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Fidelity metrics
        clip_scores = clip_eval.score_batch(imgs, img_prompts)
        fid_list = [compute_spatial_fidelity(ref_images[i], imgs[i], ref_cfg_maps[i]) for i in range(n)]

        # Gate stats on FG vs BG
        pv_fg_list, pv_bg_list = [], []
        for i in range(n):
            pv = gen_items[i]["p_v_map"][0, 0].numpy()
            cs = ref_cfg_maps[i][0, 0].numpy()
            pv_fg_list.append(float(pv[cs >= np.quantile(cs, 0.70)].mean()))
            pv_bg_list.append(float(pv[cs <= np.quantile(cs, 0.30)].mean()))

        sp_auroc, _, _ = compute_auroc_and_tpr_at_fpr(z_scores["clean"]["bind"], z_bind_spliced, target_fpr=0.05)

        m_sum = {
            "clip_score": round(float(np.mean(clip_scores)), 3),
            "ssim": round(float(np.mean([f["ssim"] for f in fid_list])), 4),
            "fg_ssim": round(float(np.mean([f["fg_ssim"] for f in fid_list])), 4),
            "bg_ssim": round(float(np.mean([f["bg_ssim"] for f in fid_list])), 4),
            "psnr_db": round(float(np.mean([f["psnr"] for f in fid_list])), 2),
            "fg_bg_l1_ratio": round(float(np.mean([f["fg_bg_l1_ratio"] for f in fid_list])), 3),
            "p_v_fg": round(float(np.mean(pv_fg_list)), 3),
            "p_v_bg": round(float(np.mean(pv_bg_list)), 3),
            "z_vis_clean": round(float(np.mean(z_scores["clean"]["vis"])), 2),
            "z_vis_jpg70": round(float(np.mean(z_scores["jpg70"]["vis"])), 2),
            "z_vis_jpg50": round(float(np.mean(z_scores["jpg50"]["vis"])), 2),
            "z_vis_noise": round(float(np.mean(z_scores["noise"]["vis"])), 2),
            "z_vis_crop75": round(float(np.mean(z_scores["crop75"]["vis"])), 2),
            "z_bind_clean": round(float(np.mean(z_scores["clean"]["bind"])), 2),
            "z_bind_jpg50": round(float(np.mean(z_scores["jpg50"]["bind"])), 2),
            "z_bind_spliced": round(float(np.mean(z_bind_spliced)), 2),
            "splice_auroc": round(float(sp_auroc), 4),
            "tpr_clean_z271": round(float(np.mean([z > 2.712 for z in z_scores["clean"]["vis"]])), 4),
            "tpr_jpg50_z271": round(float(np.mean([z > 2.712 for z in z_scores["jpg50"]["vis"]])), 4),
            "tpr_noise_z271": round(float(np.mean([z > 2.712 for z in z_scores["noise"]["vis"]])), 4),
            "tpr_crop75_z271": round(float(np.mean([z > 2.712 for z in z_scores["crop75"]["vis"]])), 4),
            "elapsed_s": round(time.time() - t0, 1),
        }
        summary["modes"][label] = m_sum
        print(f"[Stage A1] {label:16s} | CLIP={m_sum['clip_score']:.3f} FG_SSIM={m_sum['fg_ssim']:.4f} "
              f"FG/BG_L1={m_sum['fg_bg_l1_ratio']:.3f} | Zv={m_sum['z_vis_clean']:.2f} "
              f"JPG50={m_sum['z_vis_jpg50']:.2f} Noise={m_sum['z_vis_noise']:.2f} Crop75={m_sum['z_vis_crop75']:.2f} | "
              f"Zb={m_sum['z_bind_clean']:.2f} Splice={m_sum['splice_auroc']:.4f} ({m_sum['elapsed_s']}s)", flush=True)

        for i in range(n):
            all_records.append({
                "mode": label,
                "sample_id": prompts[i][0],
                "clip": clip_scores[i],
                **fid_list[i],
                "z_vis_clean": z_scores["clean"]["vis"][i],
                "z_vis_jpg50": z_scores["jpg50"]["vis"][i],
                "z_vis_noise": z_scores["noise"]["vis"][i],
                "z_vis_crop75": z_scores["crop75"]["vis"][i],
                "z_bind_clean": z_scores["clean"]["bind"][i],
                "z_bind_spliced": z_bind_spliced[i],
            })

    summary["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    summary["total_elapsed_s"] = round(time.time() - t_all, 1)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out_dir / "records.jsonl", "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")
    print(f"\n[Stage A1] Done in {summary['total_elapsed_s']}s | Peak VRAM={summary['peak_vram_gb']} GB", flush=True)


if __name__ == "__main__":
    main()
