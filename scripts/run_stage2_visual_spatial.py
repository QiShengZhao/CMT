import argparse
import gc
import json
from pathlib import Path
import time
import numpy as np
import torch

from cmltw.attacks import apply_image_attack
from cmltw.backbones.janus_adapter import JanusProAdapter
from cmltw.data import build_phase1_prompts
from cmltw.detection import CalibratedMaxStoufferDetector, compute_visual_ar_z_scores
from cmltw.eval import CLIPScoreEvaluator, compute_auroc_and_tpr_at_fpr, compute_psnr
from cmltw.watermark import DualLayerKeyManager, VisualARInjector


def main() -> None:
    parser = argparse.ArgumentParser(description="True Spatial Visual Selectivity & CLIPScore/PSNR Eval on Janus-Pro-7B")
    parser.add_argument("--num-general", type=int, default=20)
    parser.add_argument("--num-scientific", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--delta-vis", type=float, default=2.5)
    parser.add_argument("--out-dir", type=str, default="outputs/stage2_visual_spatial_7b")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    prompts = build_phase1_prompts(num_general=args.num_general, num_scientific=args.num_scientific)
    img_prompts = [p.image_prompt for p in prompts]
    ctx_texts = [p.text_prompt for p in prompts]

    adapter = JanusProAdapter(model_path="deepseek-ai/Janus-Pro-7B")
    print("[Visual-7B] Loading fixed backbone Janus-Pro-7B (4-bit NF4, eager attention)...", flush=True)
    adapter.load(eager_attention=True, load_in_4bit=True)

    km = DualLayerKeyManager(master_key=b"cm-ltw-stage2-visual-7b")
    vis_inj = VisualARInjector(km, gamma=0.25, delta=args.delta_vis, coupling_ratio=0.15)
    detector = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")

    outputs_by_mode = {}
    t0 = time.time()

    for mode in ["no_wm", "static", "cm_ltw"]:
        # Use identical seed per mode so PSNR directly measures watermark-induced visual distortion
        torch.manual_seed(42)
        np.random.seed(42)
        t_m = time.time()
        all_imgs, all_vis_ids = [], []
        for s in range(0, len(prompts), args.batch_size):
            chunk_p = img_prompts[s : s + args.batch_size]
            chunk_t = ctx_texts[s : s + args.batch_size]
            res = adapter.generate_image_batch(
                image_prompts=chunk_p,
                preceding_texts=chunk_t,
                modes=[mode] * len(chunk_p),
                vis_injector=vis_inj if mode != "no_wm" else None,
                key_manager=km,
                vis_seed_mode="contextual",
            )
            for k, (img, vids) in enumerate(res):
                all_imgs.append(img)
                all_vis_ids.append(vids)
                if s + k < 6:
                    img.save(img_dir / f"{prompts[s + k].sample_id}_{mode}.png")
            torch.cuda.empty_cache()

        # Evaluate Z_vis, JPEG-50 Z_vis, and Splicing Z_bind
        z_vis_list, z_jpg_list, z_bind_list, z_sp_list = [], [], [], []
        for i, (img, vids) in enumerate(zip(all_imgs, all_vis_ids)):
            zv, zb = compute_visual_ar_z_scores(vids, ctx_texts[i], km, adapter.codebook_size, gamma=0.25, seed_mode="contextual")
            _, zb_sp = compute_visual_ar_z_scores(vids, ctx_texts[(i + 9) % len(prompts)], km, adapter.codebook_size, gamma=0.25, seed_mode="contextual")
            img_jpg = apply_image_attack(img, "jpeg_50", seed=42 + i)
            zv_jpg, _ = compute_visual_ar_z_scores(adapter.encode_image_tokens(img_jpg), ctx_texts[i], km, adapter.codebook_size, gamma=0.25, seed_mode="contextual")
            z_vis_list.append(zv)
            z_jpg_list.append(zv_jpg)
            z_bind_list.append(zb)
            z_sp_list.append(zb_sp)

        outputs_by_mode[mode] = {
            "images": all_imgs,
            "z_vis": z_vis_list,
            "z_jpg": z_jpg_list,
            "z_bind": z_bind_list,
            "z_sp": z_sp_list,
            "elapsed_s": round(time.time() - t_m, 1),
        }
        print(
            f"[Visual-7B:{mode}] elapsed={outputs_by_mode[mode]['elapsed_s']}s | "
            f"Z_vis={np.mean(z_vis_list):.2f}, Z_jpg50={np.mean(z_jpg_list):.2f}, Z_bind={np.mean(z_bind_list):.2f}",
            flush=True,
        )

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    del adapter.model
    del adapter.processor
    del adapter
    gc.collect()
    torch.cuda.empty_cache()

    # Compute local CLIPScore & same-seed PSNR
    print("[Visual-7B] Computing CLIPScore (openai/clip-vit-base-patch32) & PSNR...", flush=True)
    clip_eval = CLIPScoreEvaluator()
    clip_eval.load()

    summary = {"num_samples": len(prompts), "peak_vram_gb": peak_vram}
    ref_imgs = outputs_by_mode["no_wm"]["images"]

    for mode in ["no_wm", "static", "cm_ltw"]:
        d = outputs_by_mode[mode]
        clip_scores = clip_eval.score_batch(d["images"], img_prompts)
        psnrs = [compute_psnr(im, ref) for im, ref in zip(d["images"], ref_imgs)] if mode != "no_wm" else [100.0]
        entry = {
            "elapsed_s": d["elapsed_s"],
            "clip_score": round(float(np.mean(clip_scores)), 3),
            "psnr_vs_no_wm_db": round(float(np.mean(psnrs)), 3),
            "mean_z_vis": round(float(np.mean(d["z_vis"])), 3),
            "mean_z_vis_jpeg50": round(float(np.mean(d["z_jpg"])), 3),
            "mean_z_bind_intact": round(float(np.mean(d["z_bind"])), 3),
            "mean_z_bind_spliced": round(float(np.mean(d["z_sp"])), 3),
            "sidak_tpr_vis_clean": round(float(np.mean([z > detector.threshold for z in d["z_vis"]])), 4),
            "sidak_tpr_vis_jpeg50": round(float(np.mean([z > detector.threshold for z in d["z_jpg"]])), 4),
        }
        if mode != "no_wm":
            sp_auroc, _, _ = compute_auroc_and_tpr_at_fpr(d["z_bind"], d["z_sp"], target_fpr=0.05)
            entry["splice_auroc"] = round(sp_auroc, 4)
        summary[mode] = entry

    clip_eval.unload()
    (out_dir / "visual_spatial_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Stage 2 Visual Spatial & Fidelity Summary (Janus-Pro-7B) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
