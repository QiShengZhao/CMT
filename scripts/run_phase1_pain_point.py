import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch

from cmltw.attacks import apply_image_attack, heuristic_paraphrase
from cmltw.backbones.janus_adapter import JanusProAdapter
from cmltw.data import build_phase1_prompts
from cmltw.detection import (
    CalibratedMaxStoufferDetector,
    compute_text_z_score,
    compute_visual_ar_z_scores,
)
from cmltw.eval import compute_auroc_and_tpr_at_fpr, numerical_factual_accuracy
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector, VisualARInjector


def _naive_linear_stouffer(z_t: float, z_v: float) -> float:
    return (z_t + z_v) / (2.0 ** 0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 Pain-Point Verification on Janus-Pro-1B")
    parser.add_argument("--num-general", type=int, default=25, help="General interleaved samples (max 50)")
    parser.add_argument("--num-scientific", type=int, default=25, help="Scientific samples (max 50)")
    parser.add_argument("--max-text-tokens", type=int, default=96)
    parser.add_argument("--image-batch-size", type=int, default=12, help="Batch size for parallel image AR decoding")
    parser.add_argument("--out-dir", type=str, default="outputs/phase1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    adapter = JanusProAdapter(model_path="deepseek-ai/Janus-Pro-1B")
    print("Loading Janus-Pro-1B...", flush=True)
    adapter.load()
    print(f"Model loaded on {adapter.device}. Vocab={adapter.vocab_size}, Codebook={adapter.codebook_size}", flush=True)

    km = DualLayerKeyManager(master_key=b"cm-ltw-phase1-secret-key")
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=2.0)
    vis_inj = VisualARInjector(km, gamma=0.25, delta=2.0, coupling_ratio=0.0)
    max_stouffer = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")

    prompts = build_phase1_prompts(num_general=args.num_general, num_scientific=args.num_scientific)
    modes = ["no_wm", "static", "ltw_entropy"]

    t0 = time.time()

    # Stage 1: Generate text for all (sample, mode) pairs
    jobs = []
    for idx, item in enumerate(prompts):
        for mode in modes:
            txt, txt_ids, _ = adapter.generate_text(
                item.text_prompt,
                max_new_tokens=args.max_text_tokens,
                mode=mode,
                text_injector=text_inj if mode != "no_wm" else None,
            )
            jobs.append(
                {
                    "idx": idx,
                    "item": item,
                    "mode": mode,
                    "txt": txt,
                    "txt_ids": txt_ids,
                }
            )
        if (idx + 1) % 10 == 0:
            print(f"[Text] {idx + 1}/{len(prompts)} elapsed={time.time() - t0:.1f}s", flush=True)

    # Stage 2: Batched visual generation to maximize GPU VRAM & throughput
    bs = max(1, args.image_batch_size)
    print(f"[Image] Starting batched generation: total_jobs={len(jobs)}, batch_size={bs} (CFG batch={2*bs})", flush=True)
    for start in range(0, len(jobs), bs):
        chunk = jobs[start : start + bs]
        img_results = adapter.generate_image_batch(
            image_prompts=[j["item"].image_prompt for j in chunk],
            preceding_texts=[j["txt"] for j in chunk],
            modes=[j["mode"] for j in chunk],
            vis_injector=vis_inj,
            key_manager=km,
        )
        for j, (img, vis_ids) in zip(chunk, img_results):
            j["img"] = img
            j["vis_ids"] = vis_ids
            if j["idx"] < 6:
                img.save(img_dir / f"{j['item'].sample_id}_{j['mode']}.png")

        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            torch.cuda.empty_cache()
            print(
                f"[Image] {min(start + bs, len(jobs))}/{len(jobs)} "
                f"elapsed={time.time() - t0:.1f}s peak_vram={peak_gb:.2f}GB",
                flush=True,
            )

    # Stage 3: Detection & asymmetric attack evaluation
    records = []
    for j in jobs:
        idx = j["idx"]
        item = j["item"]
        mode = j["mode"]
        txt = j["txt"]
        txt_ids = j["txt_ids"]
        img = j["img"]
        vis_ids = j["vis_ids"]

        z_t_clean = compute_text_z_score(txt_ids, km, adapter.vocab_size, gamma=0.25)
        z_v_clean, _ = compute_visual_ar_z_scores(vis_ids, txt, km, adapter.codebook_size, gamma=0.25)

        txt_para = heuristic_paraphrase(txt, ratio=0.65, seed=args.seed + idx)
        para_ids = adapter.tokenizer.encode(txt_para, add_special_tokens=False)
        z_t_rewritten = compute_text_z_score(para_ids, km, adapter.vocab_size, gamma=0.25)

        img_jpeg50 = apply_image_attack(img, "jpeg_50", seed=args.seed + idx)
        vis_ids_jpeg50 = adapter.encode_image_tokens(img_jpeg50)
        z_v_jpeg50, _ = compute_visual_ar_z_scores(
            vis_ids_jpeg50, txt, km, adapter.codebook_size, gamma=0.25
        )

        img_crop50 = apply_image_attack(img, "crop_50", seed=args.seed + idx)
        vis_ids_crop50 = adapter.encode_image_tokens(img_crop50)
        z_v_crop50, _ = compute_visual_ar_z_scores(
            vis_ids_crop50, txt, km, adapter.codebook_size, gamma=0.25
        )
        z_v_compressed = z_v_jpeg50

        num_acc = (
            numerical_factual_accuracy(txt, item.ref_numbers)
            if item.category == "scientific"
            else None
        )

        records.append(
            {
                "sample_id": item.sample_id,
                "category": item.category,
                "mode": mode,
                "text_len": len(txt_ids),
                "num_acc": num_acc,
                "z_text_clean": z_t_clean,
                "z_vis_clean": z_v_clean,
                "z_text_rewritten": z_t_rewritten,
                "z_vis_jpeg50": z_v_jpeg50,
                "z_vis_crop50": z_v_crop50,
                "z_vis_compressed": z_v_compressed,
                "linear_clean": _naive_linear_stouffer(z_t_clean, z_v_clean),
                "linear_keep_img_rewrite_txt": _naive_linear_stouffer(z_t_rewritten, z_v_clean),
                "linear_keep_txt_compress_img": _naive_linear_stouffer(z_t_clean, z_v_compressed),
                "linear_keep_txt_crop_img": _naive_linear_stouffer(z_t_clean, z_v_crop50),
                "maxstouffer_clean": max_stouffer.score(z_t_clean, z_v_clean, 0.0).s_final,
                "maxstouffer_keep_img_rewrite_txt": max_stouffer.score(z_t_rewritten, z_v_clean, 0.0).s_final,
                "maxstouffer_keep_txt_compress_img": max_stouffer.score(z_t_clean, z_v_compressed, 0.0).s_final,
                "maxstouffer_keep_txt_crop_img": max_stouffer.score(z_t_clean, z_v_crop50, 0.0).s_final,
                "text_preview": txt[:200],
            }
        )

    with open(out_dir / "phase1_records.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    neg_records = [r for r in records if r["mode"] == "no_wm"]
    summary = {}
    for mode in ["static", "ltw_entropy"]:
        pos_records = [r for r in records if r["mode"] == mode]
        sci_pos = [r["num_acc"] for r in pos_records if r["num_acc"] is not None]
        sci_neg = [r["num_acc"] for r in neg_records if r["num_acc"] is not None]

        mode_summary = {
            "num_samples": len(pos_records),
            "scientific_num_acc_no_wm": float(np.mean(sci_neg)) if sci_neg else 0.0,
            "scientific_num_acc_wm": float(np.mean(sci_pos)) if sci_pos else 0.0,
        }
        for key in [
            "z_text_clean",
            "z_text_rewritten",
            "z_vis_clean",
            "z_vis_jpeg50",
            "z_vis_crop50",
            "linear_clean",
            "linear_keep_img_rewrite_txt",
            "linear_keep_txt_compress_img",
            "linear_keep_txt_crop_img",
            "maxstouffer_clean",
            "maxstouffer_keep_img_rewrite_txt",
            "maxstouffer_keep_txt_compress_img",
            "maxstouffer_keep_txt_crop_img",
        ]:
            auroc, tpr, _ = compute_auroc_and_tpr_at_fpr(
                [r[key] for r in pos_records],
                [r[key] for r in neg_records],
                target_fpr=0.01,
            )
            mode_summary[key] = {"auroc": round(auroc, 4), "tpr_at_1pct_fpr": round(tpr, 4)}
        summary[mode] = mode_summary

    with open(out_dir / "phase1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== Phase 1 Summary ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
