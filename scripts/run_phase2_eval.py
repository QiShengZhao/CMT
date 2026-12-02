import argparse
import gc
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
import yaml

from cmltw.attacks import QwenParaphraser, apply_image_attack
from cmltw.backbones.janus_adapter import JanusProAdapter
from cmltw.data import build_phase1_prompts
from cmltw.detection import (
    CalibratedMaxStoufferDetector,
    compute_text_z_score,
    compute_visual_ar_z_scores,
)
from cmltw.eval import compute_auroc_and_tpr_at_fpr, numerical_factual_accuracy
from cmltw.selector.network import CrossModalSelector
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector, VisualARInjector


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CM-LTW vs Phase 1 Baselines (100 samples)")
    parser.add_argument("--config", type=str, default="configs/selector_mgda.yaml")
    parser.add_argument("--ckpt", type=str, default="outputs/checkpoints/janus_pro_1b/selector.pt")
    parser.add_argument("--baseline-records", type=str, default="outputs/phase1_full/phase1_full_records.jsonl")
    parser.add_argument("--num-general", type=int, default=50)
    parser.add_argument("--num-scientific", type=int, default=50)
    parser.add_argument("--max-text-tokens", type=int, default=96)
    parser.add_argument("--image-batch-size", type=int, default=8)
    parser.add_argument("--qwen-batch-size", type=int, default=16)
    parser.add_argument("--vis-seed-mode", choices=["positional", "contextual"], default="contextual")
    parser.add_argument("--out-dir", type=str, default="outputs/phase2")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sel_cfg = cfg["selector"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selector = CrossModalSelector(
        text_input_dim=int(sel_cfg.get("text_input_dim", 13)),
        text_hidden_dim=int(sel_cfg.get("text_hidden_dim", 128)),
        vis_channels=int(sel_cfg.get("vis_channels", 32)),
        spatial_blur_kernel=int(sel_cfg.get("spatial_blur_kernel", 5)),
        spatial_blur_sigma=float(sel_cfg.get("spatial_blur_sigma", 1.2)),
        inference_temperature=float(sel_cfg.get("inference_temperature", 0.7)),
        use_gumbel_inference=bool(sel_cfg.get("use_gumbel_inference", True)),
    ).to(device)
    selector.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    selector.eval()
    print(f"[Phase 2] Loaded selector from {args.ckpt} ({selector.count_parameters():,} params)", flush=True)

    # Stage 1: Generate CM-LTW outputs
    adapter = JanusProAdapter(model_path="deepseek-ai/Janus-Pro-1B")
    adapter.load(eager_attention=True)

    km = DualLayerKeyManager(master_key=b"cm-ltw-phase2-eval-key")
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=2.0)
    vis_inj = VisualARInjector(km, gamma=0.25, delta=2.0, coupling_ratio=0.25)

    prompts = build_phase1_prompts(num_general=args.num_general, num_scientific=args.num_scientific)
    t0 = time.time()
    jobs = []

    for idx, item in enumerate(prompts):
        txt, txt_ids, _ = adapter.generate_text(
            item.text_prompt,
            max_new_tokens=args.max_text_tokens,
            mode="cm_ltw",
            text_injector=text_inj,
            selector=selector,
        )
        jobs.append(
            {
                "idx": idx,
                "sample_id": item.sample_id,
                "category": item.category,
                "text_prompt": item.text_prompt,
                "image_prompt": item.image_prompt,
                "ref_numbers": item.ref_numbers,
                "text": txt,
                "text_ids": txt_ids,
            }
        )
        if (idx + 1) % 20 == 0:
            print(f"[CM-LTW Text] {idx + 1}/{len(prompts)} elapsed={time.time() - t0:.1f}s", flush=True)

    bs = max(1, args.image_batch_size)
    for start in range(0, len(jobs), bs):
        chunk = jobs[start : start + bs]
        img_results = adapter.generate_image_batch(
            image_prompts=[j["image_prompt"] for j in chunk],
            preceding_texts=[j["text"] for j in chunk],
            modes=["cm_ltw"] * len(chunk),
            vis_injector=vis_inj,
            key_manager=km,
            vis_seed_mode=args.vis_seed_mode,
            selector=selector,
        )
        for j, (img, vis_ids) in zip(chunk, img_results):
            img_file = img_dir / f"{j['sample_id']}_cm_ltw.png"
            img.save(img_file)
            j["image_path"] = str(img_file)
            j["vis_ids"] = vis_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del adapter.model
    del adapter.processor
    del adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 2: Paraphrase via Qwen2.5-3B-Instruct
    print("[CM-LTW] Running Qwen2.5-3B-Instruct paraphrasing...", flush=True)
    paraphraser = QwenParaphraser(model_path="Qwen/Qwen2.5-3B-Instruct")
    paraphraser.load()
    rewritten = paraphraser.paraphrase_batch([j["text"] for j in jobs], batch_size=args.qwen_batch_size)
    paraphraser.unload()
    gc.collect()
    for j, rew in zip(jobs, rewritten):
        j["text_rewritten"] = rew

    # Stage 3: Evaluate detection, splicing, and numerical accuracy
    adapter = JanusProAdapter(model_path="deepseek-ai/Janus-Pro-1B")
    adapter.load(eager_attention=False)
    max_stouffer = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")

    cm_records = []
    for i, j in enumerate(jobs):
        txt = j["text"]
        txt_ids = j["text_ids"]
        vis_ids = j["vis_ids"]
        img = Image.open(j["image_path"]).convert("RGB")

        z_t_clean = compute_text_z_score(txt_ids, km, adapter.vocab_size, gamma=0.25)
        z_v_clean, z_bind_intact = compute_visual_ar_z_scores(
            vis_ids, txt, km, adapter.codebook_size, gamma=0.25, seed_mode=args.vis_seed_mode
        )
        # Cross-source splicing: pair AI image with an unrelated text from another sample
        unrelated_txt = jobs[(i + 17) % len(jobs)]["text"]
        _, z_bind_spliced = compute_visual_ar_z_scores(
            vis_ids, unrelated_txt, km, adapter.codebook_size, gamma=0.25, seed_mode=args.vis_seed_mode
        )

        rew_ids = adapter.tokenizer.encode(j["text_rewritten"], add_special_tokens=False)
        z_t_rew = compute_text_z_score(rew_ids, km, adapter.vocab_size, gamma=0.25)

        img_jpeg50 = apply_image_attack(img, "jpeg_50", seed=args.seed + j["idx"])
        vis_ids_jpeg50 = adapter.encode_image_tokens(img_jpeg50)
        z_v_jpeg50, _ = compute_visual_ar_z_scores(
            vis_ids_jpeg50, txt, km, adapter.codebook_size, gamma=0.25, seed_mode=args.vis_seed_mode
        )

        num_acc = (
            numerical_factual_accuracy(txt, j["ref_numbers"])
            if j["category"] == "scientific"
            else None
        )

        cm_records.append(
            {
                "sample_id": j["sample_id"],
                "category": j["category"],
                "mode": "cm_ltw",
                "num_acc": num_acc,
                "z_text_clean": z_t_clean,
                "z_text_rewritten": z_t_rew,
                "z_vis_clean": z_v_clean,
                "z_vis_jpeg50": z_v_jpeg50,
                "z_bind_intact": z_bind_intact,
                "z_bind_spliced": z_bind_spliced,
                "maxstouffer_clean": max_stouffer.score(z_t_clean, z_v_clean, z_bind_intact).s_final,
                "maxstouffer_keep_img_rewrite_txt": max_stouffer.score(z_t_rew, z_v_clean, 0.0).s_final,
                "maxstouffer_keep_txt_compress_img": max_stouffer.score(z_t_clean, z_v_jpeg50, 0.0).s_final,
            }
        )

    with open(out_dir / "phase2_cm_ltw_records.jsonl", "w", encoding="utf-8") as f:
        for r in cm_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Compare against Phase 1 negative (no_wm) records
    base_recs = [json.loads(l) for l in open(args.baseline_records, encoding="utf-8")]
    neg_records = [r for r in base_recs if r["mode"] == "no_wm"]

    sci_cm = [r["num_acc"] for r in cm_records if r["num_acc"] is not None]
    sci_neg = [r["num_acc"] for r in neg_records if r["num_acc"] is not None]

    summary = {
        "num_samples": len(cm_records),
        "scientific_num_acc_no_wm": float(np.mean(sci_neg)) if sci_neg else 0.0,
        "scientific_num_acc_cm_ltw": float(np.mean(sci_cm)) if sci_cm else 0.0,
        "mean_z": {
            k: round(float(np.mean([r[k] for r in cm_records])), 3)
            for k in ["z_text_clean", "z_text_rewritten", "z_vis_clean", "z_vis_jpeg50", "z_bind_intact", "z_bind_spliced"]
        },
    }
    for key in [
        "z_text_clean",
        "z_text_rewritten",
        "z_vis_clean",
        "z_vis_jpeg50",
        "maxstouffer_clean",
        "maxstouffer_keep_img_rewrite_txt",
        "maxstouffer_keep_txt_compress_img",
    ]:
        auroc, tpr, _ = compute_auroc_and_tpr_at_fpr(
            [r[key] for r in cm_records],
            [r[key] for r in neg_records],
            target_fpr=0.01,
        )
        summary[key] = {"auroc": round(auroc, 4), "tpr_at_1pct_fpr": round(tpr, 4)}

    splice_auroc, splice_tpr, _ = compute_auroc_and_tpr_at_fpr(
        [r["z_bind_intact"] for r in cm_records],
        [r["z_bind_spliced"] for r in cm_records],
        target_fpr=0.05,
    )
    summary["splice_detection_z_bind"] = {"auroc": round(splice_auroc, 4), "tpr_at_5pct_fpr": round(splice_tpr, 4)}

    with open(out_dir / "phase2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== Phase 2 CM-LTW Summary ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
