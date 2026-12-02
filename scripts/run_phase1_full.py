import argparse
import gc
import json
from pathlib import Path
import time
from typing import Dict, List
import numpy as np
from PIL import Image
import torch

from cmltw.attacks import QwenParaphraser, apply_image_attack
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


def run_generate_stage(args: argparse.Namespace, out_dir: Path) -> None:
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    gen_path = out_dir / "stage1_generations.jsonl"

    adapter = JanusProAdapter(model_path="deepseek-ai/Janus-Pro-1B")
    print("[Stage 1] Loading Janus-Pro-1B...", flush=True)
    adapter.load()

    km = DualLayerKeyManager(master_key=b"cm-ltw-phase1-secret-key")
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=2.0)
    vis_inj = VisualARInjector(km, gamma=0.25, delta=2.0, coupling_ratio=0.0)

    prompts = build_phase1_prompts(num_general=args.num_general, num_scientific=args.num_scientific)
    modes = ["no_wm", "static", "ltw_entropy"]

    t0 = time.time()
    jobs: List[Dict] = []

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
                    "sample_id": item.sample_id,
                    "category": item.category,
                    "mode": mode,
                    "text_prompt": item.text_prompt,
                    "image_prompt": item.image_prompt,
                    "ref_numbers": item.ref_numbers,
                    "text": txt,
                    "text_ids": txt_ids,
                }
            )
        if (idx + 1) % 20 == 0:
            print(f"[Stage 1 Text] {idx + 1}/{len(prompts)} elapsed={time.time() - t0:.1f}s", flush=True)

    bs = max(1, args.image_batch_size)
    print(f"[Stage 1 Image] total={len(jobs)}, batch_size={bs}, vis_seed_mode={args.vis_seed_mode}", flush=True)
    for start in range(0, len(jobs), bs):
        chunk = jobs[start : start + bs]
        img_results = adapter.generate_image_batch(
            image_prompts=[j["image_prompt"] for j in chunk],
            preceding_texts=[j["text"] for j in chunk],
            modes=[j["mode"] for j in chunk],
            vis_injector=vis_inj,
            key_manager=km,
            vis_seed_mode=args.vis_seed_mode,
        )
        for j, (img, vis_ids) in zip(chunk, img_results):
            img_file = img_dir / f"{j['sample_id']}_{j['mode']}.png"
            img.save(img_file)
            j["image_path"] = str(img_file)
            j["vis_ids"] = vis_ids

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if (start // bs + 1) % 5 == 0 or start + bs >= len(jobs):
            print(f"[Stage 1 Image] {min(start + bs, len(jobs))}/{len(jobs)} elapsed={time.time() - t0:.1f}s", flush=True)

    with open(gen_path, "w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")

    # Release Janus-Pro-1B before loading Qwen2.5-3B-Instruct
    del adapter.model
    del adapter.processor
    del adapter
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[Stage 1] Done in {time.time() - t0:.1f}s. Saved to {gen_path}", flush=True)


def run_attack_stage(args: argparse.Namespace, out_dir: Path) -> None:
    gen_path = out_dir / "stage1_generations.jsonl"
    atk_path = out_dir / "stage2_attacked.jsonl"

    jobs = [json.loads(line) for line in open(gen_path, encoding="utf-8")]
    texts = [j["text"] for j in jobs]

    print(f"[Stage 2] Loading Qwen2.5-3B-Instruct for black-box paraphrasing ({len(texts)} texts)...", flush=True)
    t0 = time.time()
    paraphraser = QwenParaphraser(model_path="Qwen/Qwen2.5-3B-Instruct")
    paraphraser.load()
    rewritten_texts = paraphraser.paraphrase_batch(texts, batch_size=args.qwen_batch_size)
    paraphraser.unload()
    gc.collect()

    for j, rew in zip(jobs, rewritten_texts):
        j["text_rewritten"] = rew

    with open(atk_path, "w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    print(f"[Stage 2] Paraphrasing complete in {time.time() - t0:.1f}s. Saved to {atk_path}", flush=True)


def run_eval_stage(args: argparse.Namespace, out_dir: Path) -> None:
    atk_path = out_dir / "stage2_attacked.jsonl"
    jobs = [json.loads(line) for line in open(atk_path, encoding="utf-8")]

    adapter = JanusProAdapter(model_path="deepseek-ai/Janus-Pro-1B")
    print("[Stage 3] Loading Janus-Pro-1B for VQ-VAE re-encoding & detection...", flush=True)
    adapter.load()

    km = DualLayerKeyManager(master_key=b"cm-ltw-phase1-secret-key")
    max_stouffer = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")

    records = []
    t0 = time.time()
    for i, j in enumerate(jobs):
        txt = j["text"]
        txt_ids = j["text_ids"]
        vis_ids = j["vis_ids"]
        img = Image.open(j["image_path"]).convert("RGB")

        z_t_clean = compute_text_z_score(txt_ids, km, adapter.vocab_size, gamma=0.25)
        z_v_clean, _ = compute_visual_ar_z_scores(
            vis_ids, txt, km, adapter.codebook_size, gamma=0.25, seed_mode=args.vis_seed_mode
        )

        rew_ids = adapter.tokenizer.encode(j["text_rewritten"], add_special_tokens=False)
        z_t_rew = compute_text_z_score(rew_ids, km, adapter.vocab_size, gamma=0.25)

        img_jpeg50 = apply_image_attack(img, "jpeg_50", seed=args.seed + j["idx"])
        vis_ids_jpeg50 = adapter.encode_image_tokens(img_jpeg50)
        z_v_jpeg50, _ = compute_visual_ar_z_scores(
            vis_ids_jpeg50, txt, km, adapter.codebook_size, gamma=0.25, seed_mode=args.vis_seed_mode
        )

        img_crop50 = apply_image_attack(img, "crop_50", seed=args.seed + j["idx"])
        vis_ids_crop50 = adapter.encode_image_tokens(img_crop50)
        z_v_crop50, _ = compute_visual_ar_z_scores(
            vis_ids_crop50, txt, km, adapter.codebook_size, gamma=0.25, seed_mode=args.vis_seed_mode
        )

        num_acc = (
            numerical_factual_accuracy(txt, j["ref_numbers"])
            if j["category"] == "scientific"
            else None
        )

        records.append(
            {
                "sample_id": j["sample_id"],
                "category": j["category"],
                "mode": j["mode"],
                "text_len": len(txt_ids),
                "num_acc": num_acc,
                "z_text_clean": z_t_clean,
                "z_text_rewritten": z_t_rew,
                "z_vis_clean": z_v_clean,
                "z_vis_jpeg50": z_v_jpeg50,
                "z_vis_crop50": z_v_crop50,
                "linear_clean": _naive_linear_stouffer(z_t_clean, z_v_clean),
                "linear_keep_img_rewrite_txt": _naive_linear_stouffer(z_t_rew, z_v_clean),
                "linear_keep_txt_compress_img": _naive_linear_stouffer(z_t_clean, z_v_jpeg50),
                "linear_keep_txt_crop_img": _naive_linear_stouffer(z_t_clean, z_v_crop50),
                "maxstouffer_clean": max_stouffer.score(z_t_clean, z_v_clean, 0.0).s_final,
                "maxstouffer_keep_img_rewrite_txt": max_stouffer.score(z_t_rew, z_v_clean, 0.0).s_final,
                "maxstouffer_keep_txt_compress_img": max_stouffer.score(z_t_clean, z_v_jpeg50, 0.0).s_final,
                "maxstouffer_keep_txt_crop_img": max_stouffer.score(z_t_clean, z_v_crop50, 0.0).s_final,
                "text": txt,
                "text_rewritten": j["text_rewritten"],
                "ref_numbers": j["ref_numbers"],
                "image_path": j["image_path"],
            }
        )
        if (i + 1) % 60 == 0:
            print(f"[Stage 3 Eval] {i + 1}/{len(jobs)} elapsed={time.time() - t0:.1f}s", flush=True)

    with open(out_dir / "phase1_full_records.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    neg_records = [r for r in records if r["mode"] == "no_wm"]
    summary = {"vis_seed_mode": args.vis_seed_mode}
    for mode in ["static", "ltw_entropy"]:
        pos_records = [r for r in records if r["mode"] == mode]
        sci_pos = [r["num_acc"] for r in pos_records if r["num_acc"] is not None]
        sci_neg = [r["num_acc"] for r in neg_records if r["num_acc"] is not None]

        mode_summary = {
            "num_samples": len(pos_records),
            "scientific_num_acc_no_wm": float(np.mean(sci_neg)) if sci_neg else 0.0,
            "scientific_num_acc_wm": float(np.mean(sci_pos)) if sci_pos else 0.0,
            "mean_z": {
                k: round(float(np.mean([r[k] for r in pos_records])), 3)
                for k in ["z_text_clean", "z_text_rewritten", "z_vis_clean", "z_vis_jpeg50", "z_vis_crop50"]
            },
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

    with open(out_dir / "phase1_full_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Export qualitative failure cases where static degraded numerical accuracy vs no_wm
    by_id = {}
    for r in records:
        by_id.setdefault(r["sample_id"], {})[r["mode"]] = r

    cases_md = ["# Phase 1 Qualitative Cases (Numerical Degradation & Paraphrase Laundering)\n"]
    count = 0
    for sid, group in sorted(by_id.items()):
        if "no_wm" in group and "static" in group and group["no_wm"]["num_acc"] is not None:
            if group["static"]["num_acc"] < group["no_wm"]["num_acc"] and count < 6:
                count += 1
                cases_md.append(f"## Case {count}: `{sid}` (Ref Numbers: {group['no_wm']['ref_numbers']})")
                cases_md.append(f"- **no_wm** (num_acc={group['no_wm']['num_acc']:.2f}): {group['no_wm']['text']}")
                cases_md.append(f"- **static** (num_acc={group['static']['num_acc']:.2f}, z_text={group['static']['z_text_clean']:.2f}): {group['static']['text']}")
                cases_md.append(f"- **static after Qwen2.5-3B rewrite** (z_text={group['static']['z_text_rewritten']:.2f}): {group['static']['text_rewritten']}\n")
    with open(out_dir / "qualitative_cases.md", "w", encoding="utf-8") as f:
        f.write("\n".join(cases_md))

    print("\n=== Phase 1 Full Summary ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Full 100-Sample Phase 1 Runner with Qwen2.5-3B Attack")
    parser.add_argument("--stage", choices=["all", "generate", "attack", "eval"], default="all")
    parser.add_argument("--num-general", type=int, default=50)
    parser.add_argument("--num-scientific", type=int, default=50)
    parser.add_argument("--max-text-tokens", type=int, default=96)
    parser.add_argument("--image-batch-size", type=int, default=6)
    parser.add_argument("--qwen-batch-size", type=int, default=16)
    parser.add_argument("--vis-seed-mode", choices=["positional", "contextual"], default="contextual")
    parser.add_argument("--out-dir", type=str, default="outputs/phase1_full")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in ("all", "generate"):
        run_generate_stage(args, out_dir)
    if args.stage in ("all", "attack"):
        run_attack_stage(args, out_dir)
    if args.stage in ("all", "eval"):
        run_eval_stage(args, out_dir)


if __name__ == "__main__":
    main()
