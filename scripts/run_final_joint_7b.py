import argparse
import gc
import json
from pathlib import Path
import time
from typing import Dict, List
import numpy as np
from PIL import Image
import torch

from cmltw.attacks import QwenParaphraser, apply_image_attack, truncate_text
from cmltw.backbones.janus_adapter import JanusProAdapter
from cmltw.detection import (
    CalibratedMaxStoufferDetector,
    compute_text_z_score,
    compute_visual_ar_z_scores,
)
from cmltw.eval import CLIPScoreEvaluator, compute_auroc_and_tpr_at_fpr, compute_psnr
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector, VisualARInjector

from run_chartqa_7b_clean import (
    chartqa_relaxed_accuracy,
    generate_chartqa_batch,
    load_chartqa_numeric_subset,
    train_budget_free_mgda,
)


def _linear_stouffer(z_t: float, z_v: float) -> float:
    return (z_t + z_v) / (2.0 ** 0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Final Joint Multimodal Attack Matrix on Fixed Janus-Pro-7B (4-bit)")
    parser.add_argument("--parquet", type=str, default="data/chartqa/test.parquet")
    parser.add_argument("--n-train", type=int, default=60)
    parser.add_argument("--n-test", type=int, default=50)
    parser.add_argument("--text-batch-size", type=int, default=10)
    parser.add_argument("--img-batch-size", type=int, default=6)
    parser.add_argument("--delta-text", type=float, default=4.5)
    parser.add_argument("--delta-vis", type=float, default=3.2)
    parser.add_argument("--out-dir", type=str, default="outputs/final_joint_7b")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    train_items, test_items = load_chartqa_numeric_subset(Path(args.parquet), args.n_train, args.n_test)
    print(f"[Final-7B] ChartQA train={len(train_items)}, test={len(test_items)}", flush=True)

    adapter = JanusProAdapter(model_path="deepseek-ai/Janus-Pro-7B")
    adapter.load(eager_attention=True, load_in_4bit=True)

    km = DualLayerKeyManager(master_key=b"cm-ltw-final-joint-7b-key")
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=args.delta_text)
    vis_inj = VisualARInjector(km, gamma=0.25, delta=args.delta_vis, coupling_ratio=0.15)

    # 1. Extract 60-sample V2T cache & train pure budget-free MGDA selectors
    t0 = time.time()
    cache_runs = []
    for s in range(0, len(train_items), args.text_batch_size):
        cache_runs.extend(
            generate_chartqa_batch(adapter, train_items[s : s + args.text_batch_size], km, max_new_tokens=72, mode="cache")
        )
        torch.cuda.empty_cache()
    sel_ltw, a_min, a_max, diag_ltw = train_budget_free_mgda(cache_runs, adapter.device, use_v2t=False, delta=args.delta_text)
    sel_cm, _, _, diag_cm = train_budget_free_mgda(cache_runs, adapter.device, use_v2t=True, delta=args.delta_text)
    print(f"[Final-7B Cache+Train] {time.time() - t0:.1f}s | LTW={diag_ltw} | CM-LTW={diag_cm}", flush=True)

    # 2. Generate joint (text + accompanying visual illustration) for 4 modes on 50 ChartQA items
    modes_spec = [
        ("no_wm", None, True, "no_wm"),
        ("static", None, True, "static"),
        ("ltw_entropy_only", sel_ltw, True, "static"),  # LTW text + static independent image WM
        ("cm_ltw", sel_cm, False, "cm_ltw"),            # Full CM-LTW text + spatial visual WM
    ]

    jobs: List[Dict] = []
    for mode_name, sel, zero_v2t, vis_mode in modes_spec:
        torch.manual_seed(42)
        np.random.seed(42)
        t_m = time.time()

        # 2a. Batched Image-to-Text report generation
        txt_runs = []
        for s in range(0, len(test_items), args.text_batch_size):
            chunk = test_items[s : s + args.text_batch_size]
            txt_runs.extend(
                generate_chartqa_batch(
                    adapter, chunk, km, max_new_tokens=72,
                    mode=mode_name if mode_name != "no_wm" else "no_wm",
                    text_injector=text_inj if mode_name != "no_wm" else None,
                    selector=sel, a_min=a_min, a_max=a_max, zero_v2t_at_infer=zero_v2t,
                )
            )
            torch.cuda.empty_cache()

        # 2b. Batched accompanying figure generation (conditioned on generated text)
        img_prompts = [f"A clean scientific summary chart illustrating: {it['query']}" for it in test_items]
        gen_texts = [r["text"] for r in txt_runs]
        vis_results = []
        for s in range(0, len(test_items), args.img_batch_size):
            chunk_p = img_prompts[s : s + args.img_batch_size]
            chunk_t = gen_texts[s : s + args.img_batch_size]
            vis_results.extend(
                adapter.generate_image_batch(
                    image_prompts=chunk_p,
                    preceding_texts=chunk_t,
                    modes=[vis_mode] * len(chunk_p),
                    vis_injector=vis_inj if vis_mode != "no_wm" else None,
                    key_manager=km,
                    vis_seed_mode="contextual",
                )
            )
            torch.cuda.empty_cache()

        for i, (it, tr, (img, vis_ids)) in enumerate(zip(test_items, txt_runs, vis_results)):
            img_path = img_dir / f"{it['id']}_{mode_name}.png"
            img.save(img_path)
            jobs.append(
                {
                    "idx": i,
                    "sample_id": it["id"],
                    "mode": mode_name,
                    "query": it["query"],
                    "gt_val": it["gt_val"],
                    "img_prompt": img_prompts[i],
                    "text": tr["text"],
                    "text_ids": tr["token_ids"],
                    "vis_ids": vis_ids,
                    "image_path": str(img_path),
                    "p_t_numeric": [pv for pv, isn in zip(tr["p_t"], tr["is_num"]) if isn],
                    "p_t_non_numeric": [pv for pv, isn in zip(tr["p_t"], tr["is_num"]) if not isn],
                }
            )
        print(f"[Final-7B Gen:{mode_name}] 50 joint samples done in {time.time() - t_m:.1f}s", flush=True)

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    del adapter.model
    del adapter.processor
    del adapter
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Stage 2: Local Qwen2.5-3B-Instruct black-box paraphrasing (200 texts in ~40s)
    print(f"[Final-7B Attack] Loading Qwen2.5-3B-Instruct for {len(jobs)} texts...", flush=True)
    paraphraser = QwenParaphraser(model_path="Qwen/Qwen2.5-3B-Instruct")
    paraphraser.load()
    rewritten = paraphraser.paraphrase_batch([j["text"] for j in jobs], batch_size=16)
    paraphraser.unload()
    gc.collect()
    for j, rew in zip(jobs, rewritten):
        j["text_rewritten"] = rew

    # 4. Stage 3: Compute CLIPScore + VQ-VAE re-encoded attacks + calibrated Max-Stouffer
    print("[Final-7B Eval] Computing CLIPScore & PSNR...", flush=True)
    clip_eval = CLIPScoreEvaluator()
    clip_eval.load()
    all_imgs = [Image.open(j["image_path"]).convert("RGB") for j in jobs]
    clip_scores = clip_eval.score_batch(all_imgs, [j["img_prompt"] for j in jobs])
    clip_eval.unload()
    gc.collect()

    ref_img_map = {j["sample_id"]: Image.open(j["image_path"]).convert("RGB") for j in jobs if j["mode"] == "no_wm"}
    for j, cs in zip(jobs, clip_scores):
        j["clip_score"] = cs
        j["psnr"] = 100.0 if j["mode"] == "no_wm" else compute_psnr(Image.open(j["image_path"]).convert("RGB"), ref_img_map[j["sample_id"]])

    print("[Final-7B Eval] Reloading Janus-Pro-7B (4-bit) for VQ-VAE re-encoding attacks...", flush=True)
    adapter = JanusProAdapter(model_path="deepseek-ai/Janus-Pro-7B")
    adapter.load(eager_attention=False, load_in_4bit=True)
    detector = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")

    records = []
    for k, j in enumerate(jobs):
        txt = j["text"]
        img = Image.open(j["image_path"]).convert("RGB")

        z_t_clean = compute_text_z_score(j["text_ids"], km, adapter.vocab_size, gamma=0.25)
        rew_ids = adapter.tokenizer.encode(j["text_rewritten"], add_special_tokens=False)
        z_t_rew = compute_text_z_score(rew_ids, km, adapter.vocab_size, gamma=0.25)
        trunc_ids = adapter.tokenizer.encode(truncate_text(txt, keep_ratio=0.5), add_special_tokens=False)
        z_t_trunc = compute_text_z_score(trunc_ids, km, adapter.vocab_size, gamma=0.25)

        z_v_clean, z_b_intact = compute_visual_ar_z_scores(j["vis_ids"], txt, km, adapter.codebook_size, gamma=0.25, seed_mode="contextual")
        unrelated_txt = jobs[(k + 13) % len(jobs)]["text"]
        _, z_b_spliced = compute_visual_ar_z_scores(j["vis_ids"], unrelated_txt, km, adapter.codebook_size, gamma=0.25, seed_mode="contextual")

        z_v_jpg70, _ = compute_visual_ar_z_scores(
            adapter.encode_image_tokens(apply_image_attack(img, "jpeg_70", seed=42 + k)),
            txt, km, adapter.codebook_size, gamma=0.25, seed_mode="contextual",
        )
        z_v_jpg50, _ = compute_visual_ar_z_scores(
            adapter.encode_image_tokens(apply_image_attack(img, "jpeg_50", seed=42 + k)),
            txt, km, adapter.codebook_size, gamma=0.25, seed_mode="contextual",
        )
        z_v_noise, _ = compute_visual_ar_z_scores(
            adapter.encode_image_tokens(apply_image_attack(img, "noise_03", seed=42 + k)),
            txt, km, adapter.codebook_size, gamma=0.25, seed_mode="contextual",
        )

        records.append(
            {
                "sample_id": j["sample_id"],
                "mode": j["mode"],
                "chartqa_acc": chartqa_relaxed_accuracy(txt, j["gt_val"]),
                "clip_score": j["clip_score"],
                "psnr": j["psnr"],
                "z_t_clean": z_t_clean,
                "z_t_rew": z_t_rew,
                "z_t_trunc": z_t_trunc,
                "z_v_clean": z_v_clean,
                "z_v_jpg70": z_v_jpg70,
                "z_v_jpg50": z_v_jpg50,
                "z_v_noise": z_v_noise,
                "z_b_intact": z_b_intact,
                "z_b_spliced": z_b_spliced,
                "lin_clean": _linear_stouffer(z_t_clean, z_v_clean),
                "lin_keep_img_rew_txt": _linear_stouffer(z_t_rew, z_v_clean),
                "lin_keep_txt_jpg50": _linear_stouffer(z_t_clean, z_v_jpg50),
                "lin_keep_txt_noise": _linear_stouffer(z_t_clean, z_v_noise),
                "ms_clean": detector.score(z_t_clean, z_v_clean, z_b_intact).s_final,
                "ms_keep_img_rew_txt": detector.score(z_t_rew, z_v_clean, 0.0).s_final,
                "ms_keep_img_trunc_txt": detector.score(z_t_trunc, z_v_clean, 0.0).s_final,
                "ms_keep_txt_jpg70": detector.score(z_t_clean, z_v_jpg70, 0.0).s_final,
                "ms_keep_txt_jpg50": detector.score(z_t_clean, z_v_jpg50, 0.0).s_final,
                "ms_keep_txt_noise": detector.score(z_t_clean, z_v_noise, 0.0).s_final,
            }
        )

    with open(out_dir / "final_joint_records.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    summary = {"peak_vram_gb": peak_vram, "sidak_threshold": round(detector.threshold, 3), "modes": {}}
    for mode_name in ["no_wm", "static", "ltw_entropy_only", "cm_ltw"]:
        sub = [r for r in records if r["mode"] == mode_name]
        m_entry = {
            "chartqa_acc": round(float(np.mean([r["chartqa_acc"] for r in sub])), 4),
            "clip_score": round(float(np.mean([r["clip_score"] for r in sub])), 3),
            "psnr_db": round(float(np.mean([r["psnr"] for r in sub])), 2),
            "mean_z_t_clean": round(float(np.mean([r["z_t_clean"] for r in sub])), 2),
            "mean_z_t_rew": round(float(np.mean([r["z_t_rew"] for r in sub])), 2),
            "mean_z_v_clean": round(float(np.mean([r["z_v_clean"] for r in sub])), 2),
            "mean_z_v_jpg50": round(float(np.mean([r["z_v_jpg50"] for r in sub])), 2),
            "mean_z_v_noise": round(float(np.mean([r["z_v_noise"] for r in sub])), 2),
            "sidak_tpr_clean": round(float(np.mean([r["ms_clean"] > detector.threshold for r in sub])), 4),
            "sidak_tpr_keep_img_rew_txt": round(float(np.mean([r["ms_keep_img_rew_txt"] > detector.threshold for r in sub])), 4),
            "sidak_tpr_keep_img_trunc_txt": round(float(np.mean([r["ms_keep_img_trunc_txt"] > detector.threshold for r in sub])), 4),
            "sidak_tpr_keep_txt_jpg70": round(float(np.mean([r["ms_keep_txt_jpg70"] > detector.threshold for r in sub])), 4),
            "sidak_tpr_keep_txt_jpg50": round(float(np.mean([r["ms_keep_txt_jpg50"] > detector.threshold for r in sub])), 4),
            "sidak_tpr_keep_txt_noise": round(float(np.mean([r["ms_keep_txt_noise"] > detector.threshold for r in sub])), 4),
            "linear_tpr_keep_txt_jpg50": round(float(np.mean([r["lin_keep_txt_jpg50"] > detector.threshold for r in sub])), 4),
            "linear_tpr_keep_txt_noise": round(float(np.mean([r["lin_keep_txt_noise"] > detector.threshold for r in sub])), 4),
        }
        if mode_name != "no_wm":
            sp_auroc, _, _ = compute_auroc_and_tpr_at_fpr(
                [r["z_b_intact"] for r in sub], [r["z_b_spliced"] for r in sub], target_fpr=0.05
            )
            m_entry["splice_auroc"] = round(sp_auroc, 4)
        summary["modes"][mode_name] = m_entry

    (out_dir / "final_joint_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Final Joint 7B Multimodal Attack Matrix Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
