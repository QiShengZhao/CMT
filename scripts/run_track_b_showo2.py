import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from cmltw.attacks import apply_image_attack, heuristic_paraphrase
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.caching.schema import CachedFeatureDataset
from cmltw.data import build_phase1_prompts
from cmltw.detection import (
    CalibratedMaxStoufferDetector,
    compute_text_z_score,
    compute_visual_fm_z_scores,
)
from cmltw.eval import compute_auroc_and_tpr_at_fpr, numerical_factual_accuracy
from cmltw.selector.network import CrossModalSelector
from cmltw.training.trainer import SelectorTrainer
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector, VisualFMInjector


def main() -> None:
    parser = argparse.ArgumentParser(description="Track B (Show-o2-1.5B) End-to-End Pipeline")
    parser.add_argument("--config", type=str, default="configs/selector_mgda.yaml")
    parser.add_argument("--num-cache", type=int, default=40)
    parser.add_argument("--num-eval-general", type=int, default=15)
    parser.add_argument("--num-eval-scientific", type=int, default=15)
    parser.add_argument("--out-dir", type=str, default="outputs/track_b_showo2")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    out_dir = Path(args.out_dir)
    cache_dir = Path("outputs/cache/show_o2_1_5b")
    img_dir = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    adapter = ShowO2Adapter()
    print("[Track B] Loading Show-o2-1.5B (eager attention)...", flush=True)
    adapter.load(eager_attention=True)

    # Step 1: Extract offline feature cache if not present
    shard_file = cache_dir / "shard_000.pt"
    km_cache = DualLayerKeyManager(master_key=b"cm-ltw-trackb-cache-key")
    if not shard_file.exists():
        t0 = time.time()
        train_prompts = build_phase1_prompts(num_general=args.num_cache // 2, num_scientific=args.num_cache // 2)
        samples = []
        for idx, item in enumerate(train_prompts):
            s = adapter.extract_cache_sample(
                item.text_prompt.replace("variant #", "train #"),
                item.image_prompt,
                km_cache,
                max_text_tokens=64,
            )
            samples.append(s)
        torch.save(samples, shard_file)
        print(f"[Track B Cache] Extracted {len(samples)} samples in {time.time() - t0:.1f}s", flush=True)

    # Step 2: Train CrossModalSelector on Show-o2 cache via GradNorm MGDA
    ds = CachedFeatureDataset(cache_dir)
    loader = DataLoader(ds, batch_size=16, shuffle=True)
    sel_cfg = cfg["selector"]
    selector = CrossModalSelector(
        text_input_dim=int(sel_cfg.get("text_input_dim", 13)),
        text_hidden_dim=int(sel_cfg.get("text_hidden_dim", 128)),
        vis_channels=int(sel_cfg.get("vis_channels", 32)),
        spatial_blur_kernel=int(sel_cfg.get("spatial_blur_kernel", 5)),
        spatial_blur_sigma=float(sel_cfg.get("spatial_blur_sigma", 1.2)),
        inference_temperature=float(sel_cfg.get("inference_temperature", 0.7)),
        use_gumbel_inference=bool(sel_cfg.get("use_gumbel_inference", True)),
    )
    trainer = SelectorTrainer(selector=selector, cfg=cfg, device=device)
    ckpt_path = Path("outputs/checkpoints/show_o2_1_5b/selector.pt")
    history = trainer.fit(loader, epochs=30, save_path=ckpt_path)
    selector.eval()
    print(f"[Track B Train] Final epoch={history[-1]}", flush=True)

    # Step 3: Evaluate no_wm vs static vs cm_ltw
    eval_prompts = build_phase1_prompts(
        num_general=args.num_eval_general,
        num_scientific=args.num_eval_scientific,
    )
    km = DualLayerKeyManager(master_key=b"cm-ltw-trackb-eval-key")
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=2.0)
    vis_inj = VisualFMInjector(km, gamma_vis=0.25, coupling_ratio=0.15)
    detector = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")

    all_records = []
    t_eval = time.time()
    for mode in ["no_wm", "static", "cm_ltw"]:
        jobs = []
        for idx, item in enumerate(eval_prompts):
            txt, txt_ids, _ = adapter.generate_text(
                item.text_prompt,
                max_new_tokens=96,
                mode=mode,
                text_injector=text_inj if mode != "no_wm" else None,
                selector=selector if mode == "cm_ltw" else None,
            )
            jobs.append({"idx": idx, "item": item, "txt": txt, "txt_ids": txt_ids})

        for start in range(0, len(jobs), 4):
            chunk = jobs[start : start + 4]
            img_res = adapter.generate_image_batch(
                image_prompts=[j["item"].image_prompt for j in chunk],
                preceding_texts=[j["txt"] for j in chunk],
                modes=[mode] * len(chunk),
                vis_injector=vis_inj if mode != "no_wm" else None,
                key_manager=km,
                selector=selector if mode == "cm_ltw" else None,
            )
            for j, (img, _) in zip(chunk, img_res):
                j["img"] = img
                if j["idx"] < 4:
                    img.save(img_dir / f"{j['item'].sample_id}_{mode}.png")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for j in jobs:
            idx = j["idx"]
            item = j["item"]
            txt = j["txt"]
            txt_ids = j["txt_ids"]
            img = j["img"]

            z_t_clean = compute_text_z_score(txt_ids, km, adapter.vocab_size, gamma=0.25)
            z0_hat = adapter.invert_image_to_noise(img, item.image_prompt)
            z_v_clean, z_b_intact = compute_visual_fm_z_scores(z0_hat, txt, km)

            unrelated_txt = jobs[(idx + 5) % len(jobs)]["txt"]
            _, z_b_spliced = compute_visual_fm_z_scores(z0_hat, unrelated_txt, km)

            para = heuristic_paraphrase(txt, ratio=0.75, seed=42 + idx)
            z_t_rew = compute_text_z_score(adapter.tokenizer.encode(para, add_special_tokens=False), km, adapter.vocab_size, gamma=0.25)

            img_jpg = apply_image_attack(img, "jpeg_50", seed=42 + idx)
            z0_hat_jpg = adapter.invert_image_to_noise(img_jpg, item.image_prompt)
            z_v_jpg, _ = compute_visual_fm_z_scores(z0_hat_jpg, txt, km)

            num_acc = numerical_factual_accuracy(txt, item.ref_numbers) if item.category == "scientific" else None
            all_records.append({
                "sample_id": item.sample_id,
                "category": item.category,
                "mode": mode,
                "num_acc": num_acc,
                "z_text_clean": z_t_clean,
                "z_text_rewritten": z_t_rew,
                "z_vis_clean": z_v_clean,
                "z_vis_jpeg50": z_v_jpg,
                "z_bind_intact": z_b_intact,
                "z_bind_spliced": z_b_spliced,
                "maxstouffer_clean": detector.score(z_t_clean, z_v_clean, z_b_intact).s_final,
                "maxstouffer_keep_txt_jpeg50": detector.score(z_t_clean, z_v_jpg, 0.0).s_final,
                "maxstouffer_keep_img_rewrite_txt": detector.score(z_t_rew, z_v_clean, 0.0).s_final,
            })
        print(f"[Track B Eval] Finished mode={mode} elapsed={time.time() - t_eval:.1f}s", flush=True)

    with open(out_dir / "track_b_records.jsonl", "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    neg = [r for r in all_records if r["mode"] == "no_wm"]
    summary = {"sidak_empirical_fpr_no_wm": round(float(np.mean([r["maxstouffer_clean"] > detector.threshold for r in neg])), 4)}
    for mode in ["static", "cm_ltw"]:
        pos = [r for r in all_records if r["mode"] == mode]
        sci_pos = [r["num_acc"] for r in pos if r["num_acc"] is not None]
        sci_neg = [r["num_acc"] for r in neg if r["num_acc"] is not None]
        ms = {
            "num_samples": len(pos),
            "scientific_num_acc_no_wm": round(float(np.mean(sci_neg)), 4),
            "scientific_num_acc_wm": round(float(np.mean(sci_pos)), 4),
            "mean_z_text": round(float(np.mean([r["z_text_clean"] for r in pos])), 3),
            "mean_z_vis": round(float(np.mean([r["z_vis_clean"] for r in pos])), 3),
            "mean_z_vis_jpeg50": round(float(np.mean([r["z_vis_jpeg50"] for r in pos])), 3),
            "mean_z_bind_intact": round(float(np.mean([r["z_bind_intact"] for r in pos])), 3),
            "mean_z_bind_spliced": round(float(np.mean([r["z_bind_spliced"] for r in pos])), 3),
            "sidak_tpr_clean": round(float(np.mean([r["maxstouffer_clean"] > detector.threshold for r in pos])), 4),
            "sidak_tpr_keep_txt_jpeg50": round(float(np.mean([r["maxstouffer_keep_txt_jpeg50"] > detector.threshold for r in pos])), 4),
            "sidak_tpr_keep_img_rewrite_txt": round(float(np.mean([r["maxstouffer_keep_img_rewrite_txt"] > detector.threshold for r in pos])), 4),
        }
        sp_auroc, _, _ = compute_auroc_and_tpr_at_fpr([r["z_bind_intact"] for r in pos], [r["z_bind_spliced"] for r in pos], target_fpr=0.05)
        ms["splice_auroc"] = round(sp_auroc, 4)
        summary[mode] = ms

    (out_dir / "track_b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Track B (Show-o2-1.5B) Summary ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
