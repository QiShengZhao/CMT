import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
import yaml

from cmltw.attacks import apply_image_attack, heuristic_paraphrase
from cmltw.backbones.janus_adapter import JanusProAdapter
from cmltw.data import build_phase1_prompts
from cmltw.detection import (
    CalibratedMaxStoufferDetector,
    compute_text_z_score,
    compute_visual_ar_z_scores,
)
from cmltw.eval import numerical_factual_accuracy
from cmltw.selector.network import CrossModalSelector
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector, VisualARInjector


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Zero-Shot 1B -> 7B 4-bit Transfer")
    parser.add_argument("--config", type=str, default="configs/selector_mgda.yaml")
    parser.add_argument("--ckpt", type=str, default="outputs/phase3_ablations/ckpts/full_cm_ltw_tuned.pt")
    parser.add_argument("--num-general", type=int, default=10)
    parser.add_argument("--num-scientific", type=int, default=10)
    parser.add_argument("--out-dir", type=str, default="outputs/phase3_transfer_7b")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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
    print(f"[Transfer 7B] Loaded 1B-trained selector ({selector.count_parameters():,} params) zero-shot.", flush=True)

    adapter = JanusProAdapter(model_path="deepseek-ai/Janus-Pro-7B")
    adapter.load(eager_attention=True, load_in_4bit=True)
    peak_load = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    print(f"[Transfer 7B] Janus-Pro-7B 4-bit loaded. VRAM={peak_load:.2f}GB", flush=True)

    km = DualLayerKeyManager(master_key=b"cm-ltw-phase3-7b-key")
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=2.0)
    vis_inj = VisualARInjector(km, gamma=0.25, delta=2.5, coupling_ratio=0.15)
    detector = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")

    prompts = build_phase1_prompts(num_general=args.num_general, num_scientific=args.num_scientific)
    t0 = time.time()
    records = []

    for mode in ["no_wm", "cm_ltw"]:
        jobs = []
        for idx, item in enumerate(prompts):
            txt, txt_ids, _ = adapter.generate_text(
                item.text_prompt,
                max_new_tokens=96,
                mode=mode,
                text_injector=text_inj if mode == "cm_ltw" else None,
                selector=selector if mode == "cm_ltw" else None,
            )
            jobs.append({"idx": idx, "item": item, "txt": txt, "txt_ids": txt_ids})

        for start in range(0, len(jobs), 4):
            chunk = jobs[start : start + 4]
            img_res = adapter.generate_image_batch(
                image_prompts=[j["item"].image_prompt for j in chunk],
                preceding_texts=[j["txt"] for j in chunk],
                modes=[mode] * len(chunk),
                vis_injector=vis_inj if mode == "cm_ltw" else None,
                key_manager=km,
                vis_seed_mode="contextual",
                selector=selector if mode == "cm_ltw" else None,
            )
            for j, (img, vis_ids) in zip(chunk, img_res):
                j["img"] = img
                j["vis_ids"] = vis_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for j in jobs:
            idx = j["idx"]
            item = j["item"]
            txt = j["txt"]
            txt_ids = j["txt_ids"]
            vis_ids = j["vis_ids"]
            z_t = compute_text_z_score(txt_ids, km, adapter.vocab_size, gamma=0.25)
            z_v, z_b = compute_visual_ar_z_scores(vis_ids, txt, km, adapter.codebook_size, gamma=0.25, seed_mode="contextual")
            unrelated = jobs[(idx + 5) % len(jobs)]["txt"]
            _, z_b_sp = compute_visual_ar_z_scores(vis_ids, unrelated, km, adapter.codebook_size, gamma=0.25, seed_mode="contextual")

            para = heuristic_paraphrase(txt, ratio=0.75, seed=42 + idx)
            z_t_rew = compute_text_z_score(adapter.tokenizer.encode(para, add_special_tokens=False), km, adapter.vocab_size, gamma=0.25)
            img_jpg = apply_image_attack(j["img"], "jpeg_50", seed=42 + idx)
            z_v_jpg, _ = compute_visual_ar_z_scores(adapter.encode_image_tokens(img_jpg), txt, km, adapter.codebook_size, gamma=0.25, seed_mode="contextual")

            num_acc = numerical_factual_accuracy(txt, item.ref_numbers) if item.category == "scientific" else None
            records.append({
                "mode": mode,
                "num_acc": num_acc,
                "z_t": z_t,
                "z_v": z_v,
                "z_b": z_b,
                "z_b_sp": z_b_sp,
                "z_t_rew": z_t_rew,
                "z_v_jpg": z_v_jpg,
                "ms_clean": detector.score(z_t, z_v, z_b).s_final,
                "ms_jpg": detector.score(z_t, z_v_jpg, 0.0).s_final,
                "ms_rew": detector.score(z_t_rew, z_v, 0.0).s_final,
            })

    cm = [r for r in records if r["mode"] == "cm_ltw"]
    no = [r for r in records if r["mode"] == "no_wm"]
    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
        "scientific_num_acc_no_wm": round(float(np.mean([r["num_acc"] for r in no if r["num_acc"] is not None])), 4),
        "scientific_num_acc_cm_ltw": round(float(np.mean([r["num_acc"] for r in cm if r["num_acc"] is not None])), 4),
        "mean_z_text": round(float(np.mean([r["z_t"] for r in cm])), 3),
        "mean_z_vis": round(float(np.mean([r["z_v"] for r in cm])), 3),
        "mean_z_vis_jpeg50": round(float(np.mean([r["z_v_jpg"] for r in cm])), 3),
        "mean_z_bind_intact": round(float(np.mean([r["z_b"] for r in cm])), 3),
        "mean_z_bind_spliced": round(float(np.mean([r["z_b_sp"] for r in cm])), 3),
        "sidak_tpr_clean": round(float(np.mean([r["ms_clean"] > detector.threshold for r in cm])), 4),
        "sidak_tpr_keep_txt_jpeg50": round(float(np.mean([r["ms_jpg"] > detector.threshold for r in cm])), 4),
        "sidak_tpr_keep_img_rewrite_txt": round(float(np.mean([r["ms_rew"] > detector.threshold for r in cm])), 4),
        "sidak_empirical_fpr_clean": round(float(np.mean([r["ms_clean"] > detector.threshold for r in no])), 4),
    }
    (out_dir / "transfer_7b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Phase 3 Zero-Shot 1B->7B Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
