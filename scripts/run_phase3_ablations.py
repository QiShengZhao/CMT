import argparse
import copy
import gc
import json
from pathlib import Path
import time
from typing import Dict, List
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
import yaml

from cmltw.attacks import apply_image_attack, heuristic_paraphrase
from cmltw.backbones.janus_adapter import JanusProAdapter
from cmltw.caching.schema import CachedFeatureDataset
from cmltw.data import build_phase1_prompts
from cmltw.detection import (
    CalibratedMaxStoufferDetector,
    compute_text_z_score,
    compute_visual_ar_z_scores,
)
from cmltw.eval import compute_auroc_and_tpr_at_fpr, numerical_factual_accuracy
from cmltw.selector.network import CrossModalSelector
from cmltw.training.trainer import SelectorTrainer
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector, VisualARInjector


def train_ablation_variant(
    variant_name: str,
    base_cfg: Dict,
    dataset: CachedFeatureDataset,
    zero_v2t: bool = False,
    zero_spatial: bool = False,
    grad_norm_mode: str = "cosine",
    fixed_weights: bool = False,
    clean_only_mask: bool = False,
    device: torch.device = torch.device("cuda"),
) -> CrossModalSelector:
    cfg = copy.deepcopy(base_cfg)
    cfg["training"]["grad_norm_mode"] = grad_norm_mode
    if clean_only_mask:
        cfg["training"]["asymmetric_mask_probs"] = {"clean": 1.0, "drop_text": 0.0, "degrade_vis": 0.0}

    # Optionally ablate input signals in a cloned sample list
    samples = copy.deepcopy(dataset.samples)
    if zero_v2t or zero_spatial:
        for s in samples:
            if zero_v2t:
                s["v2t_attn"] = torch.zeros_like(s["v2t_attn"])
            if zero_spatial:
                s["prompt2grid_attn"] = torch.zeros_like(s["prompt2grid_attn"])

    class _MemDS(torch.utils.data.Dataset):
        def __len__(self):
            return len(samples)
        def __getitem__(self, idx):
            return samples[idx]

    loader = DataLoader(_MemDS(), batch_size=int(cfg["training"]["batch_size"]), shuffle=True)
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
    if fixed_weights:
        # Override MGDA step with uniform 1/3 weights for ablation
        def _fixed_step(losses, params):
            grads = []
            for idx, l in enumerate(losses):
                g = torch.autograd.grad(l, params, retain_graph=(idx < len(losses) - 1), allow_unused=True)
                flat = torch.cat([x.contiguous().view(-1) if x is not None else torch.zeros_like(p).view(-1) for x, p in zip(g, params)])
                grads.append(flat)
            alpha = torch.full((3,), 1.0 / 3.0, device=device)
            return alpha, (grads[0] + grads[1] + grads[2]) / 3.0
        trainer.mgda.step_weights_and_grads = _fixed_step

    ckpt_path = Path("outputs/phase3_ablations/ckpts") / f"{variant_name}.pt"
    history = trainer.fit(loader, epochs=int(cfg["training"]["epochs"]), save_path=ckpt_path)
    print(f"[Train:{variant_name}] final={history[-1]}", flush=True)
    selector.eval()
    return selector


def evaluate_variant(
    variant_name: str,
    adapter: JanusProAdapter,
    selector: CrossModalSelector | None,
    prompts: List,
    neg_records: List[Dict],
    delta_vis: float = 2.5,
    coupling_ratio: float = 0.15,
    image_batch_size: int = 8,
    max_text_tokens: int = 96,
    seed: int = 42,
) -> Dict:
    km = DualLayerKeyManager(master_key=b"cm-ltw-phase3-ablation-key")
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=2.0)
    vis_inj = VisualARInjector(km, gamma=0.25, delta=delta_vis, coupling_ratio=coupling_ratio)
    detector = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")

    mode = "no_wm" if selector is None else "cm_ltw"
    jobs = []
    t0 = time.time()
    for idx, item in enumerate(prompts):
        txt, txt_ids, _ = adapter.generate_text(
            item.text_prompt,
            max_new_tokens=max_text_tokens,
            mode=mode,
            text_injector=text_inj if selector is not None else None,
            selector=selector,
        )
        jobs.append({"idx": idx, "item": item, "txt": txt, "txt_ids": txt_ids})

    for start in range(0, len(jobs), image_batch_size):
        chunk = jobs[start : start + image_batch_size]
        img_res = adapter.generate_image_batch(
            image_prompts=[j["item"].image_prompt for j in chunk],
            preceding_texts=[j["txt"] for j in chunk],
            modes=[mode] * len(chunk),
            vis_injector=vis_inj if selector is not None else None,
            key_manager=km,
            vis_seed_mode="contextual",
            selector=selector,
        )
        for j, (img, vis_ids) in zip(chunk, img_res):
            j["img"] = img
            j["vis_ids"] = vis_ids
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    records = []
    for j in jobs:
        idx = j["idx"]
        item = j["item"]
        txt = j["txt"]
        txt_ids = j["txt_ids"]
        vis_ids = j["vis_ids"]

        z_t_clean = compute_text_z_score(txt_ids, km, adapter.vocab_size, gamma=0.25)
        z_v_clean, z_bind_intact = compute_visual_ar_z_scores(
            vis_ids, txt, km, adapter.codebook_size, gamma=0.25, seed_mode="contextual"
        )
        unrelated_txt = jobs[(idx + 7) % len(jobs)]["txt"]
        _, z_bind_spliced = compute_visual_ar_z_scores(
            vis_ids, unrelated_txt, km, adapter.codebook_size, gamma=0.25, seed_mode="contextual"
        )

        # Heuristic paraphrase proxy for fast ablation comparison + real JPEG-50 VQ re-encoding
        txt_para = heuristic_paraphrase(txt, ratio=0.75, seed=seed + idx)
        para_ids = adapter.tokenizer.encode(txt_para, add_special_tokens=False)
        z_t_rew = compute_text_z_score(para_ids, km, adapter.vocab_size, gamma=0.25)

        img_jpeg50 = apply_image_attack(j["img"], "jpeg_50", seed=seed + idx)
        vis_ids_jpeg50 = adapter.encode_image_tokens(img_jpeg50)
        z_v_jpeg50, _ = compute_visual_ar_z_scores(
            vis_ids_jpeg50, txt, km, adapter.codebook_size, gamma=0.25, seed_mode="contextual"
        )

        num_acc = (
            numerical_factual_accuracy(txt, item.ref_numbers)
            if item.category == "scientific"
            else None
        )
        lin_jpeg = (z_t_clean + z_v_jpeg50) / (2.0 ** 0.5)
        ms_clean = detector.score(z_t_clean, z_v_clean, z_bind_intact).s_final
        ms_jpeg = detector.score(z_t_clean, z_v_jpeg50, 0.0).s_final
        ms_rew = detector.score(z_t_rew, z_v_clean, 0.0).s_final

        records.append(
            {
                "num_acc": num_acc,
                "z_text_clean": z_t_clean,
                "z_vis_clean": z_v_clean,
                "z_vis_jpeg50": z_v_jpeg50,
                "z_bind_intact": z_bind_intact,
                "z_bind_spliced": z_bind_spliced,
                "linear_keep_txt_jpeg50": lin_jpeg,
                "maxstouffer_clean": ms_clean,
                "maxstouffer_keep_txt_jpeg50": ms_jpeg,
                "maxstouffer_keep_img_rewrite_txt": ms_rew,
            }
        )

    sci_acc = float(np.mean([r["num_acc"] for r in records if r["num_acc"] is not None]))
    res = {
        "variant": variant_name,
        "elapsed_s": round(time.time() - t0, 1),
        "scientific_num_acc": round(sci_acc, 4),
        "mean_z_text": round(float(np.mean([r["z_text_clean"] for r in records])), 3),
        "mean_z_vis": round(float(np.mean([r["z_vis_clean"] for r in records])), 3),
        "mean_z_vis_jpeg50": round(float(np.mean([r["z_vis_jpeg50"] for r in records])), 3),
        "sidak_tpr_clean": round(float(np.mean([r["maxstouffer_clean"] > detector.threshold for r in records])), 4),
        "sidak_tpr_keep_txt_jpeg50": round(float(np.mean([r["maxstouffer_keep_txt_jpeg50"] > detector.threshold for r in records])), 4),
        "sidak_tpr_keep_img_rewrite_txt": round(float(np.mean([r["maxstouffer_keep_img_rewrite_txt"] > detector.threshold for r in records])), 4),
    }
    for key in ["z_text_clean", "z_vis_clean", "z_vis_jpeg50", "linear_keep_txt_jpeg50", "maxstouffer_keep_txt_jpeg50"]:
        auroc, _, _ = compute_auroc_and_tpr_at_fpr([r[key] for r in records], [r[key] for r in neg_records], target_fpr=0.01)
        res[f"{key}_auroc"] = round(auroc, 4)

    sp_auroc, _, _ = compute_auroc_and_tpr_at_fpr(
        [r["z_bind_intact"] for r in records],
        [r["z_bind_spliced"] for r in records],
        target_fpr=0.05,
    )
    res["splice_auroc"] = round(sp_auroc, 4)
    print(f"[Eval:{variant_name}] {json.dumps(res)}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Ablations & Tuned CM-LTW")
    parser.add_argument("--config", type=str, default="configs/selector_mgda.yaml")
    parser.add_argument("--num-general", type=int, default=20)
    parser.add_argument("--num-scientific", type=int, default=20)
    parser.add_argument("--image-batch-size", type=int, default=4)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--out-dir", type=str, default="outputs/phase3_ablations")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = CachedFeatureDataset(cfg["training"]["cache_dir"])

    # Train 5 ablation variants on cached features (takes ~10s each)
    variants_spec = [
        ("full_cm_ltw_tuned", dict(zero_v2t=False, zero_spatial=False, grad_norm_mode="cosine", fixed_weights=False, clean_only_mask=False)),
        ("abl_no_cross_signals", dict(zero_v2t=True, zero_spatial=True, grad_norm_mode="cosine", fixed_weights=False, clean_only_mask=False)),
        ("abl_fixed_weights", dict(zero_v2t=False, zero_spatial=False, grad_norm_mode="none", fixed_weights=True, clean_only_mask=False)),
        ("abl_unnorm_mgda", dict(zero_v2t=False, zero_spatial=False, grad_norm_mode="none", fixed_weights=False, clean_only_mask=False)),
        ("abl_no_asym_mask", dict(zero_v2t=False, zero_spatial=False, grad_norm_mode="cosine", fixed_weights=False, clean_only_mask=True)),
    ]

    trained = {}
    sel_cfg = cfg["selector"]
    for name, kw in variants_spec:
        ckpt_path = out_dir / "ckpts" / f"{name}.pt"
        if args.skip_train and ckpt_path.exists():
            sel = CrossModalSelector(
                text_input_dim=int(sel_cfg.get("text_input_dim", 13)),
                text_hidden_dim=int(sel_cfg.get("text_hidden_dim", 128)),
                vis_channels=int(sel_cfg.get("vis_channels", 32)),
                spatial_blur_kernel=int(sel_cfg.get("spatial_blur_kernel", 5)),
                spatial_blur_sigma=float(sel_cfg.get("spatial_blur_sigma", 1.2)),
                inference_temperature=float(sel_cfg.get("inference_temperature", 0.7)),
                use_gumbel_inference=bool(sel_cfg.get("use_gumbel_inference", True)),
            ).to(device)
            sel.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
            sel.eval()
            trained[name] = sel
        else:
            trained[name] = train_ablation_variant(name, cfg, dataset, device=device, **kw)

    # Load frozen Janus-Pro-1B once and evaluate all variants + negative reference
    adapter = JanusProAdapter(model_path="deepseek-ai/Janus-Pro-1B")
    adapter.load(eager_attention=True)
    prompts = build_phase1_prompts(num_general=args.num_general, num_scientific=args.num_scientific)

    # Generate negative controls on the exact same 40 prompts for clean AUROC
    km_neg = DualLayerKeyManager(master_key=b"cm-ltw-phase3-ablation-key")
    neg_records = []
    for idx, item in enumerate(prompts):
        txt, txt_ids, _ = adapter.generate_text(item.text_prompt, max_new_tokens=96, mode="no_wm")
        neg_records.append((idx, item, txt, txt_ids))
    for start in range(0, len(neg_records), 8):
        chunk = neg_records[start : start + 8]
        img_res = adapter.generate_image_batch(
            [c[1].image_prompt for c in chunk],
            [c[2] for c in chunk],
            ["no_wm"] * len(chunk),
        )
        for k, (img, vis_ids) in enumerate(img_res):
            neg_records[start + k] = (*neg_records[start + k], img, vis_ids)

    neg_scores = []
    for idx, item, txt, txt_ids, img, vis_ids in neg_records:
        zt = compute_text_z_score(txt_ids, km_neg, adapter.vocab_size, gamma=0.25)
        zv, _ = compute_visual_ar_z_scores(vis_ids, txt, km_neg, adapter.codebook_size, gamma=0.25, seed_mode="contextual")
        zv_jpg, _ = compute_visual_ar_z_scores(adapter.encode_image_tokens(apply_image_attack(img, "jpeg_50", seed=42 + idx)), txt, km_neg, adapter.codebook_size, gamma=0.25, seed_mode="contextual")
        neg_scores.append({
            "z_text_clean": zt,
            "z_vis_clean": zv,
            "z_vis_jpeg50": zv_jpg,
            "linear_keep_txt_jpeg50": (zt + zv_jpg) / (2.0 ** 0.5),
            "maxstouffer_keep_txt_jpeg50": max(zt, zv_jpg, (zt + zv_jpg) / (2.0 ** 0.5)),
        })

    all_results = []
    for name, sel in trained.items():
        partial_path = out_dir / f"partial_{name}.json"
        if partial_path.exists():
            res = json.loads(partial_path.read_text(encoding="utf-8"))
            print(f"[Skip:{name}] Loaded cached {partial_path}", flush=True)
        else:
            res = evaluate_variant(
                name, adapter, sel, prompts, neg_scores,
                delta_vis=2.5, coupling_ratio=0.15, image_batch_size=args.image_batch_size,
            )
            partial_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        all_results.append(res)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    with open(out_dir / "ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print("\n=== Phase 3 Ablation Summary Saved ===", flush=True)


if __name__ == "__main__":
    main()
