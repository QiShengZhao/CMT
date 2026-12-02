import argparse
import gc
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from scipy.stats import norm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from cmltw.attacks import apply_image_attack
from cmltw.backbones.janus_adapter import JanusProAdapter
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.caching.schema import CachedFeatureDataset
from cmltw.data import build_phase1_prompts
from cmltw.detection import compute_visual_fm_z_scores, compute_visual_fm_z_scores_sync
from cmltw.eval import CLIPScoreEvaluator, compute_auroc_and_tpr_at_fpr
from cmltw.selector.network import CrossModalSelector
from cmltw.training.trainer import SelectorTrainer
from cmltw.watermark import DualLayerKeyManager, VisualFMInjector
from diagnose_showo2_fm import DIAG_PROMPTS, compute_spatial_fidelity


SCI_VQA_PROBES = {
    "sci_01": ("What type of chart is shown in this image? Reply in a few words.", ["bar", "chart"]),
    "sci_02": ("Read the exact word written on the street sign in the image. Reply with the word only.", ["stop"]),
    "sci_03": ("What machine or object is drawn on the dark blue blueprint?", ["turbine", "engine", "jet"]),
    "sci_04": ("Read the exact word written on the chalkboard sign. Reply with the word only.", ["coffee"]),
    "sci_05": ("What type of graph is shown in this image? Reply in a few words.", ["line", "graph", "chart"]),
    "sci_06": ("What object is depicted in this image?", ["book", "cover"]),
    "sci_07": ("What object is glowing blue and what number is shown on the digital meter?", ["flask", "7.4", "meter"]),
    "sci_08": ("What kind of information display board is shown in the image?", ["departure", "airport", "flight", "board"]),
    "sci_09": ("What type of drawing and subject is shown?", ["building", "museum", "architectural", "drawing", "glass"]),
    "sci_10": ("What medical scan is shown on the monitor?", ["brain", "mri", "scan"]),
    "sci_11": ("What type of chart is shown in this infographic?", ["pie", "chart"]),
    "sci_12": ("Read the exact word glowing on the neon sign. Reply with the word only.", ["open"]),
}


def _build_b1_cache_prompts() -> list[tuple[str, str, int]]:
    """
    48 diverse training pairs (disjoint from DIAG_PROMPTS):
      - 24 short high-density factual prompts (max_text_tokens=36) + structured image prompts
      - 24 long descriptive prompts (max_text_tokens=96) + natural scene prompts
    """
    items = build_phase1_prompts(num_general=24, num_scientific=24)
    pairs = []
    # First 24 scientific/factual -> short high-density (36 tokens) + structured images
    for it in [x for x in items if x.category == "scientific"]:
        short_p = it.text_prompt.replace("write a 90-word technical summary", "state the core finding in 25 words")
        pairs.append((short_p.replace("variant #", "train #"), it.image_prompt, 36))
    # Next 24 general -> long open-ended (96 tokens) + natural images
    for it in [x for x in items if x.category == "general"]:
        pairs.append((it.text_prompt.replace("variant #", "train #"), it.image_prompt, 96))
    return pairs


@torch.inference_mode()
def janus_vqa_greedy_batch(
    adapter: JanusProAdapter,
    images: list[Image.Image],
    questions: list[str],
    max_new_tokens: int = 24,
) -> list[str]:
    """Batched greedy VQA evaluation using Janus-Pro-7B (4-bit) as an independent judge."""
    b = len(images)
    embed_list, mask_list = [], []
    for img, q in zip(images, questions):
        conv = [
            {"role": "User", "content": f"<image_placeholder>\n{q}", "images": [img]},
            {"role": "Assistant", "content": ""},
        ]
        prep = adapter.processor(conversations=conv, images=[img], force_batchify=True).to(adapter.device)
        emb = adapter.model.prepare_inputs_embeds(**prep).to(adapter.dtype)[0]
        embed_list.append(emb)
        mask_list.append(torch.ones(emb.shape[0], dtype=torch.long, device=adapter.device))

    max_len = max(e.shape[0] for e in embed_list)
    dim = embed_list[0].shape[1]
    inputs_embeds = torch.zeros((b, max_len, dim), dtype=adapter.dtype, device=adapter.device)
    attn_mask = torch.zeros((b, max_len), dtype=torch.long, device=adapter.device)
    for i in range(b):
        L = embed_list[i].shape[0]
        inputs_embeds[i, max_len - L :] = embed_list[i]
        attn_mask[i, max_len - L :] = 1

    eos_id = adapter.tokenizer.eos_token_id
    generated = [[] for _ in range(b)]
    finished = [False] * b
    past_kv = None

    for _ in range(max_new_tokens):
        out = adapter.model.language_model.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            use_cache=True,
            past_key_values=past_kv,
            output_attentions=False,
        )
        past_kv = out.past_key_values
        logits = adapter.model.language_model.lm_head(out.last_hidden_state[:, -1, :]).float()
        next_toks = torch.argmax(logits, dim=-1).tolist()

        next_embs = []
        for i, nt in enumerate(next_toks):
            if not finished[i]:
                if nt == eos_id:
                    finished[i] = True
                else:
                    generated[i].append(int(nt))
            tok_t = torch.tensor([[eos_id if finished[i] else nt]], dtype=torch.long, device=adapter.device)
            next_embs.append(adapter.model.language_model.get_input_embeddings()(tok_t)[0])
        if all(finished):
            break
        inputs_embeds = torch.stack(next_embs, dim=0)
        attn_mask = torch.cat([attn_mask, torch.ones((b, 1), dtype=torch.long, device=adapter.device)], dim=1)

    return [adapter.tokenizer.decode(g, skip_special_tokens=True).strip() for g in generated]


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage B1: Show-o2 Mid-Step MGDA Training + VLM Readability")
    parser.add_argument("--config", type=str, default="configs/selector_mgda.yaml")
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--gamma-vis", type=float, default=0.25)
    parser.add_argument("--invert-steps", type=int, default=15)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--out-dir", type=str, default="outputs/stage_b1_showo2_readability")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    out_dir = Path(args.out_dir)
    img_dir = out_dir / "sci_images"
    cache_dir = Path("outputs/cache/show_o2_b1")
    ckpt_path = Path("outputs/checkpoints/show_o2_b1/selector.pt")
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    # Stage B1 MGDA training parameters (zero budget locking)
    cfg["training"]["beta_text_attn"] = 3.0
    cfg["training"]["beta_vis_mask"] = 7.0
    cfg["training"]["delta_text"] = 3.5
    cfg["training"]["delta_vis"] = 2.0
    cfg["training"]["sharp_protect_weight"] = 1.5
    cfg["training"]["vis_target"] = 13.0
    cfg["training"]["joint_target"] = 5.5

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    shard_file = cache_dir / "shard_000.pt"
    adapter = None
    if not (args.train_only and shard_file.exists() and not args.rebuild_cache):
        adapter = ShowO2Adapter(num_inference_steps=20)
        print("[Stage B1] Loading Show-o2-1.5B...", flush=True)
        adapter.load(eager_attention=False)

    # 2. Extract 48-sample real mid-step cache if needed
    km_cache = DualLayerKeyManager(master_key=b"cm-ltw-b1-cache-key")
    if args.rebuild_cache or not shard_file.exists():
        t_c = time.time()
        cache_pairs = _build_b1_cache_prompts()
        samples = []
        for idx, (t_prompt, i_prompt, max_t) in enumerate(cache_pairs):
            s = adapter.extract_cache_sample(
                text_prompt=t_prompt,
                image_prompt=i_prompt,
                key_manager=km_cache,
                max_text_tokens=max_t,
                pad_to_len=96,
                skip_visual=True,
            )
            samples.append(s)
        # Batched real mid-step visual prior extraction (step=4 CFG + x1_hat)
        img_prompts = [p[1] for p in cache_pairs]
        for start in range(0, len(img_prompts), args.batch_size):
            end = min(len(img_prompts), start + args.batch_size)
            tols, cfgs = adapter.extract_visual_midstep_priors_batch(img_prompts[start:end], mid_step=4)
            for j in range(end - start):
                idx = start + j
                tol = tols[j]  # [1, H, W]
                cfg_s = cfgs[j]
                samples[idx]["tolerance_prior"] = tol
                samples[idx]["prompt2grid_attn"] = cfg_s
                samples[idx]["surrogate_snr"] = (0.35 + 0.55 * tol).clamp(0.1, 1.0)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        torch.save(samples, shard_file)
        print(f"[Stage B1 Cache] Built 48 mid-step samples in {time.time() - t_c:.1f}s", flush=True)

    # 3. Build balanced 96-sample cross-paired dataset in memory (orthogonal text length vs image type)
    ds = CachedFeatureDataset(cache_dir)
    base_samples = list(ds.samples)
    if len(base_samples) >= 48:
        extra_samples = []
        n_base = len(base_samples)
        half = n_base // 2
        for i in range(n_base):
            j = (i + half) % n_base
            paired = {
                "entropy": base_samples[i]["entropy"],
                "v2t_attn": base_samples[i]["v2t_attn"],
                "topk_probs": base_samples[i]["topk_probs"],
                "topk_is_green": base_samples[i]["topk_is_green"],
                "text_valid_mask": base_samples[i]["text_valid_mask"],
                "text_len_ratio": base_samples[i]["text_len_ratio"],
                "tolerance_prior": base_samples[j]["tolerance_prior"],
                "prompt2grid_attn": base_samples[j]["prompt2grid_attn"],
                "surrogate_snr": base_samples[j]["surrogate_snr"],
            }
            extra_samples.append(paired)
        ds.samples = base_samples + extra_samples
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
    history = trainer.fit(loader, epochs=args.epochs, save_path=ckpt_path)
    selector.eval()
    print(f"[Stage B1 Train] Balanced n={len(ds)} | Epoch {args.epochs}: {history[-1]}", flush=True)

    # 4. Gate Sanity Probe
    sci_prompts = [p for p in DIAG_PROMPTS if p[0].startswith("sci_")]
    n = len(sci_prompts)
    if adapter is not None:
        held_tols, held_cfgs = [], []
        for start in range(0, n, args.batch_size):
            chunk = [p[1] for p in sci_prompts[start : start + args.batch_size]]
            tols, cfgs = adapter.extract_visual_midstep_priors_batch(chunk, mid_step=4)
            held_tols.append(tols)
            held_cfgs.append(cfgs)
        held_tol = torch.cat(held_tols, dim=0).to(device)
        held_cfg = torch.cat(held_cfgs, dim=0).to(device)
    else:
        held_tol = torch.stack([base_samples[i]["tolerance_prior"] for i in range(n)], dim=0).to(device)
        held_cfg = torch.stack([base_samples[i]["prompt2grid_attn"] for i in range(n)], dim=0).to(device)

    with torch.inference_mode():
        r_v_mid = torch.full((n, 1), 0.5, device=device)
        pv_low_rt, _ = selector.forward_visual(held_tol, held_cfg, torch.full((n, 1), 0.15, device=device), r_v_mid)
        pv_mid_rt, _ = selector.forward_visual(held_tol, held_cfg, torch.full((n, 1), 0.50, device=device), r_v_mid)
        pv_high_rt, _ = selector.forward_visual(held_tol, held_cfg, torch.full((n, 1), 0.75, device=device), r_v_mid)

    fg_vals, bg_vals = [], []
    for i in range(n):
        cs = held_cfg[i, 0].cpu().numpy()
        pv = pv_mid_rt[i, 0].cpu().numpy()
        fg_vals.append(float(pv[cs >= np.quantile(cs, 0.70)].mean()))
        bg_vals.append(float(pv[cs <= np.quantile(cs, 0.30)].mean()))

    gate_probe = {
        "p_v_fg_at_rt050": round(float(np.mean(fg_vals)), 4),
        "p_v_bg_at_rt050": round(float(np.mean(bg_vals)), 4),
        "p_v_mean_rt015": round(float(pv_low_rt.mean().item()), 4),
        "p_v_mean_rt050": round(float(pv_mid_rt.mean().item()), 4),
        "p_v_mean_rt075": round(float(pv_high_rt.mean().item()), 4),
    }
    print(f"[Stage B1 Gate Probe] {gate_probe}", flush=True)
    if args.train_only:
        (out_dir / "gate_probe.json").write_text(json.dumps({"train_final": history[-1], "gate_probe": gate_probe}, indent=2), encoding="utf-8")
        return

    # 5. Generate & Evaluate all 6 modes on 12 sci_* prompts (same seed)
    clip_eval = CLIPScoreEvaluator()
    clip_eval.load()

    km = DualLayerKeyManager(master_key=b"cm-ltw-b1-eval-key")
    vis_inj = VisualFMInjector(km, gamma_vis=args.gamma_vis, orthogonal_channels=True, bind_channel_frac=0.375)

    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    g_noise = torch.Generator(device="cpu").manual_seed(2026)
    fixed_z0 = torch.randn((n, adapter.image_latent_dim, h_lat, w_lat), generator=g_noise, dtype=torch.float32)

    modes = [
        ("no_wm", "no_wm", None, False),
        ("static_z0", "static_z0", None, False),
        ("static_mid_velocity", "static_mid_velocity", None, False),
        ("analytic_mid_eq", "mid_velocity", None, True),
        ("learned_cm_ltw", "mid_velocity", selector, False),
        ("learned_cm_ltw_eq", "mid_velocity", selector, True),
    ]

    ref_images = []
    ref_cfg_maps = []
    images_by_mode: dict[str, list[Image.Image]] = {}
    summary = {
        "config": vars(args),
        "train_final": history[-1],
        "gate_probe": gate_probe,
        "modes": {},
    }

    for label, wm_mode, sel_obj, preserve_energy in modes:
        t0 = time.time()
        gen_items = []
        for start in range(0, n, args.batch_size):
            end = min(n, start + args.batch_size)
            chunk = sci_prompts[start:end]
            res = adapter.generate_image_batch_selective(
                image_prompts=[c[1] for c in chunk],
                preceding_texts=[c[2] for c in chunk],
                wm_mode=wm_mode,
                vis_injector=vis_inj if wm_mode != "no_wm" else None,
                key_manager=km,
                selector=sel_obj,
                init_noise=fixed_z0[start:end],
                mid_start_step=4,
                mid_end_step=14,
                preserve_energy=preserve_energy,
                r_text_values=[0.5] * len(chunk),
            )
            gen_items.extend(res)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        imgs = [g["image"] for g in gen_items]
        images_by_mode[label] = imgs
        for i in range(min(4, n)):
            imgs[i].save(img_dir / f"{sci_prompts[i][0]}_{label}.png")
        if label == "no_wm":
            ref_images = imgs
            ref_cfg_maps = [g["cfg_sens_map"] for g in gen_items]

        img_prompts = [p[1] for p in sci_prompts]
        prec_texts = [p[2] for p in sci_prompts]
        attack_imgs = {
            "clean": imgs,
            "jpg50": [apply_image_attack(im, "jpeg_50", seed=200 + i) for i, im in enumerate(imgs)],
            "noise": [apply_image_attack(im, "noise_03", seed=300 + i) for i, im in enumerate(imgs)],
            "crop75": [apply_image_attack(im, "crop_75", seed=400 + i) for i, im in enumerate(imgs)],
        }
        z_raw = {k: {"vis": [], "bind": []} for k in attack_imgs}
        z_sync_crop = []
        z_bind_spliced = []
        total_m = 1

        for atk_name, atk_list in attack_imgs.items():
            for start in range(0, n, args.batch_size):
                end = min(n, start + args.batch_size)
                z0_hat_b = adapter.invert_image_batch(atk_list[start:end], img_prompts[start:end], steps=args.invert_steps)
                for j in range(end - start):
                    idx = start + j
                    lat = z0_hat_b[j : j + 1]
                    zv, zb = compute_visual_fm_z_scores(
                        lat, prec_texts[idx], km, orthogonal_channels=True, bind_channel_frac=0.375
                    )
                    z_raw[atk_name]["vis"].append(zv)
                    z_raw[atk_name]["bind"].append(zb)
                    if atk_name == "crop75":
                        zv_s, _, total_m = compute_visual_fm_z_scores_sync(
                            lat.to(adapter.device), prec_texts[idx], km, orthogonal_channels=True, bind_channel_frac=0.375
                        )
                        z_sync_crop.append(zv_s)
                    if atk_name == "clean":
                        _, zb_sp = compute_visual_fm_z_scores(
                            lat, prec_texts[(idx + 5) % n], km, orthogonal_channels=True, bind_channel_frac=0.375
                        )
                        z_bind_spliced.append(zb_sp)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        tau_sync = float(norm.isf(1.0 - (1.0 - 0.01) ** (1.0 / max(1, total_m))))
        clip_scores = clip_eval.score_batch(imgs, img_prompts)
        fid_list = [compute_spatial_fidelity(ref_images[i], imgs[i], ref_cfg_maps[i]) for i in range(n)]
        sp_auroc, _, _ = compute_auroc_and_tpr_at_fpr(z_raw["clean"]["bind"], z_bind_spliced, target_fpr=0.05)

        pv_fg_m, pv_bg_m = [], []
        for i in range(n):
            pv = gen_items[i]["p_v_map"][0, 0].numpy()
            cs = ref_cfg_maps[i][0, 0].numpy()
            pv_fg_m.append(float(pv[cs >= np.quantile(cs, 0.70)].mean()))
            pv_bg_m.append(float(pv[cs <= np.quantile(cs, 0.30)].mean()))

        summary["modes"][label] = {
            "clip_score": round(float(np.mean(clip_scores)), 3),
            "psnr_db": round(float(np.mean([f["psnr"] for f in fid_list])), 2),
            "ssim": round(float(np.mean([f["ssim"] for f in fid_list])), 4),
            "fg_ssim": round(float(np.mean([f["fg_ssim"] for f in fid_list])), 4),
            "bg_ssim": round(float(np.mean([f["bg_ssim"] for f in fid_list])), 4),
            "fg_bg_l1_ratio": round(float(np.mean([f["fg_bg_l1_ratio"] for f in fid_list])), 3),
            "p_v_fg": round(float(np.mean(pv_fg_m)), 3),
            "p_v_bg": round(float(np.mean(pv_bg_m)), 3),
            "z_vis_clean": round(float(np.mean(z_raw["clean"]["vis"])), 2),
            "z_vis_jpg50": round(float(np.mean(z_raw["jpg50"]["vis"])), 2),
            "z_vis_noise": round(float(np.mean(z_raw["noise"]["vis"])), 2),
            "z_vis_sync_crop75": round(float(np.mean(z_sync_crop)), 2),
            "tpr_jpg50_2712": round(float(np.mean([z > 2.712 for z in z_raw["jpg50"]["vis"]])), 4),
            "tpr_noise_2712": round(float(np.mean([z > 2.712 for z in z_raw["noise"]["vis"]])), 4),
            "tpr_crop75_sync": round(float(np.mean([z > tau_sync for z in z_sync_crop])), 4),
            "z_bind_clean": round(float(np.mean(z_raw["clean"]["bind"])), 2),
            "splice_auroc_clean": round(float(sp_auroc), 4),
            "elapsed_s": round(time.time() - t0, 1),
        }
        ms = summary["modes"][label]
        print(
            f"[B1 Vis] {label:20s} | FG_SSIM={ms['fg_ssim']:.4f} PSNR={ms['psnr_db']:.2f} "
            f"pv(fg/bg)={ms['p_v_fg']:.2f}/{ms['p_v_bg']:.2f} | Zv={ms['z_vis_clean']:.2f} "
            f"J50={ms['z_vis_jpg50']:.2f} Crop75={ms['z_vis_sync_crop75']:.2f} ({ms['tpr_crop75_sync']:.2f})",
            flush=True,
        )

    showo2_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0

    # 6. Unload Show-o2 & CLIP, load Janus-Pro-7B 4-bit as independent VLM judge
    del adapter, clip_eval
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[Stage B1 VLM Judge] Loading Janus-Pro-7B (4-bit)...", flush=True)
    judge = JanusProAdapter(model_path="deepseek-ai/Janus-Pro-7B")
    judge.load(eager_attention=False, load_in_4bit=True)

    questions = [SCI_VQA_PROBES[p[0]][0] for p in sci_prompts]
    expected_kws = [SCI_VQA_PROBES[p[0]][1] for p in sci_prompts]
    text_bear_idx = [i for i, p in enumerate(sci_prompts) if p[0] in ("sci_02", "sci_04", "sci_07", "sci_12")]

    ref_answers = []
    vlm_details = {}
    for label, _, _, _ in modes:
        imgs = images_by_mode[label]
        answers = []
        for start in range(0, n, 6):
            end = min(n, start + 6)
            answers.extend(janus_vqa_greedy_batch(judge, imgs[start:end], questions[start:end], max_new_tokens=20))
        if label == "no_wm":
            ref_answers = answers

        hits = []
        agrees = []
        for i, ans in enumerate(answers):
            al = ans.lower()
            hit = any(kw in al for kw in expected_kws[i])
            hits.append(1.0 if hit else 0.0)
            agrees.append(1.0 if al == ref_answers[i].lower() else 0.0)

        ocr_hits = [hits[i] for i in text_bear_idx]
        summary["modes"][label]["vlm_keyword_acc"] = round(float(np.mean(hits)), 4)
        summary["modes"][label]["vlm_ocr_4_acc"] = round(float(np.mean(ocr_hits)), 4)
        summary["modes"][label]["vlm_ref_agreement"] = round(float(np.mean(agrees)), 4)
        vlm_details[label] = [
            {"id": sci_prompts[i][0], "ans": answers[i], "hit": bool(hits[i])} for i in range(n)
        ]
        print(
            f"[B1 VLM] {label:20s} | kw_acc={summary['modes'][label]['vlm_keyword_acc']:.3f} "
            f"ocr4_acc={summary['modes'][label]['vlm_ocr_4_acc']:.3f} "
            f"agree_nowm={summary['modes'][label]['vlm_ref_agreement']:.3f}",
            flush=True,
        )

    summary["showo2_peak_vram_gb"] = showo2_vram_gb
    summary["overall_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    summary["vlm_details"] = vlm_details
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage B1] Saved summary to {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
