import argparse
import gc
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from scipy.stats import norm
import torch
import yaml

from cmltw.attacks import QwenParaphraser, apply_image_attack
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import (
    CalibratedMaxStoufferDetector,
    compute_text_z_score,
    compute_visual_fm_z_scores,
    compute_visual_fm_z_scores_sync,
)
from cmltw.eval import CLIPScoreEvaluator, compute_auroc_and_tpr_at_fpr
from cmltw.selector.network import CrossModalSelector
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector, VisualFMInjector
from diagnose_showo2_fm import compute_spatial_fidelity
from run_stage_b2_joint_eval import _build_b2_asymmetric_suite, _sync_z_to_equiv_z
from run_stage_d1_large200 import build_public_200_suite


def _summarize_c2(recs: list[dict], detector: CalibratedMaxStoufferDetector, tau_sync: float) -> dict:
    if not recs:
        return {}
    th = detector.threshold
    out = {
        "n": len(recs),
        "clip_score": round(float(np.mean([r["clip_score"] for r in recs])), 3),
        "clip_img_sim": round(float(np.mean([r["clip_img_sim"] for r in recs])), 3),
        "psnr_db": round(float(np.mean([r["psnr"] for r in recs])), 2),
        "ssim": round(float(np.mean([r["ssim"] for r in recs])), 4),
        "fg_ssim": round(float(np.mean([r["fg_ssim"] for r in recs])), 4),
        "bg_ssim": round(float(np.mean([r["bg_ssim"] for r in recs])), 4),
        "fg_bg_l1_ratio": round(float(np.mean([r["fg_bg_l1_ratio"] for r in recs])), 3),
        "x1_raw_var": round(float(np.mean([r["x1_raw_var"] for r in recs])), 4),
        "applied_gain": round(float(np.mean([r["applied_gain"] for r in recs])), 3),
        "p_v_rms": round(float(np.mean([r["p_v_rms"] for r in recs])), 3),
        "p_v_fg": round(float(np.mean([r["p_v_fg"] for r in recs])), 3),
        "p_v_bg": round(float(np.mean([r["p_v_bg"] for r in recs])), 3),
        "z_vis_clean": round(float(np.mean([r["z_v_clean"] for r in recs])), 2),
        "z_vis_jpg50": round(float(np.mean([r["z_v_jpg50"] for r in recs])), 2),
        "z_vis_noise": round(float(np.mean([r["z_v_noise"] for r in recs])), 2),
        "z_vis_crop75_sync": round(float(np.mean([r["z_v_crop75_sync"] for r in recs])), 2),
        "z_bind_clean": round(float(np.mean([r["z_b_clean"] for r in recs])), 2),
        "z_bind_jpg50": round(float(np.mean([r["z_b_jpg50"] for r in recs])), 2),
        "vis_only_jpg50_rate": round(float(np.mean([r["z_v_jpg50"] > th for r in recs])), 4),
        "vis_only_noise_rate": round(float(np.mean([r["z_v_noise"] > th for r in recs])), 4),
        "vis_only_crop75_sync_rate": round(float(np.mean([r["z_v_crop75_sync"] > tau_sync for r in recs])), 4),
        "sidak_clean_rate": round(float(np.mean([r["s_clean"] > th for r in recs])), 4),
        "double_rew_jpg50_rate": round(float(np.mean([r["s_double_rew_jpg50"] > th for r in recs])), 4),
        "double_rew_noise_rate": round(float(np.mean([r["s_double_rew_noise"] > th for r in recs])), 4),
        "double_trunc_crop75_sync_rate": round(float(np.mean([r["s_double_trunc_crop75_sync"] > th for r in recs])), 4),
    }
    sp_clean, _, _ = compute_auroc_and_tpr_at_fpr([r["z_b_clean"] for r in recs], [r["z_b_spliced_clean"] for r in recs], target_fpr=0.05)
    sp_jpg50, _, _ = compute_auroc_and_tpr_at_fpr([r["z_b_jpg50"] for r in recs], [r["z_b_spliced_jpg50"] for r in recs], target_fpr=0.05)
    out["splice_auroc_clean"] = round(float(sp_clean), 4)
    out["splice_auroc_jpg50"] = round(float(sp_jpg50), 4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C2: 24-Sample Exact-RMS + Invertibility + Domain-Adaptive Ablation")
    parser.add_argument("--config", type=str, default="configs/selector_mgda.yaml")
    parser.add_argument("--ckpt", type=str, default="outputs/checkpoints/show_o2_b1/selector.pt")
    parser.add_argument("--num-per-regime", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--batch-size-inv", type=int, default=12)
    parser.add_argument("--text-batch-size", type=int, default=16)
    parser.add_argument("--public-suite", action="store_true")
    parser.add_argument("--coco-json", type=str, default="data/coco/captions_500.json")
    parser.add_argument("--delta-text", type=float, default=3.5)
    parser.add_argument("--ltw-thresh", type=float, default=0.139)
    parser.add_argument("--gamma-vis", type=float, default=0.25)
    parser.add_argument("--invert-steps", type=int, default=15)
    parser.add_argument("--contrast-gamma", type=float, default=1.5)
    parser.add_argument("--only-adaptive", action="store_true")
    parser.add_argument("--out-dir", type=str, default="outputs/stage_c2_adaptive_ablation")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sel_cfg = cfg["selector"]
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

    if args.public_suite:
        raw_suite = build_public_200_suite(
            coco_json=Path(args.coco_json),
            n_coco=args.num_per_regime,
            n_chartqa=args.num_per_regime,
        )
        suite = []
        for it in raw_suite:
            suite.append({
                **it,
                "regime": "regime1_short_sci_nat_img" if it["domain"] == "coco_nat" else "regime2_long_gen_sci_img",
            })
    else:
        suite = _build_b2_asymmetric_suite(num_per_regime=args.num_per_regime)
    n = len(suite)
    print(f"[Stage C2] Suite size={n} ({args.num_per_regime} nat + {args.num_per_regime} chart, public={args.public_suite})", flush=True)

    adapter = ShowO2Adapter(num_inference_steps=20)
    print("[Stage C2] Loading Show-o2-1.5B...", flush=True)
    adapter.load(eager_attention=False)
    clip_eval = CLIPScoreEvaluator()
    clip_eval.load()

    km = DualLayerKeyManager(master_key=b"cm-ltw-c2-ablation-key")
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=args.delta_text)
    vis_inj = VisualFMInjector(km, gamma_vis=args.gamma_vis, orthogonal_channels=True, bind_channel_frac=0.375)
    detector = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")

    # 1. Generate shared texts ONCE: no_wm + calibrated ltw_cal (batched)
    t_txt = time.time()
    texts_by_kind: dict[str, list[dict]] = {"no_wm": [], "ltw_cal": []}
    tb = max(1, int(args.text_batch_size))
    for kind in ("no_wm", "ltw_cal"):
        t_mode = "no_wm" if kind == "no_wm" else "ltw_entropy"
        for start in range(0, n, tb):
            end = min(n, start + tb)
            chunk = suite[start:end]
            batch_out = adapter.generate_text_batch_with_stats(
                prompts=[it["text_prompt"] for it in chunk],
                max_new_tokens_list=[it["max_new_tokens"] for it in chunk],
                mode=t_mode,
                text_injector=text_inj if t_mode != "no_wm" else None,
                ltw_entropy_thresh=args.ltw_thresh,
            )
            for txt, txt_ids, _, p_t_list in batch_out:
                p_t_mean = float(np.mean(p_t_list)) if p_t_list else 0.0
                r_text_eff = p_t_mean * min(1.0, float(len(txt_ids)) / 96.0)
                z_t_clean = compute_text_z_score(txt_ids, km, adapter.vocab_size, gamma=0.25)
                trunc_ids = txt_ids[: max(4, len(txt_ids) // 2)]
                z_t_trunc = compute_text_z_score(trunc_ids, km, adapter.vocab_size, gamma=0.25)
                texts_by_kind[kind].append({
                    "txt": txt,
                    "txt_ids": txt_ids,
                    "r_text_eff": r_text_eff,
                    "z_t_clean": z_t_clean,
                    "z_t_trunc": z_t_trunc,
                })
    print(f"[Stage C2] Generated shared no_wm + ltw_cal texts in {time.time() - t_txt:.1f}s", flush=True)

    # 2. Visual generation & inversion across 5 modes
    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    g_noise = torch.Generator(device="cpu").manual_seed(2026)
    fixed_z0 = torch.randn((n, adapter.image_latent_dim, h_lat, w_lat), generator=g_noise, dtype=torch.float32)

    if args.only_adaptive:
        modes = [
            ("no_wm", "no_wm", None, False, 1.0, False, False, False),
            ("sel_domain_adaptive_v2", "mid_velocity", selector, True, args.contrast_gamma, True, True, True),
        ]
    else:
        modes = [
            ("no_wm", "no_wm", None, False, 1.0, False, False, False),
            ("static_mid", "static_mid_velocity", None, False, 1.0, False, False, False),
            ("sel_exact_rms", "mid_velocity", selector, True, args.contrast_gamma, True, False, False),
            ("sel_inv_aware", "mid_velocity", selector, True, args.contrast_gamma, True, True, False),
            ("sel_domain_adaptive_v2", "mid_velocity", selector, True, args.contrast_gamma, True, True, True),
        ]

    ref_images: list[Image.Image] = []
    ref_cfg_maps: list[torch.Tensor] = []
    ref_var_median: float = 1.0
    var_telemetry: dict = {}
    mode_records: dict[str, list[dict]] = {}
    total_m = 354
    t_all = time.time()

    for label, vis_mode, sel_obj, pres_en, c_gamma, ex_rms, inv_w, use_adapt in modes:
        t0 = time.time()
        txt_src = texts_by_kind["no_wm" if label == "no_wm" else "ltw_cal"]
        gen_imgs, pv_maps, cfg_maps, vars_list, gains_list = [], [], [], [], []
        gain_ref = ref_var_median if use_adapt else None

        for start in range(0, n, args.batch_size):
            end = min(n, start + args.batch_size)
            res = adapter.generate_image_batch_selective(
                image_prompts=[suite[i]["image_prompt"] for i in range(start, end)],
                preceding_texts=[txt_src[i]["txt"] for i in range(start, end)],
                wm_mode=vis_mode,
                vis_injector=vis_inj if vis_mode != "no_wm" else None,
                key_manager=km,
                selector=sel_obj,
                init_noise=fixed_z0[start:end],
                mid_start_step=4,
                mid_end_step=14,
                preserve_energy=pres_en,
                r_text_values=[txt_src[i]["r_text_eff"] for i in range(start, end)],
                spatial_contrast_gamma=c_gamma,
                exact_rms=ex_rms,
                invertibility_weight=inv_w,
                adaptive_gain_ref=gain_ref,
                gain_min=0.80,
                gain_max=1.35,
            )
            for g in res:
                gen_imgs.append(g["image"])
                pv_maps.append(g["p_v_map"])
                cfg_maps.append(g["cfg_sens_map"])
                vars_list.append(g["x1_raw_var"])
                gains_list.append(g["applied_gain"])
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if label == "no_wm":
            ref_images = gen_imgs
            ref_cfg_maps = cfg_maps
            r1_vars = [vars_list[i] for i in range(n) if suite[i]["regime"] == "regime1_short_sci_nat_img"]
            r2_vars = [vars_list[i] for i in range(n) if suite[i]["regime"] == "regime2_long_gen_sci_img"]
            ref_var_median = float(np.median(vars_list))
            var_telemetry = {
                "overall_median": round(ref_var_median, 5),
                "regime1_nat_mean": round(float(np.mean(r1_vars)), 5),
                "regime1_nat_std": round(float(np.std(r1_vars)), 5),
                "regime2_chart_mean": round(float(np.mean(r2_vars)), 5),
                "regime2_chart_std": round(float(np.std(r2_vars)), 5),
            }
            print(f"[Stage C2 Telemetry] x1_raw_var: {var_telemetry}", flush=True)

        clip_scores = clip_eval.score_batch(gen_imgs, [it["image_prompt"] for it in suite])
        clip_img_sims = clip_eval.image_sim_batch(gen_imgs, ref_images)
        fid_list = [compute_spatial_fidelity(ref_images[i], gen_imgs[i], ref_cfg_maps[i]) for i in range(n)]

        attack_imgs = {
            "clean": gen_imgs,
            "jpg50": [apply_image_attack(im, "jpeg_50", seed=200 + i) for i, im in enumerate(gen_imgs)],
            "noise": [apply_image_attack(im, "noise_03", seed=300 + i) for i, im in enumerate(gen_imgs)],
            "crop75": [apply_image_attack(im, "crop_75", seed=400 + i) for i, im in enumerate(gen_imgs)],
        }
        img_prompts = [it["image_prompt"] for it in suite]
        prec_texts = [t["txt"] for t in txt_src]

        vis_scores = {k: {"vis": [], "bind": []} for k in attack_imgs}
        z_v_crop75_sync = []
        z_b_spliced_clean = []
        z_b_spliced_jpg50 = []

        for atk_name, atk_list in attack_imgs.items():
            for start in range(0, n, args.batch_size_inv):
                end = min(n, start + args.batch_size_inv)
                z0_hat_b = adapter.invert_image_batch(
                    atk_list[start:end], img_prompts[start:end], steps=args.invert_steps
                )
                for j in range(end - start):
                    idx = start + j
                    lat = z0_hat_b[j : j + 1]
                    zv, zb = compute_visual_fm_z_scores(
                        lat, prec_texts[idx], km, orthogonal_channels=True, bind_channel_frac=0.375
                    )
                    vis_scores[atk_name]["vis"].append(zv)
                    vis_scores[atk_name]["bind"].append(zb)
                    if atk_name == "crop75":
                        zv_s, _, total_m = compute_visual_fm_z_scores_sync(
                            lat.to(adapter.device), prec_texts[idx], km, orthogonal_channels=True, bind_channel_frac=0.375
                        )
                        z_v_crop75_sync.append(zv_s)
                    if atk_name in ("clean", "jpg50"):
                        wrong_txt = prec_texts[(idx + 7) % n]
                        _, zb_sp = compute_visual_fm_z_scores(
                            lat, wrong_txt, km, orthogonal_channels=True, bind_channel_frac=0.375
                        )
                        if atk_name == "clean":
                            z_b_spliced_clean.append(zb_sp)
                        else:
                            z_b_spliced_jpg50.append(zb_sp)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        recs = []
        for i in range(n):
            pv = pv_maps[i][0, 0].numpy()
            cs = ref_cfg_maps[i][0, 0].numpy()
            recs.append({
                "sample_id": suite[i]["sample_id"],
                "regime": suite[i]["regime"],
                "clip_score": float(clip_scores[i]),
                "clip_img_sim": float(clip_img_sims[i]),
                **fid_list[i],
                "x1_raw_var": vars_list[i],
                "applied_gain": gains_list[i],
                "p_v_rms": float(np.sqrt(np.mean(pv ** 2))),
                "p_v_fg": float(pv[cs >= np.quantile(cs, 0.70)].mean()),
                "p_v_bg": float(pv[cs <= np.quantile(cs, 0.30)].mean()),
                "z_t_clean": txt_src[i]["z_t_clean"],
                "z_t_trunc": txt_src[i]["z_t_trunc"],
                "z_v_clean": vis_scores["clean"]["vis"][i],
                "z_v_jpg50": vis_scores["jpg50"]["vis"][i],
                "z_v_noise": vis_scores["noise"]["vis"][i],
                "z_v_crop75_sync": z_v_crop75_sync[i],
                "z_b_clean": vis_scores["clean"]["bind"][i],
                "z_b_jpg50": vis_scores["jpg50"]["bind"][i],
                "z_b_spliced_clean": z_b_spliced_clean[i],
                "z_b_spliced_jpg50": z_b_spliced_jpg50[i],
            })
        mode_records[label] = recs
        print(f"[Stage C2] Finished {label} in {time.time() - t0:.1f}s", flush=True)

    showo2_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    showo2_tok = adapter.tokenizer
    showo2_vocab = adapter.vocab_size
    del adapter, clip_eval
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Paraphrase the 2 shared text sets ONCE with Qwen2.5-3B
    print("[Stage C2] Loading Qwen2.5-3B-Instruct Paraphraser...", flush=True)
    paraphraser = QwenParaphraser()
    paraphraser.load()
    rew_scores = {}
    for kind in ("no_wm", "ltw_cal"):
        rew_list = paraphraser.paraphrase_batch([t["txt"] for t in texts_by_kind[kind]], batch_size=16, max_new_tokens=110)
        rew_scores[kind] = [
            compute_text_z_score(showo2_tok.encode(rew, add_special_tokens=False), km, showo2_vocab, gamma=0.25)
            for rew in rew_list
        ]
    paraphraser.unload()

    tau_sync = float(norm.isf(1.0 - (1.0 - 0.01) ** (1.0 / max(1, total_m))))
    summary = {
        "config": vars(args),
        "var_telemetry": var_telemetry,
        "M_sync": total_m,
        "tau_sync": round(tau_sync, 4),
        "sidak_threshold": round(detector.threshold, 4),
        "showo2_peak_vram_gb": showo2_vram_gb,
        "modes": {},
    }

    for label, *_ in modes:
        recs = mode_records[label]
        z_t_rew_list = rew_scores["no_wm" if label == "no_wm" else "ltw_cal"]
        for i, rec in enumerate(recs):
            zv_crop_eq = _sync_z_to_equiv_z(rec["z_v_crop75_sync"], total_m)
            rec["z_t_rew"] = z_t_rew_list[i]
            rec["s_clean"] = detector.score(rec["z_t_clean"], rec["z_v_clean"], rec["z_b_clean"]).s_final
            rec["s_double_rew_jpg50"] = detector.score(rec["z_t_rew"], rec["z_v_jpg50"], 0.0).s_final
            rec["s_double_rew_noise"] = detector.score(rec["z_t_rew"], rec["z_v_noise"], 0.0).s_final
            rec["s_double_trunc_crop75_sync"] = detector.score(rec["z_t_trunc"], zv_crop_eq, 0.0).s_final

        r1 = [r for r in recs if r["regime"] == "regime1_short_sci_nat_img"]
        r2 = [r for r in recs if r["regime"] == "regime2_long_gen_sci_img"]
        summary["modes"][label] = {
            "overall": _summarize_c2(recs, detector, tau_sync),
            "regime1_nat": _summarize_c2(r1, detector, tau_sync),
            "regime2_chart": _summarize_c2(r2, detector, tau_sync),
        }
        ov = summary["modes"][label]["overall"]
        c2r2 = summary["modes"][label]["regime2_chart"]
        print(
            f"[C2] {label:20s} | ALL FG_SSIM={ov['fg_ssim']:.4f} CLIPSim={ov['clip_img_sim']:.2f} "
            f"JPG50(V)={ov['vis_only_jpg50_rate']:.3f} DblJ50={ov['double_rew_jpg50_rate']:.3f} SpJ50={ov['splice_auroc_jpg50']:.4f} | "
            f"CHART FG_SSIM={c2r2['fg_ssim']:.4f} gain={c2r2['applied_gain']:.2f} Zv={c2r2['z_vis_clean']:.2f}/J50={c2r2['z_vis_jpg50']:.2f} "
            f"DblJ50={c2r2['double_rew_jpg50_rate']:.3f} DblN={c2r2['double_rew_noise_rate']:.3f} SpJ50={c2r2['splice_auroc_jpg50']:.4f}",
            flush=True,
        )

    summary["total_elapsed_s"] = round(time.time() - t_all, 1)
    summary_file = out_dir / "summary.json"
    if args.only_adaptive and summary_file.exists():
        existing = json.loads(summary_file.read_text(encoding="utf-8"))
        for k, v in summary["modes"].items():
            if k != "no_wm" or "no_wm" not in existing.get("modes", {}):
                existing.setdefault("modes", {})[k] = v
        existing["v2_elapsed_s"] = summary["total_elapsed_s"]
        summary_file.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Stage C2] Done in {summary['total_elapsed_s']}s | Saved to {summary_file}", flush=True)


if __name__ == "__main__":
    main()
