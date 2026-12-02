import argparse
import gc
import json
import math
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
from cmltw.eval import CLIPScoreEvaluator, compute_auroc_and_tpr_at_fpr, numerical_factual_accuracy
from cmltw.selector.network import CrossModalSelector
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector, VisualFMInjector
from diagnose_showo2_fm import compute_spatial_fidelity
from run_stage_b2_joint_eval import _build_b2_asymmetric_suite, _sync_z_to_equiv_z


def _summarize_c1_records(recs: list[dict], detector: CalibratedMaxStoufferDetector, tau_sync: float) -> dict:
    if not recs:
        return {}
    th = detector.threshold
    th_lin = 2.3263
    num_accs = [r["num_acc"] for r in recs if r["num_acc"] is not None]
    out = {
        "n": len(recs),
        "num_acc": round(float(np.mean(num_accs)), 4) if num_accs else None,
        "clip_score": round(float(np.mean([r["clip_score"] for r in recs])), 3),
        "clip_img_sim": round(float(np.mean([r["clip_img_sim"] for r in recs])), 3),
        "psnr_db": round(float(np.mean([r["psnr"] for r in recs])), 2),
        "ssim": round(float(np.mean([r["ssim"] for r in recs])), 4),
        "fg_ssim": round(float(np.mean([r["fg_ssim"] for r in recs])), 4),
        "bg_ssim": round(float(np.mean([r["bg_ssim"] for r in recs])), 4),
        "fg_bg_l1_ratio": round(float(np.mean([r["fg_bg_l1_ratio"] for r in recs])), 3),
        "mean_text_len": round(float(np.mean([r["text_len"] for r in recs])), 1),
        "mean_p_t": round(float(np.mean([r["p_t_mean"] for r in recs])), 4),
        "mean_r_text_eff": round(float(np.mean([r["r_text_eff"] for r in recs])), 4),
        "mean_p_v": round(float(np.mean([r["p_v_mean"] for r in recs])), 4),
        "mean_p_v_fg": round(float(np.mean([r["p_v_fg"] for r in recs])), 4),
        "mean_p_v_bg": round(float(np.mean([r["p_v_bg"] for r in recs])), 4),
        "z_text_clean": round(float(np.mean([r["z_t_clean"] for r in recs])), 2),
        "z_text_rew": round(float(np.mean([r["z_t_rew"] for r in recs])), 2),
        "z_text_trunc": round(float(np.mean([r["z_t_trunc"] for r in recs])), 2),
        "z_vis_clean": round(float(np.mean([r["z_v_clean"] for r in recs])), 2),
        "z_vis_jpg50": round(float(np.mean([r["z_v_jpg50"] for r in recs])), 2),
        "z_vis_noise": round(float(np.mean([r["z_v_noise"] for r in recs])), 2),
        "z_vis_crop75_raw": round(float(np.mean([r["z_v_crop75"] for r in recs])), 2),
        "z_vis_crop75_sync": round(float(np.mean([r["z_v_crop75_sync"] for r in recs])), 2),
        "z_bind_clean": round(float(np.mean([r["z_b_clean"] for r in recs])), 2),
        "z_bind_jpg50": round(float(np.mean([r["z_b_jpg50"] for r in recs])), 2),
        "sidak_clean_rate": round(float(np.mean([r["s_clean"] > th for r in recs])), 4),
        "sidak_rew_txt_keep_img_rate": round(float(np.mean([r["s_rew_txt"] > th for r in recs])), 4),
        "sidak_trunc_txt_keep_img_rate": round(float(np.mean([r["s_trunc_txt"] > th for r in recs])), 4),
        "sidak_keep_txt_jpg50_rate": round(float(np.mean([r["s_jpg50"] > th for r in recs])), 4),
        "sidak_keep_txt_noise_rate": round(float(np.mean([r["s_noise"] > th for r in recs])), 4),
        "sidak_keep_txt_crop75_raw_rate": round(float(np.mean([r["s_crop75_raw"] > th for r in recs])), 4),
        "sidak_keep_txt_crop75_sync_rate": round(float(np.mean([r["s_crop75_sync"] > th for r in recs])), 4),
        "double_rew_jpg50_rate": round(float(np.mean([r["s_double_rew_jpg50"] > th for r in recs])), 4),
        "double_rew_noise_rate": round(float(np.mean([r["s_double_rew_noise"] > th for r in recs])), 4),
        "double_trunc_crop75_sync_rate": round(float(np.mean([r["s_double_trunc_crop75_sync"] > th for r in recs])), 4),
        "vis_only_jpg50_rate": round(float(np.mean([r["z_v_jpg50"] > th for r in recs])), 4),
        "vis_only_noise_rate": round(float(np.mean([r["z_v_noise"] > th for r in recs])), 4),
        "vis_only_crop75_sync_rate": round(float(np.mean([r["z_v_crop75_sync"] > tau_sync for r in recs])), 4),
        "linear_clean_rate": round(float(np.mean([r["lin_clean"] > th_lin for r in recs])), 4),
        "linear_rew_txt_rate": round(float(np.mean([r["lin_rew_txt"] > th_lin for r in recs])), 4),
        "linear_jpg50_rate": round(float(np.mean([r["lin_jpg50"] > th_lin for r in recs])), 4),
        "linear_noise_rate": round(float(np.mean([r["lin_noise"] > th_lin for r in recs])), 4),
        "linear_double_rew_jpg50_rate": round(float(np.mean([r["lin_double_rew_jpg50"] > th_lin for r in recs])), 4),
        "linear_double_rew_noise_rate": round(float(np.mean([r["lin_double_rew_noise"] > th_lin for r in recs])), 4),
        "linear_double_trunc_crop75_sync_rate": round(float(np.mean([r["lin_double_trunc_crop75_sync"] > th_lin for r in recs])), 4),
    }
    sp_clean, _, _ = compute_auroc_and_tpr_at_fpr([r["z_b_clean"] for r in recs], [r["z_b_spliced_clean"] for r in recs], target_fpr=0.05)
    sp_jpg50, _, _ = compute_auroc_and_tpr_at_fpr([r["z_b_jpg50"] for r in recs], [r["z_b_spliced_jpg50"] for r in recs], target_fpr=0.05)
    out["splice_auroc_clean"] = round(float(sp_clean), 4)
    out["splice_auroc_jpg50"] = round(float(sp_jpg50), 4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C1: Equal-Energy Selective + Fair Calibrated LTW + Compound Double Attacks")
    parser.add_argument("--config", type=str, default="configs/selector_mgda.yaml")
    parser.add_argument("--ckpt", type=str, default="outputs/checkpoints/show_o2_b1/selector.pt")
    parser.add_argument("--num-per-regime", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--delta-text", type=float, default=3.5)
    parser.add_argument("--gamma-vis", type=float, default=0.25)
    parser.add_argument("--invert-steps", type=int, default=15)
    parser.add_argument("--contrast-gamma", type=float, default=1.5)
    parser.add_argument("--out-dir", type=str, default="outputs/stage_c1_showo2_v2")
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

    suite = _build_b2_asymmetric_suite(num_per_regime=args.num_per_regime)
    n = len(suite)
    print(f"[Stage C1] Suite size={n} (Regime1={args.num_per_regime}, Regime2={args.num_per_regime})", flush=True)

    adapter = ShowO2Adapter(num_inference_steps=20)
    print("[Stage C1] Loading Show-o2-1.5B...", flush=True)
    adapter.load(eager_attention=False)
    clip_eval = CLIPScoreEvaluator()
    clip_eval.load()

    km = DualLayerKeyManager(master_key=b"cm-ltw-c1-joint-eval-key")
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=args.delta_text)
    vis_inj = VisualFMInjector(km, gamma_vis=args.gamma_vis, orthogonal_channels=True, bind_channel_frac=0.375)
    detector = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")

    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    g_noise = torch.Generator(device="cpu").manual_seed(2026)
    fixed_z0 = torch.randn((n, adapter.image_latent_dim, h_lat, w_lat), generator=g_noise, dtype=torch.float32)

    systems = [
        ("no_wm", "no_wm", "no_wm", None, False, 1.0),
        ("static_joint", "static", "static_z0", None, False, 1.0),
        ("ltw_cal_plus_static_mid", "ltw_entropy", "static_mid_velocity", None, False, 1.0),
        ("cm_ltw_eq_joint", "cm_ltw", "mid_velocity", selector, True, args.contrast_gamma),
    ]

    ref_images: list[Image.Image] = []
    ref_cfg_maps: list[torch.Tensor] = []
    mode_data: dict[str, list[dict]] = {}
    t_all = time.time()
    total_m = 354
    calibrated_ltw_thresh = 0.18
    all_no_wm_entropies: list[float] = []

    for sys_name, txt_mode, vis_mode, sel_obj, preserve_energy, c_gamma in systems:
        t0 = time.time()
        print(f"\n[Stage C1] Generating system={sys_name} (ltw_thresh={calibrated_ltw_thresh:.4f})...", flush=True)
        items_res = []
        for idx, it in enumerate(suite):
            txt, txt_ids, ents, p_t_list = adapter.generate_text_with_stats(
                prompt=it["text_prompt"],
                max_new_tokens=it["max_new_tokens"],
                mode=txt_mode,
                text_injector=text_inj if txt_mode != "no_wm" else None,
                ltw_entropy_thresh=calibrated_ltw_thresh,
                selector=sel_obj if txt_mode == "cm_ltw" else None,
                r_vis_init=0.5,
            )
            if sys_name == "no_wm":
                all_no_wm_entropies.extend(ents)
            p_t_mean = float(np.mean(p_t_list)) if p_t_list else 0.0
            r_text_eff = p_t_mean * min(1.0, float(len(txt_ids)) / 96.0)
            items_res.append({
                **it,
                "idx": idx,
                "txt": txt,
                "txt_ids": txt_ids,
                "text_len": len(txt_ids),
                "p_t_mean": p_t_mean,
                "r_text_eff": r_text_eff,
            })

        if sys_name == "no_wm" and all_no_wm_entropies:
            calibrated_ltw_thresh = float(np.quantile(all_no_wm_entropies, 0.60))
            print(f"[Stage C1 Calibration] no_wm 60th-percentile entropy threshold = {calibrated_ltw_thresh:.4f}", flush=True)

        gen_imgs, pv_maps, cfg_maps = [], [], []
        for start in range(0, n, args.batch_size):
            end = min(n, start + args.batch_size)
            chunk = items_res[start:end]
            res = adapter.generate_image_batch_selective(
                image_prompts=[c["image_prompt"] for c in chunk],
                preceding_texts=[c["txt"] for c in chunk],
                wm_mode=vis_mode,
                vis_injector=vis_inj if vis_mode != "no_wm" else None,
                key_manager=km,
                selector=sel_obj if vis_mode == "mid_velocity" else None,
                init_noise=fixed_z0[start:end],
                mid_start_step=4,
                mid_end_step=14,
                preserve_energy=preserve_energy,
                r_text_values=[c["r_text_eff"] for c in chunk],
                spatial_contrast_gamma=c_gamma,
            )
            for g in res:
                gen_imgs.append(g["image"])
                pv_maps.append(g["p_v_map"])
                cfg_maps.append(g["cfg_sens_map"])
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if sys_name == "no_wm":
            ref_images = gen_imgs
            ref_cfg_maps = cfg_maps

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
        prec_texts = [it["txt"] for it in items_res]

        vis_scores = {k: {"vis": [], "bind": []} for k in attack_imgs}
        z_v_crop75_sync = []
        z_b_spliced_clean = []
        z_b_spliced_jpg50 = []

        for atk_name, atk_list in attack_imgs.items():
            for start in range(0, n, args.batch_size):
                end = min(n, start + args.batch_size)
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
                        wrong_txt = prec_texts[(idx + 17) % n]
                        _, zb_sp = compute_visual_fm_z_scores(
                            lat, wrong_txt, km, orthogonal_channels=True, bind_channel_frac=0.375
                        )
                        if atk_name == "clean":
                            z_b_spliced_clean.append(zb_sp)
                        else:
                            z_b_spliced_jpg50.append(zb_sp)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for i, rec in enumerate(items_res):
            pv = pv_maps[i][0, 0].numpy()
            cs = ref_cfg_maps[i][0, 0].numpy()
            rec["p_v_mean"] = float(pv.mean())
            rec["p_v_fg"] = float(pv[cs >= np.quantile(cs, 0.70)].mean())
            rec["p_v_bg"] = float(pv[cs <= np.quantile(cs, 0.30)].mean())
            rec["clip_score"] = float(clip_scores[i])
            rec["clip_img_sim"] = float(clip_img_sims[i])
            rec.update(fid_list[i])
            rec["num_acc"] = (
                numerical_factual_accuracy(rec["txt"], rec["ref_numbers"]) if rec["ref_numbers"] else None
            )
            rec["z_t_clean"] = compute_text_z_score(rec["txt_ids"], km, adapter.vocab_size, gamma=0.25)
            trunc_ids = rec["txt_ids"][: max(4, len(rec["txt_ids"]) // 2)]
            rec["z_t_trunc"] = compute_text_z_score(trunc_ids, km, adapter.vocab_size, gamma=0.25)
            rec["z_v_clean"] = vis_scores["clean"]["vis"][i]
            rec["z_v_jpg50"] = vis_scores["jpg50"]["vis"][i]
            rec["z_v_noise"] = vis_scores["noise"]["vis"][i]
            rec["z_v_crop75"] = vis_scores["crop75"]["vis"][i]
            rec["z_v_crop75_sync"] = z_v_crop75_sync[i]
            rec["z_b_clean"] = vis_scores["clean"]["bind"][i]
            rec["z_b_jpg50"] = vis_scores["jpg50"]["bind"][i]
            rec["z_b_spliced_clean"] = z_b_spliced_clean[i]
            rec["z_b_spliced_jpg50"] = z_b_spliced_jpg50[i]

        mode_data[sys_name] = items_res
        print(f"[Stage C1] Finished {sys_name} in {time.time() - t0:.1f}s", flush=True)

    showo2_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    showo2_tok = adapter.tokenizer
    showo2_vocab = adapter.vocab_size

    del adapter, clip_eval
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n[Stage C1] Loading Qwen2.5-3B-Instruct Paraphraser...", flush=True)
    paraphraser = QwenParaphraser()
    paraphraser.load()

    tau_sync = float(norm.isf(1.0 - (1.0 - 0.01) ** (1.0 / max(1, total_m))))
    summary = {
        "config": vars(args),
        "calibrated_ltw_thresh": round(calibrated_ltw_thresh, 4),
        "M_sync": total_m,
        "tau_sync": round(tau_sync, 4),
        "sidak_threshold": round(detector.threshold, 4),
        "showo2_peak_vram_gb": showo2_vram_gb,
        "systems": {},
    }

    all_records_out = []
    for sys_name, _, _, _, _, _ in systems:
        recs = mode_data[sys_name]
        rew_texts = paraphraser.paraphrase_batch([r["txt"] for r in recs], batch_size=16, max_new_tokens=110)
        for rec, rew in zip(recs, rew_texts):
            rew_ids = showo2_tok.encode(rew, add_special_tokens=False)
            rec["rew_txt"] = rew
            rec["z_t_rew"] = compute_text_z_score(rew_ids, km, showo2_vocab, gamma=0.25)

            zv_crop_eq = _sync_z_to_equiv_z(rec["z_v_crop75_sync"], total_m)
            rec["s_clean"] = detector.score(rec["z_t_clean"], rec["z_v_clean"], rec["z_b_clean"]).s_final
            rec["s_rew_txt"] = detector.score(rec["z_t_rew"], rec["z_v_clean"], 0.0).s_final
            rec["s_trunc_txt"] = detector.score(rec["z_t_trunc"], rec["z_v_clean"], 0.0).s_final
            rec["s_jpg50"] = detector.score(rec["z_t_clean"], rec["z_v_jpg50"], rec["z_b_jpg50"]).s_final
            rec["s_noise"] = detector.score(rec["z_t_clean"], rec["z_v_noise"], 0.0).s_final
            rec["s_crop75_raw"] = detector.score(rec["z_t_clean"], rec["z_v_crop75"], 0.0).s_final
            rec["s_crop75_sync"] = detector.score(rec["z_t_clean"], zv_crop_eq, 0.0).s_final

            # Compound Double Attacks
            rec["s_double_rew_jpg50"] = detector.score(rec["z_t_rew"], rec["z_v_jpg50"], 0.0).s_final
            rec["s_double_rew_noise"] = detector.score(rec["z_t_rew"], rec["z_v_noise"], 0.0).s_final
            rec["s_double_trunc_crop75_sync"] = detector.score(rec["z_t_trunc"], zv_crop_eq, 0.0).s_final

            rec["lin_clean"] = (rec["z_t_clean"] + rec["z_v_clean"]) / math.sqrt(2.0)
            rec["lin_rew_txt"] = (rec["z_t_rew"] + rec["z_v_clean"]) / math.sqrt(2.0)
            rec["lin_jpg50"] = (rec["z_t_clean"] + rec["z_v_jpg50"]) / math.sqrt(2.0)
            rec["lin_noise"] = (rec["z_t_clean"] + rec["z_v_noise"]) / math.sqrt(2.0)
            rec["lin_double_rew_jpg50"] = (rec["z_t_rew"] + rec["z_v_jpg50"]) / math.sqrt(2.0)
            rec["lin_double_rew_noise"] = (rec["z_t_rew"] + rec["z_v_noise"]) / math.sqrt(2.0)
            rec["lin_double_trunc_crop75_sync"] = (rec["z_t_trunc"] + zv_crop_eq) / math.sqrt(2.0)

            rec_save = {k: v for k, v in rec.items() if k != "txt_ids"}
            rec_save["system"] = sys_name
            all_records_out.append(rec_save)

        r1 = [r for r in recs if r["regime"] == "regime1_short_sci_nat_img"]
        r2 = [r for r in recs if r["regime"] == "regime2_long_gen_sci_img"]
        summary["systems"][sys_name] = {
            "overall": _summarize_c1_records(recs, detector, tau_sync),
            "regime1_short_sci_nat_img": _summarize_c1_records(r1, detector, tau_sync),
            "regime2_long_gen_sci_img": _summarize_c1_records(r2, detector, tau_sync),
        }
        ov = summary["systems"][sys_name]["overall"]
        print(
            f"[C1] {sys_name:24s} | p_t={ov['mean_p_t']:.3f} NumAcc={ov['num_acc']} CLIPSim={ov['clip_img_sim']:.2f} FG_SSIM={ov['fg_ssim']:.4f} | "
            f"JPG50(V)={ov['vis_only_jpg50_rate']:.3f} DblRewJ50={ov['double_rew_jpg50_rate']:.3f} "
            f"DblRewN={ov['double_rew_noise_rate']:.3f} DblTrC75={ov['double_trunc_crop75_sync_rate']:.3f} "
            f"SpJ50={ov['splice_auroc_jpg50']:.4f}",
            flush=True,
        )

    paraphraser.unload()
    summary["overall_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    summary["total_elapsed_s"] = round(time.time() - t_all, 1)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out_dir / "records.jsonl", "w", encoding="utf-8") as f:
        for r in all_records_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n[Stage C1] Done in {summary['total_elapsed_s']}s | Saved to {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
