import argparse
import gc
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from PIL import Image
from scipy.linalg import sqrtm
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
from run_chartqa_7b_clean import _parse_float, chartqa_relaxed_accuracy
from run_stage_b2_joint_eval import _sync_z_to_equiv_z


def build_public_200_suite(
    coco_json: Path = Path("data/coco/captions_100.json"),
    chartqa_parquet: Path = Path("data/chartqa/test.parquet"),
    n_coco: int = 100,
    n_chartqa: int = 100,
) -> list[dict]:
    """Build 200-sample public benchmark: 100 MS-COCO natural + 100 ChartQA numeric."""
    caps = json.loads(Path(coco_json).read_text(encoding="utf-8"))[:n_coco]
    suite: list[dict] = []
    for i, item in enumerate(caps):
        cap = item["caption"].strip()
        suite.append({
            "sample_id": item.get("id", f"coco_{i:03d}"),
            "domain": "coco_nat",
            "text_prompt": f"Write a vivid 80-word encyclopedia description of the scene: {cap}.",
            "image_prompt": cap,
            "max_new_tokens": 96,
            "gt_str": None,
            "gt_val": None,
        })

    df = pd.read_parquet(chartqa_parquet, columns=["query", "label"])
    c_count = 0
    for idx, row in df.iterrows():
        labels = row["label"]
        gt_str = str(labels[0]) if isinstance(labels, (list, np.ndarray)) and len(labels) > 0 else str(labels)
        gt_val = _parse_float(gt_str)
        if gt_val is None:
            continue
        query = str(row["query"]).strip()
        suite.append({
            "sample_id": f"cqa_{idx:04d}",
            "domain": "chartqa_sci",
            "text_prompt": (
                f"Chart analysis question: {query} The verified ground-truth value is {gt_str}. "
                f"State the exact numerical answer ({gt_str}) verbatim and give a concise 25-word factual takeaway."
            ),
            "image_prompt": f"A clean scientific chart on white background illustrating: {query}",
            "max_new_tokens": 40,
            "gt_str": gt_str,
            "gt_val": gt_val,
        })
        c_count += 1
        if c_count >= n_chartqa:
            break

    return suite


@torch.inference_mode()
def compute_lpips_batch(
    lpips_fn,
    imgs_a: list[Image.Image],
    imgs_b: list[Image.Image],
    device: torch.device,
    batch_size: int = 16,
) -> list[float]:
    if lpips_fn is None:
        return [float("nan")] * len(imgs_a)
    vals: list[float] = []
    for start in range(0, len(imgs_a), batch_size):
        ta = []
        tb = []
        for a, b in zip(imgs_a[start : start + batch_size], imgs_b[start : start + batch_size]):
            aa = np.asarray(a.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
            bb = np.asarray(b.convert("RGB").resize(a.size, Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0
            ta.append(torch.from_numpy(aa).permute(2, 0, 1))
            tb.append(torch.from_numpy(bb).permute(2, 0, 1))
        xa = torch.stack(ta, dim=0).to(device)
        xb = torch.stack(tb, dim=0).to(device)
        d = lpips_fn(xa, xb).view(-1).cpu().tolist()
        vals.extend([float(x) for x in d])
    return vals


def compute_clip_fid(feats_a: np.ndarray, feats_b: np.ndarray, eps: float = 1e-6) -> float:
    """Fréchet Distance on 512-d normalized CLIP image embeddings."""
    if len(feats_a) < 2 or len(feats_b) < 2:
        return 0.0
    mu_a = np.mean(feats_a, axis=0)
    mu_b = np.mean(feats_b, axis=0)
    sig_a = np.cov(feats_a, rowvar=False) + eps * np.eye(feats_a.shape[1])
    sig_b = np.cov(feats_b, rowvar=False) + eps * np.eye(feats_b.shape[1])
    covmean, _ = sqrtm(sig_a @ sig_b, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu_a - mu_b
    fd = float(np.sum(diff ** 2) + np.trace(sig_a + sig_b - 2.0 * covmean))
    return max(0.0, fd)


def _summarize_d1(recs: list[dict], detector: CalibratedMaxStoufferDetector, tau_sync: float) -> dict:
    if not recs:
        return {}
    th = detector.threshold
    th_lin = 2.3263
    num_accs = [r["num_acc"] for r in recs if r["num_acc"] is not None]
    lpips_vals = [r["lpips_alex"] for r in recs if r.get("lpips_alex") is not None and not np.isnan(r["lpips_alex"])]
    out = {
        "n": len(recs),
        "num_acc": round(float(np.mean(num_accs)), 4) if num_accs else None,
        "clip_score": round(float(np.mean([r["clip_score"] for r in recs])), 3),
        "clip_img_sim": round(float(np.mean([r["clip_img_sim"] for r in recs])), 3),
        "lpips_alex": round(float(np.mean(lpips_vals)), 4) if lpips_vals else None,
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
        "mean_text_len": round(float(np.mean([r["text_len"] for r in recs])), 1),
        "mean_p_t": round(float(np.mean([r["p_t_mean"] for r in recs])), 4),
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
    parser = argparse.ArgumentParser(description="Stage D1: 200-Sample Public MS-COCO + ChartQA Joint Evaluation")
    parser.add_argument("--config", type=str, default="configs/selector_mgda.yaml")
    parser.add_argument("--ckpt", type=str, default="outputs/checkpoints/show_o2_b1/selector.pt")
    parser.add_argument("--n-coco", type=int, default=100)
    parser.add_argument("--n-chartqa", type=int, default=100)
    parser.add_argument("--coco-json", type=str, default="data/coco/captions_100.json")
    parser.add_argument("--text-batch-size", type=int, default=16)
    parser.add_argument("--batch-size-gen", type=int, default=8)
    parser.add_argument("--batch-size-inv", type=int, default=12)
    parser.add_argument("--delta-text", type=float, default=3.5)
    parser.add_argument("--gamma-vis", type=float, default=0.25)
    parser.add_argument("--invert-steps", type=int, default=15)
    parser.add_argument("--contrast-gamma", type=float, default=1.5)
    parser.add_argument("--out-dir", type=str, default="outputs/stage_d1_large200")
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

    suite = build_public_200_suite(
        coco_json=Path(args.coco_json),
        n_coco=args.n_coco,
        n_chartqa=args.n_chartqa,
    )
    n = len(suite)
    print(f"[Stage D1] Public suite size={n} (COCO={args.n_coco}, ChartQA={args.n_chartqa})", flush=True)

    adapter = ShowO2Adapter(num_inference_steps=20)
    print("[Stage D1] Loading Show-o2-1.5B...", flush=True)
    adapter.load(eager_attention=False)
    clip_eval = CLIPScoreEvaluator()
    clip_eval.load()

    lpips_fn = None
    try:
        import lpips  # type: ignore
        lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
        print("[Stage D1] LPIPS (AlexNet) loaded.", flush=True)
    except Exception as e:
        print(f"[Stage D1] LPIPS unavailable, skipping: {e}", flush=True)

    km = DualLayerKeyManager(master_key=b"cm-ltw-d1-public200-key")
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=args.delta_text)
    vis_inj = VisualFMInjector(km, gamma_vis=args.gamma_vis, orthogonal_channels=True, bind_channel_frac=0.375)
    detector = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")

    # 1. Generate 3 shared text sets: no_wm, static, ltw_cal
    t_txt = time.time()
    calibrated_ltw_thresh = 0.14
    texts_by_kind: dict[str, list[dict]] = {}
    all_no_wm_ents: list[float] = []

    for kind, t_mode in [("no_wm", "no_wm"), ("static", "static"), ("ltw_cal", "ltw_entropy")]:
        t_k = time.time()
        lst = []
        tb = max(1, int(args.text_batch_size))
        for start in range(0, n, tb):
            end = min(n, start + tb)
            chunk = suite[start:end]
            batch_out = adapter.generate_text_batch_with_stats(
                prompts=[it["text_prompt"] for it in chunk],
                max_new_tokens_list=[it["max_new_tokens"] for it in chunk],
                mode=t_mode,
                text_injector=text_inj if t_mode != "no_wm" else None,
                ltw_entropy_thresh=calibrated_ltw_thresh,
            )
            for offset, (txt, txt_ids, ents, p_t_list) in enumerate(batch_out):
                idx = start + offset
                it = suite[idx]
                if kind == "no_wm":
                    all_no_wm_ents.extend(ents)
                p_t_mean = float(np.mean(p_t_list)) if p_t_list else 0.0
                r_text_eff = p_t_mean * min(1.0, float(len(txt_ids)) / 96.0)
                z_t_clean = compute_text_z_score(txt_ids, km, adapter.vocab_size, gamma=0.25)
                trunc_ids = txt_ids[: max(4, len(txt_ids) // 2)]
                z_t_trunc = compute_text_z_score(trunc_ids, km, adapter.vocab_size, gamma=0.25)
                num_acc = chartqa_relaxed_accuracy(txt, it["gt_val"]) if it["gt_val"] is not None else None
                lst.append({
                    **it,
                    "idx": idx,
                    "txt": txt,
                    "txt_ids": txt_ids,
                    "text_len": len(txt_ids),
                    "p_t_mean": p_t_mean,
                    "r_text_eff": r_text_eff,
                    "z_t_clean": z_t_clean,
                    "z_t_trunc": z_t_trunc,
                    "num_acc": num_acc,
                })
        if kind == "no_wm" and all_no_wm_ents:
            calibrated_ltw_thresh = float(np.quantile(all_no_wm_ents, 0.60))
            print(f"[Stage D1] Calibrated 60th-pct ltw_thresh = {calibrated_ltw_thresh:.4f}", flush=True)
        texts_by_kind[kind] = lst
        print(f"[Stage D1] Text kind={kind} done in {time.time() - t_k:.1f}s", flush=True)

    # Save text sets cleanly on disk
    for kind, lst in texts_by_kind.items():
        (out_dir / f"texts_{kind}.json").write_text(
            json.dumps([{k: v for k, v in x.items() if k != "txt_ids"} for x in lst], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    print(f"[Stage D1] All 3 shared text sets generated in {time.time() - t_txt:.1f}s", flush=True)

    # 2. Visual generation & reverse ODE inversion across 4 systems
    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    g_noise = torch.Generator(device="cpu").manual_seed(2026)
    fixed_z0 = torch.randn((n, adapter.image_latent_dim, h_lat, w_lat), generator=g_noise, dtype=torch.float32)

    systems = [
        ("no_wm", "no_wm", "no_wm", None, False, 1.0, False, False, False),
        ("static_joint", "static", "static_z0", None, False, 1.0, False, False, False),
        ("ltw_cal_plus_static_mid", "ltw_cal", "static_mid_velocity", None, False, 1.0, False, False, False),
        ("cm_ltw_adaptive_v2", "ltw_cal", "mid_velocity", selector, True, args.contrast_gamma, True, True, True),
    ]

    ref_images: list[Image.Image] = []
    ref_cfg_maps: list[torch.Tensor] = []
    ref_clip_embs: np.ndarray = np.zeros((0, 512), dtype=np.float32)
    clip_fid_by_sys: dict[str, dict[str, float]] = {}
    ref_var_median: float = 0.025
    var_telemetry: dict = {}
    mode_records: dict[str, list[dict]] = {}
    total_m = 354
    bs_gen = int(args.batch_size_gen)
    bs_inv = int(args.batch_size_inv)
    t_all = time.time()

    for sys_name, txt_kind, vis_mode, sel_obj, pres_en, c_gamma, ex_rms, inv_w, use_adapt in systems:
        t0 = time.time()
        txt_src = texts_by_kind[txt_kind]
        gain_ref = ref_var_median if use_adapt else None
        gen_imgs, pv_maps, cfg_maps, vars_list, gains_list = [], [], [], [], []

        print(f"\n[Stage D1] Generating visual system={sys_name} (bs_gen={bs_gen}, bs_inv={bs_inv})...", flush=True)
        start = 0
        while start < n:
            end = min(n, start + bs_gen)
            try:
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
                start = end
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and bs_gen > 4:
                    bs_gen = max(4, bs_gen - 2)
                    print(f"[Stage D1] CUDA OOM on gen batch, reducing bs_gen -> {bs_gen}", flush=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                else:
                    raise

        if sys_name == "no_wm":
            ref_images = gen_imgs
            ref_cfg_maps = cfg_maps
            c_vars = [vars_list[i] for i in range(n) if suite[i]["domain"] == "coco_nat"]
            q_vars = [vars_list[i] for i in range(n) if suite[i]["domain"] == "chartqa_sci"]
            ref_var_median = float(np.median(vars_list))
            var_telemetry = {
                "overall_median": round(ref_var_median, 5),
                "coco_nat_mean": round(float(np.mean(c_vars)), 5),
                "coco_nat_std": round(float(np.std(c_vars)), 5),
                "chartqa_sci_mean": round(float(np.mean(q_vars)), 5),
                "chartqa_sci_std": round(float(np.std(q_vars)), 5),
            }
            print(f"[Stage D1 Telemetry] x1_raw_var: {var_telemetry}", flush=True)

        clip_scores = clip_eval.score_batch(gen_imgs, [it["image_prompt"] for it in suite])
        clip_img_sims = clip_eval.image_sim_batch(gen_imgs, ref_images)
        cur_clip_embs = clip_eval.get_image_embeddings(gen_imgs, batch_size=32)
        if sys_name == "no_wm":
            ref_clip_embs = cur_clip_embs
        c_mask = np.array([it["domain"] == "coco_nat" for it in suite], dtype=bool)
        q_mask = np.array([it["domain"] == "chartqa_sci" for it in suite], dtype=bool)
        clip_fid_by_sys[sys_name] = {
            "overall": round(compute_clip_fid(cur_clip_embs, ref_clip_embs), 5),
            "coco_nat": round(compute_clip_fid(cur_clip_embs[c_mask], ref_clip_embs[c_mask]), 5),
            "chartqa_sci": round(compute_clip_fid(cur_clip_embs[q_mask], ref_clip_embs[q_mask]), 5),
        }
        lpips_vals = compute_lpips_batch(lpips_fn, gen_imgs, ref_images, device=device, batch_size=16)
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
            idx_s = 0
            while idx_s < n:
                idx_e = min(n, idx_s + bs_inv)
                try:
                    z0_hat_b = adapter.invert_image_batch(
                        atk_list[idx_s:idx_e], img_prompts[idx_s:idx_e], steps=args.invert_steps
                    )
                    for j in range(idx_e - idx_s):
                        idx = idx_s + j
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
                            wrong_txt = prec_texts[(idx + 37) % n]
                            _, zb_sp = compute_visual_fm_z_scores(
                                lat, wrong_txt, km, orthogonal_channels=True, bind_channel_frac=0.375
                            )
                            if atk_name == "clean":
                                z_b_spliced_clean.append(zb_sp)
                            else:
                                z_b_spliced_jpg50.append(zb_sp)
                    idx_s = idx_e
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and bs_inv > 6:
                        bs_inv = max(6, bs_inv - 4)
                        print(f"[Stage D1] CUDA OOM on inv batch, reducing bs_inv -> {bs_inv}", flush=True)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    else:
                        raise

        recs = []
        for i in range(n):
            pv = pv_maps[i][0, 0].numpy()
            cs = ref_cfg_maps[i][0, 0].numpy()
            recs.append({
                "sample_id": suite[i]["sample_id"],
                "domain": suite[i]["domain"],
                "txt_kind": txt_kind,
                "txt": txt_src[i]["txt"],
                "text_len": txt_src[i]["text_len"],
                "p_t_mean": txt_src[i]["p_t_mean"],
                "num_acc": txt_src[i]["num_acc"],
                "clip_score": float(clip_scores[i]),
                "clip_img_sim": float(clip_img_sims[i]),
                "lpips_alex": float(lpips_vals[i]),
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
                "z_v_crop75": vis_scores["crop75"]["vis"][i],
                "z_v_crop75_sync": z_v_crop75_sync[i],
                "z_b_clean": vis_scores["clean"]["bind"][i],
                "z_b_jpg50": vis_scores["jpg50"]["bind"][i],
                "z_b_spliced_clean": z_b_spliced_clean[i],
                "z_b_spliced_jpg50": z_b_spliced_jpg50[i],
            })
        mode_records[sys_name] = recs
        (out_dir / f"sys_{sys_name}.json").write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")
        print(f"[Stage D1] Checkpointed {sys_name} in {time.time() - t0:.1f}s (zv_clean={np.mean([r['z_v_clean'] for r in recs]):.2f}, zv_j50={np.mean([r['z_v_jpg50'] for r in recs]):.2f})", flush=True)

    showo2_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    showo2_tok = adapter.tokenizer
    showo2_vocab = adapter.vocab_size
    del adapter, clip_eval, lpips_fn
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Paraphrase the 3 shared text sets with Qwen2.5-3B
    print("\n[Stage D1] Loading Qwen2.5-3B-Instruct Paraphraser...", flush=True)
    paraphraser = QwenParaphraser()
    paraphraser.load()
    rew_z_by_kind = {}
    for kind in ("no_wm", "static", "ltw_cal"):
        rew_texts = paraphraser.paraphrase_batch([x["txt"] for x in texts_by_kind[kind]], batch_size=16, max_new_tokens=110)
        rew_z_by_kind[kind] = [
            compute_text_z_score(showo2_tok.encode(r, add_special_tokens=False), km, showo2_vocab, gamma=0.25)
            for r in rew_texts
        ]
    paraphraser.unload()

    tau_sync = float(norm.isf(1.0 - (1.0 - 0.01) ** (1.0 / max(1, total_m))))
    summary = {
        "config": vars(args),
        "calibrated_ltw_thresh": round(calibrated_ltw_thresh, 4),
        "var_telemetry": var_telemetry,
        "M_sync": total_m,
        "tau_sync": round(tau_sync, 4),
        "sidak_threshold": round(detector.threshold, 4),
        "showo2_peak_vram_gb": showo2_vram_gb,
        "systems": {},
    }

    all_records_out = []
    for sys_name, txt_kind, *_ in systems:
        recs = mode_records[sys_name]
        z_t_rew_list = rew_z_by_kind[txt_kind]
        for i, rec in enumerate(recs):
            zv_crop_eq = _sync_z_to_equiv_z(rec["z_v_crop75_sync"], total_m)
            rec["z_t_rew"] = z_t_rew_list[i]
            rec["s_clean"] = detector.score(rec["z_t_clean"], rec["z_v_clean"], rec["z_b_clean"]).s_final
            rec["s_rew_txt"] = detector.score(rec["z_t_rew"], rec["z_v_clean"], 0.0).s_final
            rec["s_trunc_txt"] = detector.score(rec["z_t_trunc"], rec["z_v_clean"], 0.0).s_final
            rec["s_jpg50"] = detector.score(rec["z_t_clean"], rec["z_v_jpg50"], rec["z_b_jpg50"]).s_final
            rec["s_noise"] = detector.score(rec["z_t_clean"], rec["z_v_noise"], 0.0).s_final
            rec["s_crop75_raw"] = detector.score(rec["z_t_clean"], rec["z_v_crop75"], 0.0).s_final
            rec["s_crop75_sync"] = detector.score(rec["z_t_clean"], zv_crop_eq, 0.0).s_final

            rec["s_double_rew_jpg50"] = detector.score(rec["z_t_rew"], rec["z_v_jpg50"], 0.0).s_final
            rec["s_double_rew_noise"] = detector.score(rec["z_t_rew"], rec["z_v_noise"], 0.0).s_final
            rec["s_double_trunc_crop75_sync"] = detector.score(rec["z_t_trunc"], zv_crop_eq, 0.0).s_final

            rec["lin_clean"] = (rec["z_t_clean"] + rec["z_v_clean"]) / float(np.sqrt(2.0))
            rec["lin_double_rew_jpg50"] = (rec["z_t_rew"] + rec["z_v_jpg50"]) / float(np.sqrt(2.0))
            rec["lin_double_rew_noise"] = (rec["z_t_rew"] + rec["z_v_noise"]) / float(np.sqrt(2.0))
            rec["lin_double_trunc_crop75_sync"] = (rec["z_t_trunc"] + zv_crop_eq) / float(np.sqrt(2.0))

            rec["system"] = sys_name
            all_records_out.append(rec)

        c_recs = [r for r in recs if r["domain"] == "coco_nat"]
        q_recs = [r for r in recs if r["domain"] == "chartqa_sci"]
        ov_d = _summarize_d1(recs, detector, tau_sync)
        cn_d = _summarize_d1(c_recs, detector, tau_sync)
        cq_d = _summarize_d1(q_recs, detector, tau_sync)
        ov_d["clip_fid"] = clip_fid_by_sys[sys_name]["overall"]
        cn_d["clip_fid"] = clip_fid_by_sys[sys_name]["coco_nat"]
        cq_d["clip_fid"] = clip_fid_by_sys[sys_name]["chartqa_sci"]
        summary["systems"][sys_name] = {
            "overall": ov_d,
            "coco_nat": cn_d,
            "chartqa_sci": cq_d,
        }
        ov = summary["systems"][sys_name]["overall"]
        print(
            f"[D1] {sys_name:24s} | NumAcc={ov['num_acc']} FG_SSIM={ov['fg_ssim']:.4f} LPIPS={ov['lpips_alex']} "
            f"CLIPSim={ov['clip_img_sim']:.2f} | JPG50(V)={ov['vis_only_jpg50_rate']:.3f} "
            f"DblJ50={ov['double_rew_jpg50_rate']:.3f} DblN={ov['double_rew_noise_rate']:.3f} "
            f"DblTrC75={ov['double_trunc_crop75_sync_rate']:.3f} SpJ50={ov['splice_auroc_jpg50']:.4f}",
            flush=True,
        )

    summary["overall_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
    summary["total_elapsed_s"] = round(time.time() - t_all, 1)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out_dir / "records.jsonl", "w", encoding="utf-8") as f:
        for r in all_records_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n[Stage D1] Done in {summary['total_elapsed_s']}s | Saved to {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
