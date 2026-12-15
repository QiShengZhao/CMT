"""E2: Three-Stage Compute Cost & Latency Benchmark on RTX 5090D (N=100 paired samples,
3 repeated rounds after warmup, torch.cuda.synchronize()).

Measures:
  Stage 1 (Offline Training):
    - Mid-step feature cache extraction (extrapolated & timed on real Show-o2)
    - GradNorm MGDA CrossModalSelector training (30 epochs on 96 balanced samples)
  Stage 2 (Online Generation):
    - Text generation (bs=8, N=100 x 3 rounds) under BOTH equal-length cap (128 tokens)
      and natural length cap (220 tokens): no_wm, kgw_ltw, funi_d45
    - Visual generation (bs=8, N=100 x 3 rounds):
      no_wm, tree_ring, gaussian_shading, fixed_mid, cm_ltw_gain_only, cm_ltw_full
    - Peak VRAM (GB), mean/median/p95 ms per sample, GPU-hours per 1,000 pairs, overhead %
  Stage 3 (Post-Hoc Detection):
    - 15-step unconditional Euler ODE inversion (bs=12, N=100 x 3 rounds) + peak VRAM
    - Visual carrier scoring (N=100 x 3 rounds): tree_ring, gaussian_shading,
      fm_no_sync, fm_early_exit_dense (clean vs crop), fm_dense_15
    - Text scoring (KGW cached/uncached, Freq-Unigram) + CalibratedMaxStouffer decision
  - Full parameter accounting (trainable selector params + auxiliary buffers)
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader

from cmltw.attacks.image_attacks import center_or_random_crop
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.caching.schema import CachedFeatureDataset
from cmltw.detection import CalibratedMaxStoufferDetector, compute_text_z_score
from cmltw.selector.network import CrossModalSelector
from cmltw.training.trainer import SelectorTrainer
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector, VisualFMInjector
from cmltw.watermark.external_baselines import (
    embed_gaussian_shading,
    embed_tree_ring,
    score_gaussian_shading_z,
    score_tree_ring_z,
)
from eval_freq_unigram_long import build_freq_stratified_mask, build_numeric_token_mask, score_unigram
from run_e4_sync_ablation_200 import _eval_scale, _get_base_pattern, _hyp_count
from run_stage_b2_joint_eval import _sync_z_to_equiv_z
from run_unified_v3_200 import DENSE_GRID, build_leakfree_suite, generate_freq_unigram_batch


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _summarize_ms(vals_ms: list[float]) -> dict:
    arr = np.asarray(vals_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "std_ms": round(float(arr.std()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.quantile(arr, 0.95)), 3),
    }


def _sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-coco", type=int, default=50)
    ap.add_argument("--n-chartqa", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--batch-size-gen", type=int, default=8)
    ap.add_argument("--batch-size-inv", type=int, default=12)
    ap.add_argument("--out-dir", default="outputs/unified_v3_200/e2_cost")
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cp_path = out_dir / "e2_checkpoints.json"
    state = _load_json(cp_path) if cp_path.exists() else {"stage1": None, "text_gen": {}, "img_gen": {}, "stage3": {}}

    suite = build_leakfree_suite(n_coco=args.n_coco, n_chartqa=args.n_chartqa)
    n = len(suite)
    txt_prompts = [it["text_prompt"] for it in suite]
    img_prompts = [it["image_prompt"] for it in suite]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(open("configs/selector_mgda.yaml", "r", encoding="utf-8"))
    sc = cfg["selector"]

    selector = CrossModalSelector(
        text_input_dim=int(sc.get("text_input_dim", 13)),
        text_hidden_dim=int(sc.get("text_hidden_dim", 128)),
        vis_channels=int(sc.get("vis_channels", 32)),
        spatial_blur_kernel=int(sc.get("spatial_blur_kernel", 5)),
        spatial_blur_sigma=float(sc.get("spatial_blur_sigma", 1.2)),
        inference_temperature=float(sc.get("inference_temperature", 0.7)),
        use_gumbel_inference=bool(sc.get("use_gumbel_inference", True)),
    ).to(device)
    selector.load_state_dict(
        torch.load("outputs/checkpoints/show_o2_b1/selector.pt", map_location=device, weights_only=True)
    )
    selector.eval()
    selector_params = int(selector.count_parameters())

    # =========================================================================
    # Stage 1: Offline Training Benchmark (on real cached shards)
    # =========================================================================
    if state["stage1"] is None:
        cache_dir = Path("outputs/cache/show_o2_b1")
        ds = CachedFeatureDataset(str(cache_dir))
        base_samples = list(ds.samples)
        if len(base_samples) >= 48:
            half = len(base_samples) // 2
            extra = []
            for i in range(len(base_samples)):
                j = (i + half) % len(base_samples)
                extra.append({
                    "entropy": base_samples[i]["entropy"],
                    "v2t_attn": base_samples[i]["v2t_attn"],
                    "topk_probs": base_samples[i]["topk_probs"],
                    "topk_is_green": base_samples[i]["topk_is_green"],
                    "text_valid_mask": base_samples[i]["text_valid_mask"],
                    "text_len_ratio": base_samples[i]["text_len_ratio"],
                    "tolerance_prior": base_samples[j]["tolerance_prior"],
                    "prompt2grid_attn": base_samples[j]["prompt2grid_attn"],
                    "surrogate_snr": base_samples[j]["surrogate_snr"],
                })
            ds.samples = base_samples + extra
        loader = DataLoader(ds, batch_size=16, shuffle=True)

        sel_train = CrossModalSelector(
            text_input_dim=int(sc.get("text_input_dim", 13)),
            text_hidden_dim=int(sc.get("text_hidden_dim", 128)),
            vis_channels=int(sc.get("vis_channels", 32)),
            spatial_blur_kernel=int(sc.get("spatial_blur_kernel", 5)),
            spatial_blur_sigma=float(sc.get("spatial_blur_sigma", 1.2)),
            inference_temperature=float(sc.get("inference_temperature", 0.7)),
            use_gumbel_inference=bool(sc.get("use_gumbel_inference", True)),
        )
        trainer = SelectorTrainer(selector=sel_train, cfg=cfg, device=device)
        # Warmup 1 epoch then time 30 epochs cleanly
        tmp_ckpt = out_dir / "_tmp_selector_bench.pt"
        trainer.fit(loader, epochs=1, save_path=tmp_ckpt)
        torch.cuda.reset_peak_memory_stats(device)
        _sync_cuda()
        t0 = time.perf_counter()
        trainer.fit(loader, epochs=30, save_path=tmp_ckpt)
        _sync_cuda()
        train_s = time.perf_counter() - t0
        train_vram = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
        del sel_train, trainer
        gc.collect()
        torch.cuda.empty_cache()
        state["stage1"] = {
            "n_train_samples": len(ds),
            "epochs": 30,
            "mgda_train_s": round(train_s, 3),
            "mgda_gpu_hours": round(train_s / 3600.0, 5),
            "mgda_peak_vram_gb": round(train_vram, 3),
        }
        _dump_json(cp_path, state)
        print(f"[E2] Stage 1 MGDA 30 epochs done in {train_s:.2f}s (VRAM {train_vram:.2f} GB)", flush=True)

    # Load Show-o2-1.5B
    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)
    tok, vocab = adapter.tokenizer, adapter.vocab_size
    km = DualLayerKeyManager(master_key=b"cm-ltw-unified-v3-key")
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=3.5)
    vis_inj = VisualFMInjector(km, gamma_vis=0.25, orthogonal_channels=True, bind_channel_frac=0.375)

    cal_ids = _load_json(Path("outputs/unified_v3_600/calib_400_texts.json"))
    t_funi_cal = time.perf_counter()
    mask_cpu = build_freq_stratified_mask(cal_ids, vocab, seed=202612)
    num_mask_cpu = build_numeric_token_mask(tok, vocab)
    funi_mask_build_s = time.perf_counter() - t_funi_cal
    mask_gpu, num_gpu = mask_cpu.to(device), num_mask_cpu.to(device)
    state["stage1"]["funi_mask_calib_cpu_s"] = round(funi_mask_build_s, 3)

    # Time 12-sample offline visual midstep prior + text cache extraction on Show-o2 to estimate 48-sample cache cost
    if "cache_extract_48_s" not in state["stage1"]:
        _ = adapter.extract_visual_midstep_priors_batch(img_prompts[:6], mid_step=4)
        _sync_cuda()
        t_c0 = time.perf_counter()
        for idx in range(8):
            adapter.extract_cache_sample(txt_prompts[idx], img_prompts[idx], km, max_text_tokens=128, pad_to_len=96, skip_visual=True)
        adapter.extract_visual_midstep_priors_batch(img_prompts[:8], mid_step=4)
        _sync_cuda()
        c_8_s = time.perf_counter() - t_c0
        c_48_s = c_8_s * 6.0
        state["stage1"]["cache_extract_8_s"] = round(c_8_s, 2)
        state["stage1"]["cache_extract_48_est_s"] = round(c_48_s, 2)
        state["stage1"]["total_offline_est_s"] = round(c_48_s + state["stage1"]["mgda_train_s"], 2)
        state["stage1"]["total_offline_gpu_hours"] = round((c_48_s + state["stage1"]["mgda_train_s"]) / 3600.0, 5)
        _dump_json(cp_path, state)
        print(f"[E2] Stage 1 cache 48 est: {c_48_s:.1f}s (total offline {state['stage1']['total_offline_est_s']:.1f}s)", flush=True)

    # =========================================================================
    # Stage 2A: Text Generation Cost (Fixed cap=128 vs Natural cap=220)
    # =========================================================================
    for len_tag, max_tok in [("cap128", 128), ("natural220", 220)]:
        state["text_gen"].setdefault(len_tag, {})
        for t_sys in ("no_wm", "kgw_ltw", "funi_d45"):
            if t_sys in state["text_gen"][len_tag]:
                continue
            # Warmup 1 batch
            if t_sys == "funi_d45":
                _ = generate_freq_unigram_batch(adapter, txt_prompts[: args.batch_size_gen], max_tok, mask_gpu, num_gpu, delta=4.5, skip_numeric=True)
            else:
                _ = adapter.generate_text_batch_with_stats(
                    txt_prompts[: args.batch_size_gen], [max_tok] * args.batch_size_gen,
                    mode=("ltw_entropy" if t_sys == "kgw_ltw" else "no_wm"),
                    text_injector=(text_inj if t_sys == "kgw_ltw" else None),
                    ltw_entropy_thresh=0.14,
                )
            _sync_cuda()
            torch.cuda.reset_peak_memory_stats(device)
            per_sample_ms, per_tok_ms, round_totals_s, tok_counts = [], [], [], []
            for rnd in range(args.rounds):
                t_r0 = time.perf_counter()
                rnd_toks = 0
                for s in range(0, n, args.batch_size_gen):
                    e = min(n, s + args.batch_size_gen)
                    bs_cur = e - s
                    _sync_cuda()
                    tb0 = time.perf_counter()
                    if t_sys == "funi_d45":
                        res = generate_freq_unigram_batch(adapter, txt_prompts[s:e], max_tok, mask_gpu, num_gpu, delta=4.5, skip_numeric=True)
                        b_toks = sum(len(r[1]) for r in res)
                    else:
                        res = adapter.generate_text_batch_with_stats(
                            txt_prompts[s:e], [max_tok] * bs_cur,
                            mode=("ltw_entropy" if t_sys == "kgw_ltw" else "no_wm"),
                            text_injector=(text_inj if t_sys == "kgw_ltw" else None),
                            ltw_entropy_thresh=0.14,
                        )
                        b_toks = sum(len(r[1]) for r in res)
                    _sync_cuda()
                    dt_ms = (time.perf_counter() - tb0) * 1000.0
                    per_sample_ms.append(dt_ms / float(bs_cur))
                    per_tok_ms.append(dt_ms / max(float(b_toks), 1.0))
                    rnd_toks += b_toks
                round_totals_s.append(time.perf_counter() - t_r0)
                tok_counts.append(rnd_toks / float(n))

            vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
            mean_s_per_sample = float(np.mean(round_totals_s)) / float(n)
            state["text_gen"][len_tag][t_sys] = {
                "mean_tokens": round(float(np.mean(tok_counts)), 2),
                "peak_vram_gb": round(vram_gb, 3),
                "round_totals_s": [round(x, 2) for x in round_totals_s],
                "per_sample": _summarize_ms(per_sample_ms),
                "per_token": _summarize_ms(per_tok_ms),
                "gpu_hours_per_1000": round(mean_s_per_sample * 1000.0 / 3600.0, 4),
            }
            _dump_json(cp_path, state)
            print(
                f"[E2] Text {len_tag:10s} {t_sys:10s} | mean={state['text_gen'][len_tag][t_sys]['per_sample']['mean_ms']:.1f}ms "
                f"p95={state['text_gen'][len_tag][t_sys]['per_sample']['p95_ms']:.1f}ms "
                f"toks={state['text_gen'][len_tag][t_sys]['mean_tokens']:.1f} vram={vram_gb:.2f}GB",
                flush=True,
            )

    # =========================================================================
    # Stage 2B: Visual Generation Cost (N=100 x 3 rounds, bs=8)
    # =========================================================================
    texts_v3 = _load_json(Path("outputs/unified_v3_200/texts.json"))
    gen_meta_v3 = _load_json(Path("outputs/unified_v3_200/gen_meta.json"))
    gain_ref = float(gen_meta_v3["no_wm"]["ref_var_median"])
    prec_nowm = [x["txt"] for x in texts_v3["no_wm"][:n]]
    prec_funi = [x["txt"] for x in texts_v3["funi_d45"][:n]]
    r_funi = [x["r_text_eff"] for x in texts_v3["funi_d45"][:n]]

    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    fixed_z0 = torch.randn((n, adapter.image_latent_dim, h_lat, w_lat), generator=torch.Generator(device="cpu").manual_seed(2026), dtype=torch.float32)

    img_systems = [
        ("no_wm", "no_wm", "none", None, False),
        ("tree_ring", "no_wm", "tree_ring", None, False),
        ("gaussian_shading", "no_wm", "gaussian_shading", None, False),
        ("fixed_mid", "static_mid_velocity", "none", None, False),
        ("cm_ltw_gain_only", "mid_velocity", "uniform", gain_ref, False),
        ("cm_ltw_full", "mid_velocity", "learned", gain_ref, True),
    ]
    sample_nowm_imgs = []
    for sys_name, wm_mode, ab_mode, g_ref, use_sel in img_systems:
        if sys_name in state["img_gen"]:
            continue
        # Warmup 1 batch
        z_warm = fixed_z0[: args.batch_size_gen]
        if ab_mode == "tree_ring":
            z_warm = embed_tree_ring(z_warm)
        elif ab_mode == "gaussian_shading":
            z_warm = embed_gaussian_shading(z_warm)
        _ = adapter.generate_image_batch_selective(
            image_prompts=img_prompts[: args.batch_size_gen],
            preceding_texts=(prec_funi if wm_mode != "no_wm" else prec_nowm)[: args.batch_size_gen],
            wm_mode=wm_mode, vis_injector=(vis_inj if wm_mode != "no_wm" else None), key_manager=km,
            selector=(selector if use_sel else None), init_noise=z_warm,
            mid_start_step=4, mid_end_step=14, preserve_energy=(wm_mode == "mid_velocity"),
            r_text_values=r_funi[: args.batch_size_gen], spatial_contrast_gamma=1.5,
            exact_rms=(wm_mode == "mid_velocity"), invertibility_weight=(wm_mode == "mid_velocity"),
            adaptive_gain_ref=g_ref, gain_min=0.82, gain_max=1.30, p_v_floor=0.70, norm_mode="l1",
            spatial_ablation_mode=(ab_mode if wm_mode == "mid_velocity" else "learned"),
        )
        _sync_cuda()
        torch.cuda.reset_peak_memory_stats(device)
        per_sample_ms, round_totals_s = [], []
        for rnd in range(args.rounds):
            t_r0 = time.perf_counter()
            for s in range(0, n, args.batch_size_gen):
                e = min(n, s + args.batch_size_gen)
                bs_cur = e - s
                _sync_cuda()
                tb0 = time.perf_counter()
                z_in = fixed_z0[s:e]
                if ab_mode == "tree_ring":
                    z_in = embed_tree_ring(z_in)
                elif ab_mode == "gaussian_shading":
                    z_in = embed_gaussian_shading(z_in)
                res = adapter.generate_image_batch_selective(
                    image_prompts=img_prompts[s:e],
                    preceding_texts=(prec_funi if wm_mode != "no_wm" else prec_nowm)[s:e],
                    wm_mode=wm_mode, vis_injector=(vis_inj if wm_mode != "no_wm" else None), key_manager=km,
                    selector=(selector if use_sel else None), init_noise=z_in,
                    mid_start_step=4, mid_end_step=14, preserve_energy=(wm_mode == "mid_velocity"),
                    r_text_values=r_funi[s:e], spatial_contrast_gamma=1.5,
                    exact_rms=(wm_mode == "mid_velocity"), invertibility_weight=(wm_mode == "mid_velocity"),
                    adaptive_gain_ref=g_ref, gain_min=0.82, gain_max=1.30, p_v_floor=0.70, norm_mode="l1",
                    spatial_ablation_mode=(ab_mode if wm_mode == "mid_velocity" else "learned"),
                )
                _sync_cuda()
                per_sample_ms.append((time.perf_counter() - tb0) * 1000.0 / float(bs_cur))
                if sys_name == "no_wm" and rnd == 0:
                    sample_nowm_imgs.extend([r["image"] for r in res])
            round_totals_s.append(time.perf_counter() - t_r0)
            torch.cuda.empty_cache()

        vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
        mean_s_per_sample = float(np.mean(round_totals_s)) / float(n)
        state["img_gen"][sys_name] = {
            "peak_vram_gb": round(vram_gb, 3),
            "round_totals_s": [round(x, 2) for x in round_totals_s],
            "per_sample": _summarize_ms(per_sample_ms),
            "gpu_hours_per_1000": round(mean_s_per_sample * 1000.0 / 3600.0, 4),
        }
        _dump_json(cp_path, state)
        print(
            f"[E2] Image {sys_name:18s} | mean={state['img_gen'][sys_name]['per_sample']['mean_ms']:.1f}ms "
            f"p95={state['img_gen'][sys_name]['per_sample']['p95_ms']:.1f}ms vram={vram_gb:.2f}GB",
            flush=True,
        )

    # =========================================================================
    # Stage 3: Post-hoc Detection Cost (Inversion + Sync/Scoring + Text + Joint)
    # =========================================================================
    if not sample_nowm_imgs:
        sample_nowm_imgs = [Image.open(Path("outputs/unified_v3_200/images/no_wm") / f"{it['sample_id']}.png").convert("RGB") for it in suite]

    if "inversion" not in state["stage3"]:
        _ = adapter.invert_image_batch(sample_nowm_imgs[: args.batch_size_inv], img_prompts[: args.batch_size_inv], steps=15)
        _sync_cuda()
        torch.cuda.reset_peak_memory_stats(device)
        per_sample_ms, round_totals_s = [], []
        last_lats = []
        for rnd in range(args.rounds):
            t_r0 = time.perf_counter()
            for s in range(0, n, args.batch_size_inv):
                e = min(n, s + args.batch_size_inv)
                bs_cur = e - s
                _sync_cuda()
                tb0 = time.perf_counter()
                z0_rec = adapter.invert_image_batch(sample_nowm_imgs[s:e], img_prompts[s:e], steps=15)
                _sync_cuda()
                per_sample_ms.append((time.perf_counter() - tb0) * 1000.0 / float(bs_cur))
                if rnd == 0:
                    last_lats.append(z0_rec.cpu())
            round_totals_s.append(time.perf_counter() - t_r0)
            torch.cuda.empty_cache()
        vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
        state["stage3"]["inversion"] = {
            "peak_vram_gb": round(vram_gb, 3),
            "round_totals_s": [round(x, 2) for x in round_totals_s],
            "per_sample": _summarize_ms(per_sample_ms),
            "gpu_hours_per_1000": round((float(np.mean(round_totals_s)) / float(n)) * 1000.0 / 3600.0, 4),
        }
        _dump_json(cp_path, state)
        lat_bank = torch.cat(last_lats, dim=0).float().to(device)
    else:
        lat_bank = torch.load("outputs/unified_v3_200/e3_bitwise/latents/no_wm__clean.pt", map_location="cpu")[:n].float().to(device)

    # Load real watermarked clean & crop75 latents for realistic early-exit vs cropped timings
    lat_clean_wm = torch.load("outputs/unified_v3_200/e3_bitwise/latents/bitwise_adap__clean.pt", map_location="cpu")[:n].float().to(device)
    lat_crop75_wm = torch.load("outputs/attack_sweep/latents/adaptive_v2__crop75.pt", map_location="cpu")[:n].float().to(device)
    pat_clean = _get_base_pattern(DualLayerKeyManager(master_key=b"cm-ltw-e3-bitwise-key"), device=device)
    pat_crop = _get_base_pattern(DualLayerKeyManager(master_key=b"cm-ltw-attack-sweep-key"), device=device)
    dense_scales = tuple(round(float(a), 2) for a in np.arange(1.0, 0.299, -0.05))
    m_dense = sum(_hyp_count(a) for a in dense_scales)

    def _bench_100_x_3(fn_idx):
        for wi in range(10):
            fn_idx(wi)
        _sync_cuda()
        ms_list = []
        for _ in range(args.rounds):
            for i in range(n):
                _sync_cuda()
                t0 = time.perf_counter()
                fn_idx(i)
                _sync_cuda()
                ms_list.append((time.perf_counter() - t0) * 1000.0)
        return _summarize_ms(ms_list)

    if "scorers" not in state["stage3"]:
        def _run_early_exit(x, pat):
            z1, _ = _eval_scale(x, pat, 1.0)
            if z1 >= 3.50:
                return _sync_z_to_equiv_z(z1, m_dense)
            bz = z1
            for a in dense_scales[1:]:
                z, _ = _eval_scale(x, pat, a)
                if z > bz:
                    bz = z
            return _sync_z_to_equiv_z(bz, m_dense)

        def _run_dense(x, pat):
            bz = -1e9
            for a in dense_scales:
                z, _ = _eval_scale(x, pat, a)
                if z > bz:
                    bz = z
            return _sync_z_to_equiv_z(bz, m_dense)

        det = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
        funi_ids_100 = [x["txt_ids"] for x in texts_v3["funi_d45"][:n]]
        kgw_ids_100 = [x["txt_ids"] for x in texts_v3["kgw_ltw"][:n]]

        scorers = {
            "tree_ring_fft": _bench_100_x_3(lambda i: score_tree_ring_z(lat_bank[i : i + 1])),
            "gaussian_shading": _bench_100_x_3(lambda i: score_gaussian_shading_z(lat_bank[i : i + 1])),
            "fm_no_sync": _bench_100_x_3(lambda i: _eval_scale(lat_clean_wm[i : i + 1, :10], pat_clean, 1.0)),
            "fm_early_exit_clean": _bench_100_x_3(lambda i: _run_early_exit(lat_clean_wm[i : i + 1, :10], pat_clean)),
            "fm_early_exit_crop75": _bench_100_x_3(lambda i: _run_early_exit(lat_crop75_wm[i : i + 1, :10], pat_crop)),
            "fm_dense_15": _bench_100_x_3(lambda i: _run_dense(lat_crop75_wm[i : i + 1, :10], pat_crop)),
            "funi_text_score": _bench_100_x_3(lambda i: score_unigram(funi_ids_100[i], mask_cpu)),
            "max_stouffer_decision": _bench_100_x_3(lambda i: det.score(3.5, 12.0, 8.0)),
        }
        # KGW uncached text detection on 30 samples (representative latency since uncached randperm per token is slow)
        t_k0 = time.perf_counter()
        for i in range(30):
            compute_text_z_score(kgw_ids_100[i], km, vocab, 0.25)
        kgw_mean_ms = (time.perf_counter() - t_k0) * 1000.0 / 30.0
        scorers["kgw_text_uncached_ms"] = round(kgw_mean_ms, 2)
        state["stage3"]["scorers"] = scorers
        _dump_json(cp_path, state)

    # =========================================================================
    # Build Summary Efficiency Table
    # =========================================================================
    # End-to-end pairs: natural220 text (or cap128) + image generation
    nowm_txt_ms = state["text_gen"]["natural220"]["no_wm"]["per_sample"]["mean_ms"]
    nowm_txt_cap128_ms = state["text_gen"]["cap128"]["no_wm"]["per_sample"]["mean_ms"]
    nowm_img_ms = state["img_gen"]["no_wm"]["per_sample"]["mean_ms"]
    nowm_pair_nat_ms = nowm_txt_ms + nowm_img_ms
    nowm_pair_128_ms = nowm_txt_cap128_ms + nowm_img_ms
    inv_ms = state["stage3"]["inversion"]["per_sample"]["mean_ms"]
    sc_s = state["stage3"]["scorers"]

    systems_table = {}
    specs = [
        ("no_wm", "no_wm", "no_wm", 0, "0", None),
        ("kgw_fixed", "kgw_ltw", "fixed_mid", 0, "0", "fm_no_sync"),
        ("tree_ring", "no_wm", "tree_ring", 0, "0", "tree_ring_fft"),
        ("gaussian_shading", "no_wm", "gaussian_shading", 0, "0", "gaussian_shading"),
        ("funi_fixed", "funi_d45", "fixed_mid", 0, "151,669 bool (~19 KB)", "fm_early_exit_clean"),
        ("cm_ltw_gain_only", "funi_d45", "cm_ltw_gain_only", 0, "1 scalar + 19 KB mask", "fm_early_exit_clean"),
        ("cm_ltw_full", "funi_d45", "cm_ltw_full", selector_params, f"{selector_params:,} selector + 19 KB mask", "fm_early_exit_clean"),
    ]
    for s_key, t_k, i_k, n_params, aux_desc, vis_sc_k in specs:
        t_nat = state["text_gen"]["natural220"][t_k]["per_sample"]["mean_ms"]
        t_128 = state["text_gen"]["cap128"][t_k]["per_sample"]["mean_ms"]
        i_ms = state["img_gen"][i_k]["per_sample"]["mean_ms"]
        i_vram = state["img_gen"][i_k]["peak_vram_gb"]

        pair_nat_ms = t_nat + i_ms
        pair_128_ms = t_128 + i_ms

        # Detection cost
        if s_key == "no_wm":
            det_ms = 0.0
        else:
            vis_det = inv_ms + sc_s[vis_sc_k]["mean_ms"]
            txt_det = (sc_s["kgw_text_uncached_ms"] if t_k == "kgw_ltw" else (sc_s["funi_text_score"]["mean_ms"] if t_k == "funi_d45" else 0.0))
            det_ms = vis_det + txt_det + sc_s["max_stouffer_decision"]["mean_ms"]

        systems_table[s_key] = {
            "trainable_params": n_params,
            "aux_note": aux_desc,
            "train_gpu_hours": state["stage1"]["total_offline_gpu_hours"] if s_key == "cm_ltw_full" else 0.0,
            "gen_img_ms": round(i_ms, 1),
            "gen_img_overhead_pct": round((i_ms - nowm_img_ms) / nowm_img_ms * 100.0, 2),
            "gen_txt_cap128_ms": round(t_128, 1),
            "gen_txt_cap128_overhead_pct": round((t_128 - nowm_txt_cap128_ms) / nowm_txt_cap128_ms * 100.0, 2),
            "gen_pair_cap128_ms": round(pair_128_ms, 1),
            "gen_pair_cap128_overhead_pct": round((pair_128_ms - nowm_pair_128_ms) / nowm_pair_128_ms * 100.0, 2),
            "gen_pair_natural_ms": round(pair_nat_ms, 1),
            "gen_pair_natural_overhead_pct": round((pair_nat_ms - nowm_pair_nat_ms) / nowm_pair_nat_ms * 100.0, 2),
            "gen_gpu_hours_per_1000_cap128": round(pair_128_ms / 3600.0, 4),
            "gen_gpu_hours_per_1000_natural": round(pair_nat_ms / 3600.0, 4),
            "peak_vram_gen_gb": i_vram,
            "detect_ms_per_pair": round(det_ms, 1),
            "detect_gpu_hours_per_1000": round(det_ms / 3600.0, 4),
        }

    summary = {
        "n_samples_per_round": n,
        "rounds": args.rounds,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": "bfloat16",
        "selector_trainable_params": selector_params,
        "stage1_offline": state["stage1"],
        "stage2_text_gen": state["text_gen"],
        "stage2_img_gen": state["img_gen"],
        "stage3_detection": state["stage3"],
        "efficiency_table": systems_table,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    _dump_json(Path("outputs/unified_v3_200/e2_cost_benchmark_summary.json"), summary)
    _dump_json(Path("docs/results/e2_cost_benchmark_summary.json"), summary)
    print(f"[E2] ALL DONE in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
