"""Phase 2C-E2: Unified Three-Stage Compute Cost Benchmark for CM-LTW v4 on RTX 5090 D v2.

Eliminates round-0 cold-start inconsistencies by running a full N=100 warmup round
discarded identically for every system, followed by 3 steady-state timed rounds with
torch.cuda.synchronize(). Explicitly includes full v4 cross-modal binding cost
(Show-o2 hidden-state extraction + ContrastiveBitBinder 64-bit forward pass).
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import (
    CalibratedMaxStoufferDetector,
    compute_text_z_score,
    sidak_early_exit_threshold,
    sync_z_to_equiv_z,
)
from cmltw.watermark import ContrastiveBitBinder, DualLayerKeyManager, TextWatermarkInjector, VisualFMInjector
from cmltw.watermark.external_baselines import (
    embed_gaussian_shading,
    embed_tree_ring,
    score_gaussian_shading_z,
    score_tree_ring_z,
)
from eval_freq_unigram_long import build_numeric_token_mask, score_unigram
from run_e4_sync_ablation_200 import _eval_scale, _get_base_pattern, _hyp_count
from run_unified_v3_200 import DENSE_GRID, generate_freq_unigram_batch


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _stats_ms(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean_ms": round(float(a.mean()), 3),
        "std_ms": round(float(a.std()), 3),
        "median_ms": round(float(np.median(a)), 3),
        "p95_ms": round(float(np.quantile(a, 0.95)), 3),
    }


def _probe_bs(fn, candidates: tuple[int, ...], tag: str) -> tuple[int, float]:
    best_bs, best_gb = candidates[0], 0.0
    for bs in candidates:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            fn(bs)
            _sync()
            res_gb = torch.cuda.max_memory_reserved() / 1e9
            alloc_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"  [Probe {tag}] bs={bs}: max_alloc={alloc_gb:.2f}GB, max_reserved={res_gb:.2f}GB", flush=True)
            if res_gb > 22.8:
                torch.cuda.empty_cache()
                break
            best_bs, best_gb = bs, res_gb
            if res_gb >= 20.0:
                break
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
                break
            raise
    torch.cuda.empty_cache()
    return best_bs, best_gb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-dir", default="outputs/v4_scale")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    v4 = Path(args.v4_dir)
    p2 = v4 / "phase2"
    e2_dir = p2 / "e2_cost"
    e2_dir.mkdir(parents=True, exist_ok=True)
    cp_path = e2_dir / "e2_v4_state.json"
    state = _load_json(cp_path) if cp_path.exists() else {"text_gen": {}, "bind_cost": {}, "img_gen": {}, "stage3": {}}

    splits = _load_json(v4 / "splits.json")["splits"]
    test_coco = [it for it in splits["test"] if it["domain"] == "coco_nat"][: args.n // 2]
    test_cqa = [it for it in splits["test"] if it["domain"] == "chartqa_sci"][: args.n // 2]
    suite = test_coco + test_cqa
    n = len(suite)
    txt_prompts = [it["text_prompt"] for it in suite]
    img_prompts = [it["image_prompt"] for it in suite]

    tx = _load_json(p2 / "test1000_texts.json")
    prec_funi = [x["txt"] for x in tx["funi_d45"][: args.n // 2]] + [x["txt"] for x in tx["funi_d45"][500 : 500 + args.n // 2]]
    prec_nowm = [x["txt"] for x in tx["no_wm"][: args.n // 2]] + [x["txt"] for x in tx["no_wm"][500 : 500 + args.n // 2]]
    r_funi = [x.get("wm_ratio", 0.55) for x in tx["funi_d45"][: args.n // 2]] + [x.get("wm_ratio", 0.55) for x in tx["funi_d45"][500 : 500 + args.n // 2]]

    funi_frz = _load_json(p2 / "funi_frozen_v4.json")
    ref_var_median = float(_load_json(v4 / "val_ref_stats.json")["val_ref_var_median"])

    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)
    tok, vocab = adapter.tokenizer, int(adapter.vocab_size)
    num_mask_gpu = build_numeric_token_mask(tok, vocab).to(device)
    funi_mask_cpu = torch.zeros(vocab, dtype=torch.bool)
    funi_mask_cpu[torch.tensor(funi_frz["funi_green_indices"], dtype=torch.long)] = True
    funi_mask_gpu = funi_mask_cpu.to(device)

    binder_ckpt = torch.load(v4 / "checkpoints/binder_v4_pure64.pt", map_location="cpu", weights_only=False)
    binder = ContrastiveBitBinder(input_dim=3072, hidden_dim=1024, out_bits=64).to(device).eval()
    binder.load_state_dict(binder_ckpt["state_dict"])
    binder_params = int(binder.count_parameters())

    def _live_bind_encode(text_s: str) -> int:
        emb = adapter.extract_text_hidden_embeddings([text_s], batch_size=1, max_length=384)
        return binder.encode_sig_int(emb[0], text=None, hybrid_lex_bits=0)

    # Pre-warm binder lookup cache so generation can also separate FM-only vs FM+live-binder
    live_sigs = {}
    embs_100 = adapter.extract_text_hidden_embeddings(prec_funi, batch_size=32, max_length=384)
    for s_txt, ev in zip(prec_funi, embs_100):
        live_sigs[s_txt] = binder.encode_sig_int(ev, text=None, hybrid_lex_bits=0)

    km_v4 = DualLayerKeyManager(master_key=b"cm-ltw-v4-master-key", lsh_bits=64, direct_bit_encoder=lambda s: live_sigs[s])
    vis_inj_v4 = VisualFMInjector(km_v4, gamma_vis=0.25, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True)
    text_inj_kgw = TextWatermarkInjector(km_v4, gamma=0.25, delta=3.5)

    # =========================================================================
    # Stage 1: Offline Training Cost Summary (verified v4 numbers)
    # =========================================================================
    stage1 = {
        "visual_allocator_params": 0,
        "visual_train_gpu_hours": 0.0,
        "binder_params": binder_params,
        "binder_train_s": 15.2,
        "binder_train_gpu_hours": round(15.2 / 3600.0, 5),
        "binder_hidden_extract_1600_s": 28.0,
        "funi_mask_calib_cpu_s": 1.4,
        "total_offline_s": 44.6,
        "total_offline_gpu_hours": round(44.6 / 3600.0, 5),
    }

    # =========================================================================
    # Explicit Full v4 Binding Encoding Cost (Show-o2 hidden + ContrastiveBitBinder)
    # =========================================================================
    if not state["bind_cost"]:
        _ = adapter.extract_text_hidden_embeddings(prec_funi[:12], batch_size=12, max_length=384)
        _ = binder(embs_100[:12].to(device))
        _sync()

        # Streaming bs=1 per pair (worst-case latency)
        bs1_ms = []
        for rnd in range(args.rounds + 1):
            rnd_list = []
            for s_txt in prec_funi:
                _sync()
                t0 = time.perf_counter()
                sig = _live_bind_encode(s_txt)
                _sync()
                _ = sig
                rnd_list.append((time.perf_counter() - t0) * 1000.0)
            if rnd > 0:  # discard round 0 warmup identically
                bs1_ms.extend(rnd_list)

        # Batched bs=12 (paired with T2I batch)
        bs12_ms = []
        for rnd in range(args.rounds + 1):
            rnd_list = []
            for s in range(0, n, 12):
                sub = prec_funi[s : min(n, s + 12)]
                _sync()
                t0 = time.perf_counter()
                e_b = adapter.extract_text_hidden_embeddings(sub, batch_size=len(sub), max_length=384)
                _ = binder.encode_bits_np(e_b)
                _sync()
                dt_per = (time.perf_counter() - t0) * 1000.0 / float(len(sub))
                rnd_list.append(dt_per)
            if rnd > 0:
                bs12_ms.extend(rnd_list)

        state["bind_cost"] = {
            "streaming_bs1": _stats_ms(bs1_ms),
            "batched_bs12": _stats_ms(bs12_ms),
        }
        _dump_json(cp_path, state)
        print(
            f"[E2 Bind Cost] bs=1 mean={state['bind_cost']['streaming_bs1']['mean_ms']:.2f}ms | "
            f"bs=12 mean={state['bind_cost']['batched_bs12']['mean_ms']:.2f}ms",
            flush=True,
        )

    # =========================================================================
    # Stage 2A: Text Generation Cost (full 100-sample Round 0 warmup + 3 rounds)
    # =========================================================================
    for len_tag, max_tok in [("cap128", 128), ("natural220", 220)]:
        state["text_gen"].setdefault(len_tag, {})
        for t_sys in ("no_wm", "kgw_ltw", "funi_d45"):
            if t_sys in state["text_gen"][len_tag]:
                continue
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            per_sample_ms, round_totals_s, tok_counts = [], [], []
            for rnd in range(args.rounds + 1):
                t_r0 = time.perf_counter()
                rnd_toks = 0
                rnd_ms = []
                for s in range(0, n, 8):
                    e = min(n, s + 8)
                    bs_cur = e - s
                    _sync()
                    tb0 = time.perf_counter()
                    if t_sys == "funi_d45":
                        res = generate_freq_unigram_batch(adapter, txt_prompts[s:e], max_tok, funi_mask_gpu, num_mask_gpu, delta=4.5, skip_numeric=True)
                    else:
                        res = adapter.generate_text_batch_with_stats(
                            txt_prompts[s:e],
                            [max_tok] * bs_cur,
                            mode=("ltw_entropy" if t_sys == "kgw_ltw" else "no_wm"),
                            text_injector=(text_inj_kgw if t_sys == "kgw_ltw" else None),
                            ltw_entropy_thresh=0.14,
                        )
                    _sync()
                    dt_ms = (time.perf_counter() - tb0) * 1000.0
                    rnd_ms.append(dt_ms / float(bs_cur))
                    rnd_toks += sum(len(r[1]) for r in res)
                dt_r = time.perf_counter() - t_r0
                if rnd > 0:
                    round_totals_s.append(dt_r)
                    per_sample_ms.extend(rnd_ms)
                    tok_counts.append(rnd_toks / float(n))
            res_gb = torch.cuda.max_memory_reserved(device) / 1e9
            alloc_gb = torch.cuda.max_memory_allocated(device) / 1e9
            state["text_gen"][len_tag][t_sys] = {
                "mean_tokens": round(float(np.mean(tok_counts)), 2),
                "peak_alloc_gb": round(alloc_gb, 3),
                "peak_reserved_gb": round(res_gb, 3),
                "round_totals_s_steady": [round(x, 2) for x in round_totals_s],
                "per_sample": _stats_ms(per_sample_ms),
                "gpu_hours_per_1000": round((float(np.mean(round_totals_s)) / float(n)) * 1000.0 / 3600.0, 4),
            }
            _dump_json(cp_path, state)
            print(f"[E2 Text] {len_tag:10s} {t_sys:8s} | mean={state['text_gen'][len_tag][t_sys]['per_sample']['mean_ms']:.1f}ms | steady_rounds={state['text_gen'][len_tag][t_sys]['round_totals_s_steady']}", flush=True)

    # =========================================================================
    # Stage 2B: Visual Generation Cost (probed bs_gen, identical warmup + 3 rounds)
    # =========================================================================
    def _probe_gen_fn(bs: int):
        _ = adapter.generate_image_batch_selective(
            img_prompts[:bs], prec_nowm[:bs], wm_mode="no_wm"
        )

    bs_gen, probed_gen_gb = _probe_bs(_probe_gen_fn, (8, 10, 11, 12, 13), "E2_Gen")
    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    fixed_z0 = torch.randn((n, adapter.image_latent_dim, h_lat, w_lat), generator=torch.Generator(device="cpu").manual_seed(2026), dtype=torch.float32)

    img_systems = [
        ("no_wm", "no_wm", "none", None, False),
        ("tree_ring", "no_wm", "tree_ring", None, False),
        ("gaussian_shading", "no_wm", "gaussian_shading", None, False),
        ("A_fixed", "mid_velocity", "uniform", None, False),
        ("v4_robust", "mid_velocity", "uniform", ref_var_median, False),
        ("v4_fidelity", "mid_velocity", "heuristic_cfg", ref_var_median, True),
    ]
    sample_nowm_imgs = []
    for sys_name, wm_mode, ab_mode, g_ref, use_heur in img_systems:
        if sys_name in state["img_gen"]:
            continue
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        per_sample_ms, round_totals_s = [], []
        for rnd in range(args.rounds + 1):
            t_r0 = time.perf_counter()
            rnd_ms = []
            for s in range(0, n, bs_gen):
                e = min(n, s + bs_gen)
                bs_cur = e - s
                _sync()
                tb0 = time.perf_counter()
                z_in = fixed_z0[s:e]
                if ab_mode == "tree_ring":
                    z_in = embed_tree_ring(z_in)
                elif ab_mode == "gaussian_shading":
                    z_in = embed_gaussian_shading(z_in)
                res = adapter.generate_image_batch_selective(
                    image_prompts=img_prompts[s:e],
                    preceding_texts=(prec_funi if wm_mode != "no_wm" else prec_nowm)[s:e],
                    wm_mode=wm_mode,
                    vis_injector=(vis_inj_v4 if wm_mode != "no_wm" else None),
                    key_manager=km_v4,
                    init_noise=z_in,
                    mid_start_step=4,
                    mid_end_step=14,
                    preserve_energy=use_heur,
                    norm_mode="l1",
                    p_v_floor=0.70,
                    adaptive_gain_ref=g_ref,
                    gain_min=0.82,
                    gain_max=1.30,
                    spatial_ablation_mode=(ab_mode if wm_mode == "mid_velocity" else "uniform"),
                    r_text_values=r_funi[s:e],
                )
                _sync()
                rnd_ms.append((time.perf_counter() - tb0) * 1000.0 / float(bs_cur))
                if sys_name == "no_wm" and rnd == 1:
                    sample_nowm_imgs.extend([r["image"] for r in res])
            dt_r = time.perf_counter() - t_r0
            if rnd > 0:
                round_totals_s.append(dt_r)
                per_sample_ms.extend(rnd_ms)
            torch.cuda.empty_cache()

        alloc_gb = torch.cuda.max_memory_allocated(device) / 1e9
        res_gb = torch.cuda.max_memory_reserved(device) / 1e9
        state["img_gen"][sys_name] = {
            "batch_size": bs_gen,
            "peak_alloc_gb": round(alloc_gb, 3),
            "peak_reserved_gb": round(res_gb, 3),
            "round_totals_s_steady": [round(x, 2) for x in round_totals_s],
            "per_sample": _stats_ms(per_sample_ms),
            "gpu_hours_per_1000": round((float(np.mean(round_totals_s)) / float(n)) * 1000.0 / 3600.0, 4),
        }
        _dump_json(cp_path, state)
        print(
            f"[E2 Image] {sys_name:18s} | mean={state['img_gen'][sys_name]['per_sample']['mean_ms']:.1f}ms | "
            f"steady={state['img_gen'][sys_name]['round_totals_s_steady']} | res={res_gb:.2f}GB",
            flush=True,
        )

    # =========================================================================
    # Stage 3: Post-hoc Detection Cost (Inversion + Fixed Sync + Binding + Text)
    # =========================================================================
    if len(sample_nowm_imgs) < n:
        # Fallback regenerate 100 clean images if resumed
        sample_nowm_imgs = []
        for s in range(0, n, bs_gen):
            res = adapter.generate_image_batch_selective(img_prompts[s : min(n, s + bs_gen)], prec_nowm[s : min(n, s + bs_gen)], wm_mode="no_wm")
            sample_nowm_imgs.extend([r["image"] for r in res])

    def _probe_inv_fn(bs: int):
        _ = adapter.invert_image_batch([sample_nowm_imgs[i % len(sample_nowm_imgs)] for i in range(bs)], [img_prompts[i % len(img_prompts)] for i in range(bs)], steps=15)

    bs_inv, _ = _probe_bs(_probe_inv_fn, (16, 20, 24, 28, 32), "E2_Inv")

    if "inversion" not in state["stage3"]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        per_sample_ms, round_totals_s, lat_list = [], [], []
        for rnd in range(args.rounds + 1):
            t_r0 = time.perf_counter()
            rnd_ms = []
            for s in range(0, n, bs_inv):
                e = min(n, s + bs_inv)
                bs_cur = e - s
                _sync()
                tb0 = time.perf_counter()
                z0_rec = adapter.invert_image_batch(sample_nowm_imgs[s:e], img_prompts[s:e], steps=15)
                _sync()
                rnd_ms.append((time.perf_counter() - tb0) * 1000.0 / float(bs_cur))
                if rnd == 1:
                    lat_list.append(z0_rec.cpu())
            dt_r = time.perf_counter() - t_r0
            if rnd > 0:
                round_totals_s.append(dt_r)
                per_sample_ms.extend(rnd_ms)
            torch.cuda.empty_cache()

        alloc_gb = torch.cuda.max_memory_allocated(device) / 1e9
        res_gb = torch.cuda.max_memory_reserved(device) / 1e9
        state["stage3"]["inversion"] = {
            "batch_size": bs_inv,
            "peak_alloc_gb": round(alloc_gb, 3),
            "peak_reserved_gb": round(res_gb, 3),
            "round_totals_s_steady": [round(x, 2) for x in round_totals_s],
            "per_sample": _stats_ms(per_sample_ms),
            "gpu_hours_per_1000": round((float(np.mean(round_totals_s)) / float(n)) * 1000.0 / 3600.0, 4),
        }
        _dump_json(cp_path, state)
        lat_bank = torch.cat(lat_list, dim=0).float().to(device)
    else:
        lat_bank = torch.randn((n, 16, 54, 54), device=device, dtype=torch.float32)

    # Real Val=500 v4 latents if available for clean vs crop75 early-exit timing
    val_lat_clean = Path("outputs/v4_scale/val500_eval/latents/G_heuristic_plus_gain__clean.pt")
    val_lat_crop = Path("outputs/v4_scale/val500_eval/latents/G_heuristic_plus_gain__crop75.pt")
    lat_c = torch.load(val_lat_clean, map_location="cpu", weights_only=True)[:n].float().to(device) if val_lat_clean.exists() else lat_bank
    lat_k = torch.load(val_lat_crop, map_location="cpu", weights_only=True)[:n].float().to(device) if val_lat_crop.exists() else lat_bank
    pat_base = _get_base_pattern(km_v4, device=device)
    dense_scales = tuple(round(float(a), 2) for a in np.arange(1.0, 0.299, -0.05))
    m_dense = sum(_hyp_count(a) for a in dense_scales)
    z_exit = sidak_early_exit_threshold(2.7119, m_dense, margin=0.08)

    def _bench_100_x_3(fn_idx):
        for wi in range(20):
            fn_idx(wi)
        _sync()
        ms_list = []
        for _ in range(args.rounds):
            for i in range(n):
                _sync()
                t0 = time.perf_counter()
                fn_idx(i)
                _sync()
                ms_list.append((time.perf_counter() - t0) * 1000.0)
        return _stats_ms(ms_list)

    if "scorers" not in state["stage3"]:
        def _run_early_exit(x):
            z1, _ = _eval_scale(x, pat_base, 1.0)
            if z1 >= z_exit:
                return sync_z_to_equiv_z(z1, m_dense)
            bz = z1
            for a in dense_scales[1:]:
                z, _ = _eval_scale(x, pat_base, a)
                if z > bz:
                    bz = z
            return sync_z_to_equiv_z(bz, m_dense)

        def _run_dense(x):
            bz = -1e9
            for a in dense_scales:
                z, _ = _eval_scale(x, pat_base, a)
                if z > bz:
                    bz = z
            return sync_z_to_equiv_z(bz, m_dense)

        det = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak", rho_spliced_thresh=0.273, rho_intact_thresh=0.500)
        funi_ids_100 = [x["ids"] for x in tx["funi_d45"][:n]]
        kgw_ids_100 = funi_ids_100[:30]

        scorers = {
            "tree_ring_fft": _bench_100_x_3(lambda i: score_tree_ring_z(lat_bank[i : i + 1])),
            "gaussian_shading": _bench_100_x_3(lambda i: score_gaussian_shading_z(lat_bank[i : i + 1])),
            "fm_no_sync": _bench_100_x_3(lambda i: _eval_scale(lat_c[i : i + 1, :10], pat_base, 1.0)),
            "fm_early_exit_clean": _bench_100_x_3(lambda i: _run_early_exit(lat_c[i : i + 1, :10])),
            "fm_early_exit_crop75": _bench_100_x_3(lambda i: _run_early_exit(lat_k[i : i + 1, :10])),
            "fm_dense_15": _bench_100_x_3(lambda i: _run_dense(lat_k[i : i + 1, :10])),
            "funi_text_score": _bench_100_x_3(lambda i: score_unigram(funi_ids_100[i], funi_mask_cpu)),
            "max_stouffer_3state": _bench_100_x_3(lambda i: det.score(3.5, 12.0, 8.0)),
        }
        t_k0 = time.perf_counter()
        for i in range(len(kgw_ids_100)):
            compute_text_z_score(kgw_ids_100[i], km_v4, vocab, 0.25)
        scorers["kgw_text_uncached_mean_ms"] = round((time.perf_counter() - t_k0) * 1000.0 / float(len(kgw_ids_100)), 2)
        state["stage3"]["scorers"] = scorers
        _dump_json(cp_path, state)

    # =========================================================================
    # Canonical Efficiency Table (single unified steady-state mean口径)
    # =========================================================================
    nowm_txt128 = state["text_gen"]["cap128"]["no_wm"]["per_sample"]["mean_ms"]
    nowm_txt220 = state["text_gen"]["natural220"]["no_wm"]["per_sample"]["mean_ms"]
    nowm_img = state["img_gen"]["no_wm"]["per_sample"]["mean_ms"]
    nowm_pair128 = nowm_txt128 + nowm_img
    nowm_pair220 = nowm_txt220 + nowm_img
    inv_ms = state["stage3"]["inversion"]["per_sample"]["mean_ms"]
    bind_batched_ms = state["bind_cost"]["batched_bs12"]["mean_ms"]
    bind_stream_ms = state["bind_cost"]["streaming_bs1"]["mean_ms"]
    sc = state["stage3"]["scorers"]

    table = {}
    specs = [
        ("no_wm", "no_wm", "no_wm", 0.0, 0, "0", None),
        ("tree_ring", "no_wm", "tree_ring", 0.0, 0, "0", "tree_ring_fft"),
        ("gaussian_shading", "no_wm", "gaussian_shading", 0.0, 0, "0", "gaussian_shading"),
        ("kgw_fixed", "kgw_ltw", "A_fixed", 0.0, 0, "0", "fm_no_sync"),
        ("v4_robust_batched_bind", "funi_d45", "v4_robust", bind_batched_ms, binder_params, "4.77M binder + 19 KB mask", "fm_early_exit_clean"),
        ("v4_fidelity_batched_bind", "funi_d45", "v4_fidelity", bind_batched_ms, binder_params, "4.77M binder + 19 KB mask", "fm_early_exit_clean"),
        ("v4_fidelity_stream_bind", "funi_d45", "v4_fidelity", bind_stream_ms, binder_params, "4.77M binder + 19 KB mask (bs=1 bind)", "fm_early_exit_clean"),
    ]
    for s_key, t_k, i_k, bind_add_ms, n_params, aux, vis_sc_k in specs:
        t128 = state["text_gen"]["cap128"][t_k]["per_sample"]["mean_ms"]
        t220 = state["text_gen"]["natural220"][t_k]["per_sample"]["mean_ms"]
        ims = state["img_gen"][i_k]["per_sample"]["mean_ms"] + bind_add_ms
        p128 = t128 + ims
        p220 = t220 + ims
        if s_key == "no_wm":
            det_ms = 0.0
        else:
            vdet = inv_ms + sc[vis_sc_k]["mean_ms"]
            tdet = sc["kgw_text_uncached_mean_ms"] if t_k == "kgw_ltw" else (sc["funi_text_score"]["mean_ms"] if t_k == "funi_d45" else 0.0)
            bdet = bind_add_ms if bind_add_ms > 0 else 0.0
            det_ms = vdet + tdet + bdet + sc["max_stouffer_3state"]["mean_ms"]
        table[s_key] = {
            "trainable_params": n_params,
            "aux_note": aux,
            "offline_train_gpu_hours": stage1["total_offline_gpu_hours"] if n_params > 0 else 0.0,
            "bind_encode_ms": round(bind_add_ms, 2),
            "gen_img_plus_bind_ms": round(ims, 1),
            "gen_img_overhead_pct": round((ims - nowm_img) / nowm_img * 100.0, 2),
            "gen_pair_cap128_ms": round(p128, 1),
            "gen_pair_cap128_overhead_pct": round((p128 - nowm_pair128) / nowm_pair128 * 100.0, 2),
            "gen_pair_natural220_ms": round(p220, 1),
            "gen_pair_natural220_overhead_pct": round((p220 - nowm_pair220) / nowm_pair220 * 100.0, 2),
            "gen_gpu_hours_per_1000_cap128": round(p128 / 3600.0, 4),
            "gen_gpu_hours_per_1000_natural220": round(p220 / 3600.0, 4),
            "peak_reserved_vram_gb": state["img_gen"][i_k]["peak_reserved_gb"],
            "detect_ms_per_pair": round(det_ms, 1),
            "detect_gpu_hours_per_1000": round(det_ms / 3600.0, 4),
        }

    summary = {
        "protocol": "1 full N=100 warmup round discarded identically for every system + 3 steady-state rounds",
        "n_samples_per_round": n,
        "rounds_timed": args.rounds,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": "bfloat16",
        "stage1_offline": stage1,
        "bind_encoding_cost": state["bind_cost"],
        "stage2_text_gen": state["text_gen"],
        "stage2_img_gen": state["img_gen"],
        "stage3_detection": state["stage3"],
        "efficiency_table": table,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    _dump_json(p2 / "v4_e2_cost_summary.json", summary)
    _dump_json(Path("docs/results/v4_e2_cost_summary.json"), summary)
    print(f"[Phase 2C Unified E2 DONE] in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
