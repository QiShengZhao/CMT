"""E4: Crop synchronization scale ablation & Coarse-to-Fine dynamic search (N=200).

Evaluates 5 synchronization modes on cached N=200 recovered latents
(clean from e3_bitwise + crop75/crop50/crop30/crop50_jpeg50 from attack_sweep):
  1. No Sync (1 scale: 1.0)
  2. Coarse (3 scales: 1.0, 0.70, 0.45)
  3. Medium (7 scales: 1.0, 0.90, 0.80, 0.70, 0.60, 0.50, 0.35)
  4. Dense (15 scales: 1.00, 0.95, ..., 0.30)
  5. Coarse-to-Fine dynamic 3-stage search:
       Stage 1: scale 1.0 -> early exit if z >= 3.50
       Stage 2: 4 coarse scales (0.85, 0.65, 0.48, 0.33) -> pick best a*
       Stage 3: 2 fine neighbors (a* - 0.05, a* + 0.05) in [0.30, 0.95]
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cmltw.detection import CalibratedMaxStoufferDetector, sidak_early_exit_threshold
from cmltw.watermark import DualLayerKeyManager
from run_stage_b2_joint_eval import _sync_z_to_equiv_z


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _get_base_pattern(km: DualLayerKeyManager, c: int = 16, bind_frac: float = 0.375, h: int = 54, w: int = 54, device=None) -> torch.Tensor:
    c_bind = max(1, min(c - 1, int(round(c * bind_frac))))
    c_base = c - c_bind
    base_seed = km.get_vis_base_seed(0)
    g = torch.Generator(device="cpu").manual_seed(base_seed & ((1 << 63) - 1))
    return torch.randn((1, c_base, h, w), generator=g, dtype=torch.float32).to(device)


def _hyp_count(area: float, h: int = 54, w: int = 54) -> int:
    lin = math.sqrt(float(area))
    ch = max(4, min(h, int(round(h * lin))))
    cw = max(4, min(w, int(round(w * lin))))
    return (h - ch + 1) * (w - cw + 1)


def _eval_scale(x_base: torch.Tensor, pat_base: torch.Tensor, area: float) -> tuple[float, int]:
    _, c_base, h, w = x_base.shape
    lin = math.sqrt(float(area))
    ch = max(4, min(h, int(round(h * lin))))
    cw = max(4, min(w, int(round(w * lin))))
    xb = x_base if (ch == h and cw == w) else F.interpolate(x_base, size=(ch, cw), mode="bilinear", align_corners=False)
    xb = (xb - xb.mean()) / (xb.std() + 1e-8)
    corr = F.conv2d(pat_base, xb) / math.sqrt(float(c_base * ch * cw))
    return float(corr.max().item()), int(corr.numel())


def _timed_eval(lat_tensor: torch.Tensor, pat_base: torch.Tensor, mode: str, warmup: int = 10) -> tuple[list[float], list[float], list[int], list[int], float]:
    c_base = pat_base.shape[1]
    x_all = lat_tensor[:, :c_base].float().to(pat_base.device)
    n = x_all.shape[0]

    static_grids = {
        "no_sync": (1.0,),
        "coarse_3": (1.0, 0.70, 0.45),
        "medium_7": (1.0, 0.90, 0.80, 0.70, 0.60, 0.50, 0.35),
        "dense_15": tuple(round(float(a), 2) for a in np.arange(1.0, 0.299, -0.05)),
    }
    coarse_s2 = (0.85, 0.65, 0.48, 0.33)
    all_s3 = sorted({round(min(0.95, max(0.30, a + d)), 2) for a in coarse_s2 for d in (-0.05, 0.05)})
    m_c2f_worst = _hyp_count(1.0) + sum(_hyp_count(a) for a in coarse_s2) + sum(_hyp_count(a) for a in all_s3)
    m_dense = sum(_hyp_count(a) for a in static_grids["dense_15"])
    z_exit_dense = sidak_early_exit_threshold(2.7119, m_dense, margin=0.08)
    z_exit_c2f = sidak_early_exit_threshold(2.7119, m_c2f_worst, margin=0.08)

    def _run_one(i: int):
        xb = x_all[i : i + 1]
        if mode in static_grids:
            scales = static_grids[mode]
            best_z, tot_m = -1e9, 0
            for a in scales:
                z, m = _eval_scale(xb, pat_base, a)
                if z > best_z:
                    best_z = z
                tot_m += m
            return _sync_z_to_equiv_z(best_z, tot_m), len(scales), tot_m, False

        if mode == "early_exit_dense":
            z1, m1 = _eval_scale(xb, pat_base, 1.0)
            if z1 >= z_exit_dense:
                return _sync_z_to_equiv_z(z1, m_dense), 1, m1, True
            best_z, tot_m, n_eval = z1, m1, 1
            for a in static_grids["dense_15"][1:]:
                z, m = _eval_scale(xb, pat_base, a)
                tot_m += m
                n_eval += 1
                if z > best_z:
                    best_z = z
            return _sync_z_to_equiv_z(best_z, m_dense), n_eval, tot_m, False

        # Dynamic Coarse-to-Fine:
        # Stage 1: direct check at scale 1.0
        z1, m1 = _eval_scale(xb, pat_base, 1.0)
        if z1 >= z_exit_c2f:
            return _sync_z_to_equiv_z(z1, m_c2f_worst), 1, m1, True
        # Stage 2: 4 coarse scales
        best_a, best_z, tot_m, n_eval = 1.0, z1, m1, 1
        for a in coarse_s2:
            z, m = _eval_scale(xb, pat_base, a)
            tot_m += m
            n_eval += 1
            if z > best_z:
                best_z, best_a = z, a
        # Stage 3: 2 fine neighbors around best_a (if Stage 2 won over Stage 1)
        if best_a != 1.0:
            for d in (-0.05, 0.05):
                af = round(min(0.95, max(0.30, best_a + d)), 2)
                if af not in coarse_s2 and af != 1.0:
                    z, m = _eval_scale(xb, pat_base, af)
                    tot_m += m
                    n_eval += 1
                    if z > best_z:
                        best_z = z
        return _sync_z_to_equiv_z(best_z, m_c2f_worst), n_eval, tot_m, False

    for wi in range(min(warmup, n)):
        _run_one(wi)
    if x_all.is_cuda:
        torch.cuda.synchronize()

    equiv_zs, times_ms, scales_used, hyps_used = [], [], [], []
    early_exits = 0
    for i in range(n):
        if x_all.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        ez, ns, mh, early = _run_one(i)
        if x_all.is_cuda:
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        equiv_zs.append(ez)
        scales_used.append(ns)
        hyps_used.append(mh)
        if early:
            early_exits += 1
    return equiv_zs, times_ms, scales_used, hyps_used, early_exits / float(n)


def main():
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    det = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    th = det.threshold

    km_sweep = DualLayerKeyManager(master_key=b"cm-ltw-attack-sweep-key")
    pat_sweep = _get_base_pattern(km_sweep, device=device)

    km_clean = DualLayerKeyManager(master_key=b"cm-ltw-e3-bitwise-key")
    pat_clean = _get_base_pattern(km_clean, device=device)

    modes = ["no_sync", "coarse_3", "medium_7", "dense_15", "coarse_to_fine", "early_exit_dense"]
    attacks = [
        ("clean", Path("outputs/unified_v3_200/e3_bitwise/latents"), "no_wm", "bitwise_adap", None, pat_clean),
        ("crop75", Path("outputs/attack_sweep/latents"), "no_wm", "adaptive_v2", "fixed", pat_sweep),
        ("crop50", Path("outputs/attack_sweep/latents"), "no_wm", "adaptive_v2", "fixed", pat_sweep),
        ("crop30", Path("outputs/attack_sweep/latents"), "no_wm", "adaptive_v2", "fixed", pat_sweep),
        ("crop50_jpeg50", Path("outputs/attack_sweep/latents"), "no_wm", "adaptive_v2", "fixed", pat_sweep),
    ]

    summary = {"n": 200, "sidak_threshold": round(th, 4), "by_attack": {}, "overall_crops_mean": {}}

    for atk_name, lat_root, sys_nowm, sys_adap, sys_fixed, pat in attacks:
        lat_nw = torch.load(lat_root / f"{sys_nowm}__{atk_name}.pt", map_location="cpu")
        lat_ad = torch.load(lat_root / f"{sys_adap}__{atk_name}.pt", map_location="cpu")
        lat_fx = torch.load(lat_root / f"{sys_fixed}__{atk_name}.pt", map_location="cpu") if sys_fixed else None

        summary["by_attack"][atk_name] = {}
        for mode in modes:
            ez_nw, tm_nw, sc_nw, mh_nw, ee_nw = _timed_eval(lat_nw, pat, mode)
            ez_ad, tm_ad, sc_ad, mh_ad, ee_ad = _timed_eval(lat_ad, pat, mode)

            arr_nw = np.asarray(ez_nw)
            arr_ad = np.asarray(ez_ad)
            th_iso = float(np.quantile(arr_nw, 0.99))

            rec = {
                "mean_ms": round(float(np.mean(tm_ad)), 3),
                "median_ms": round(float(np.median(tm_ad)), 3),
                "p95_ms": round(float(np.quantile(tm_ad, 0.95)), 3),
                "mean_scales": round(float(np.mean(sc_ad)), 2),
                "mean_hyps": round(float(np.mean(mh_ad)), 1),
                "early_exit_rate_wm": round(float(ee_ad), 4),
                "early_exit_rate_nowm": round(float(ee_nw), 4),
                "no_wm_fpr_at_2.7119": round(float((arr_nw > th).mean()), 4),
                "iso_1pct_thresh": round(th_iso, 4),
                "wm_tpr_at_2.7119": round(float((arr_ad > th).mean()), 4),
                "wm_tpr_at_iso_1pct": round(float((arr_ad > th_iso).mean()), 4),
            }
            if lat_fx is not None:
                ez_fx, _, _, _, _ = _timed_eval(lat_fx, pat, mode)
                arr_fx = np.asarray(ez_fx)
                rec["fixed_tpr_at_2.7119"] = round(float((arr_fx > th).mean()), 4)
                rec["fixed_tpr_at_iso_1pct"] = round(float((arr_fx > th_iso).mean()), 4)

            summary["by_attack"][atk_name][mode] = rec
            print(
                f"[E4] {atk_name:14s} {mode:15s} | ms={rec['mean_ms']:6.2f} (p95={rec['p95_ms']:6.2f}) "
                f"scales={rec['mean_scales']:4.1f} early={rec['early_exit_rate_wm']*100:5.1f}% "
                f"fpr={rec['no_wm_fpr_at_2.7119']:.4f} tpr={rec['wm_tpr_at_2.7119']:.4f} (iso={rec['wm_tpr_at_iso_1pct']:.4f})",
                flush=True,
            )

    # Aggregate across the 4 crop attacks
    crop_keys = ("crop75", "crop50", "crop30", "crop50_jpeg50")
    for mode in modes:
        rs = [summary["by_attack"][ak][mode] for ak in crop_keys]
        summary["overall_crops_mean"][mode] = {
            "mean_ms": round(float(np.mean([r["mean_ms"] for r in rs])), 3),
            "mean_scales": round(float(np.mean([r["mean_scales"] for r in rs])), 2),
            "max_no_wm_fpr": round(float(max(r["no_wm_fpr_at_2.7119"] for r in rs)), 4),
            "mean_wm_tpr_at_2.7119": round(float(np.mean([r["wm_tpr_at_2.7119"] for r in rs])), 4),
            "mean_wm_tpr_at_iso_1pct": round(float(np.mean([r["wm_tpr_at_iso_1pct"] for r in rs])), 4),
        }

    summary["elapsed_s"] = round(time.time() - t_all, 2)
    _dump_json(Path("outputs/attack_sweep/e4_sync_ablation_200_summary.json"), summary)
    _dump_json(Path("docs/results/e4_sync_ablation_200_summary.json"), summary)
    print(f"[E4] ALL DONE in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
