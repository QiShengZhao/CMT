"""Generate CM-LTW v4 publication-grade figures (PDF + 300-dpi PNG) under docs/figures/."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load(name: str) -> dict:
    return json.loads((Path("docs/results") / name).read_text(encoding="utf-8"))


def main() -> None:
    fig_dir = Path("docs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10.0,
        "axes.titlesize": 10.8,
        "axes.labelsize": 10.0,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    core = _load("v4_test1000_core_summary.json")
    ext = _load("v4_test1000_ext_sota_summary.json")
    par = _load("v4_pareto_multiseed_summary.json")
    fpr5k = _load("v4_fpr5000_summary.json")
    val500 = _load("v4_val500_gate_summary.json")
    j_pareto = _load("stage_t1_chartqa500_pareto_summary.json")
    j_joint = _load("stage_t2_joint200_final_joint_summary.json")

    # ------------------------------------------------------------------
    # Fig 1: Held-Out Test=1,000 Robustness + N=200 Flow-Matching Regen
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 4.7), gridspec_kw={"width_ratios": [2.25, 1.0]}, dpi=300
    )
    atk_specs = [
        ("clean", "Clean"),
        ("jpeg15", "JPEG15"),
        ("crop75", "Crop75"),
        ("crop50", "Crop50"),
        ("crop30", "Crop30"),
        ("crop50_jpeg50", "C50+J50"),
        ("adv_white_bg", "AdvWhite"),
    ]
    x = np.arange(len(atk_specs))
    series = [
        ("Tree-Ring (Vis)", "#8c564b", "ext", "tree_ring", "vis"),
        ("Gaussian Shading (Vis)", "#9467bd", "ext", "gaussian_shading", "vis"),
        ("A_fixed (Vis)", "#7f7f7f", "core", "A_fixed", "vis_only"),
        ("v4-Robust (Vis)", "#1f77b4", "core", "v4_robust", "vis_only"),
        ("v4-Robust (Joint rew1)", "#0d3b66", "core", "v4_robust", "joint_rew1"),
        ("v4-Fidelity (Joint rew1)", "#2ca02c", "core", "v4_fidelity", "joint_rew1"),
    ]
    w = 0.135
    for idx, (lbl, col, src, skey, mode) in enumerate(series):
        vals, lo_err, hi_err, xpos = [], [], [], []
        for ai, (ak, _) in enumerate(atk_specs):
            if src == "ext":
                if ak not in ext["ext_robustness"][skey]:
                    continue
                d = ext["ext_robustness"][skey][ak]
                v = d["vis_only_tpr"] * 100.0
                ci = d["vis_only_ci95"]
            else:
                d = core["robustness"][skey][ak]
                v = d[f"{mode}_tpr"] * 100.0
                ci = d[f"{mode}_ci95"]
            vals.append(v)
            lo_err.append(max(0.0, v - ci[0] * 100.0))
            hi_err.append(max(0.0, ci[1] * 100.0 - v))
            xpos.append(x[ai] + (idx - 2.5) * w)
        ax1.bar(
            xpos, vals, w, color=col, label=lbl,
            yerr=[lo_err, hi_err], error_kw={"elinewidth": 0.9, "capsize": 1.8},
        )
    ax1.axhline(1.0, color="black", linestyle="--", linewidth=0.9, alpha=0.65, label="Nominal alpha=0.01 (no_wm <=0.3%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in atk_specs], rotation=15, ha="right")
    ax1.set_ylim(0, 130)
    ax1.set_ylabel("TPR @ Sidak tau=2.7119 (%)")
    ax1.set_title("(a) Held-Out Test=1,000 Robustness (95% Bootstrap CI)")
    ax1.legend(loc="upper center", fontsize=7.6, ncol=3, framealpha=0.95)

    reg_specs = [("regen_t75", "Regen t=0.75"), ("regen_t50", "Regen t=0.50")]
    xr = np.arange(len(reg_specs))
    reg_series = [
        ("Tree-Ring (LPIPS 0.49)", "#8c564b", "tree_ring", "vis_only"),
        ("GS (LPIPS 0.53)", "#9467bd", "gaussian_shading", "vis_only"),
        ("v4-Robust (Vis)", "#1f77b4", "v4_robust", "vis_only"),
        ("v4-Robust (Joint rew1)", "#0d3b66", "v4_robust", "joint_rew1"),
        ("v4-Fidelity (Joint rew1)", "#2ca02c", "v4_fidelity", "joint_rew1"),
    ]
    wr = 0.16
    for idx, (lbl, col, skey, mode) in enumerate(reg_series):
        vals, lo_e, hi_e = [], [], []
        for rk, _ in reg_specs:
            d = ext["regen_eval"][rk][skey]
            v = d[f"{mode}_tpr"] * 100.0
            ci = d[f"{mode}_ci95"]
            vals.append(v)
            lo_e.append(max(0.0, v - ci[0] * 100.0))
            hi_e.append(max(0.0, ci[1] * 100.0 - v))
        ax2.bar(
            xr + (idx - 2.0) * wr, vals, wr, color=col, label=lbl,
            yerr=[lo_e, hi_e], error_kw={"elinewidth": 0.9, "capsize": 1.8},
        )
    ax2.set_xticks(xr)
    ax2.set_xticklabels([lbl for _, lbl in reg_specs])
    ax2.set_ylim(0, 130)
    ax2.set_ylabel("Regeneration TPR (%)")
    ax2.set_title("(b) Flow-Matching Regen (N=200)")
    ax2.legend(loc="upper center", fontsize=7.3, ncol=2, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_v4_test1000_robustness.png")
    fig.savefig(fig_dir / "fig1_v4_test1000_robustness.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2: E5 Pareto Frontier (N=200, gamma in {0.12, 0.18, 0.25, 0.32})
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
    gammas = [0.12, 0.18, 0.25, 0.32]
    p_sys = [
        ("A_fixed", "#7f7f7f", "^", "A_fixed"),
        ("v4_robust", "#1f77b4", "o", "CM-LTW v4-Robust"),
        ("v4_fidelity", "#2ca02c", "s", "CM-LTW v4-Fidelity"),
    ]
    e5 = par["e5_pareto"]
    for skey, col, mk, lbl in p_sys:
        lp = [e5[skey][f"gamma_{g:.2f}"]["lpips"] for g in gammas]
        c50_j = [e5[skey][f"gamma_{g:.2f}"]["crop50"]["joint_rew1_tpr"] * 100.0 for g in gammas]
        c50_v = [e5[skey][f"gamma_{g:.2f}"]["crop50"]["vis_only_tpr"] * 100.0 for g in gammas]
        ax1.plot(lp, c50_j, marker=mk, color=col, linewidth=2.0, label=f"{lbl} (Joint rew1)")
        ax1.plot(lp, c50_v, marker=mk, color=col, linewidth=1.3, linestyle="--", alpha=0.8, label=f"{lbl} (Vis)")
        if skey == "v4_robust":
            for g, xpt, ypt in zip(gammas, lp, c50_j):
                ax1.annotate(f"g={g:.2f}", (xpt, ypt), textcoords="offset points", xytext=(4, -10), fontsize=7.5, color=col)
    ax1.scatter([e5["tree_ring"]["lpips"]], [e5["tree_ring"]["crop50"]["vis_only_tpr"] * 100.0], marker="*", s=150, color="#8c564b", zorder=5, label="Tree-Ring (Vis)")
    ax1.scatter([e5["gaussian_shading"]["lpips"]], [e5["gaussian_shading"]["crop50"]["vis_only_tpr"] * 100.0], marker="D", s=80, color="#9467bd", zorder=5, label="Gaussian Shading (Vis)")
    ax1.set_xlabel("LPIPS (VGG, lower is better) ↓")
    ax1.set_ylabel("Crop50 TPR (%) ↑")
    ax1.set_title("(a) Perceptual Distortion vs. 50%-Crop Survival")
    ax1.set_xlim(0.03, 0.56)
    ax1.set_ylim(-2, 106)
    ax1.legend(loc="center right", fontsize=7.5, framealpha=0.92)

    for skey, col, mk, lbl in p_sys:
        fg = [e5[skey][f"gamma_{g:.2f}"]["fg_ssim"] * 100.0 for g in gammas]
        j15_j = [e5[skey][f"gamma_{g:.2f}"]["jpeg15"]["joint_rew1_tpr"] * 100.0 for g in gammas]
        j15_v = [e5[skey][f"gamma_{g:.2f}"]["jpeg15"]["vis_only_tpr"] * 100.0 for g in gammas]
        ax2.plot(fg, j15_j, marker=mk, color=col, linewidth=2.0, label=f"{lbl} (Joint rew1)")
        ax2.plot(fg, j15_v, marker=mk, color=col, linewidth=1.3, linestyle="--", alpha=0.8, label=f"{lbl} (Vis)")
    ax2.scatter([e5["tree_ring"]["fg_ssim"] * 100.0], [e5["tree_ring"]["jpeg15"]["vis_only_tpr"] * 100.0], marker="*", s=150, color="#8c564b", zorder=5, label="Tree-Ring (Vis)")
    ax2.scatter([e5["gaussian_shading"]["fg_ssim"] * 100.0], [e5["gaussian_shading"]["jpeg15"]["vis_only_tpr"] * 100.0], marker="D", s=80, color="#9467bd", zorder=5, label="Gaussian Shading (Vis)")
    ax2.set_xlabel("Foreground SSIM (%) ↑")
    ax2.set_ylabel("JPEG-15 TPR (%) ↑")
    ax2.set_title("(b) Foreground Preservation vs. Heavy Compression")
    ax2.set_xlim(28, 96)
    ax2.set_ylim(38, 105)
    ax2.legend(loc="lower left", fontsize=7.5, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_v4_pareto_frontier.png")
    fig.savefig(fig_dir / "fig2_v4_pareto_frontier.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 3: E3 Out-of-Sample Binding (Test=1,000) & N=5,000 Text FPR
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 4.7), gridspec_kw={"width_ratios": [1.45, 1.0]}, dpi=300
    )
    scens = [
        ("intact_orig", "Intact\n(A+A)"),
        ("paraphrase_rew1", "Paraphrase\n(A'+A)"),
        ("dual_wm_rand_swap", "Rand\nSwap"),
        ("hard_same_topic_swap", "Hard\nSwap"),
        ("human_text_swap", "HumanTxt\nSwap"),
        ("human_img_swap", "HumanImg\nSwap"),
        ("num_tampered", "Digit\nTamper"),
        ("unwatermarked", "No-WM\nNull"),
    ]
    e3_cl = core["e3_out_of_sample"]["v4_robust"]["clean"]
    e3_j5 = core["e3_out_of_sample"]["v4_robust"]["jpeg50"]
    xs = np.arange(len(scens))
    states = [
        ("intact", "#2ca02c", "Intact"),
        ("uncertain", "#ffbf00", "Uncertain"),
        ("spliced", "#d62728", "Spliced / Tampered"),
        ("unattributed", "#7f7f7f", "Unattributed"),
    ]
    bottom = np.zeros(len(scens))
    for st_key, col, lbl in states:
        vals = np.array([e3_cl["scenarios"][sk]["frozen_three_state"][st_key] * 100.0 for sk, _ in scens])
        ax1.bar(xs, vals, 0.62, bottom=bottom, color=col, label=lbl)
        bottom += vals
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl in scens], fontsize=8.4)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Frozen Three-State Rate (%)")
    ax1.set_title("(a) Out-of-Sample E3 Binding Triage (Test=1,000, Val Thresholds)")
    ax1.legend(loc="upper center", ncol=4, fontsize=8.0, framealpha=0.92)
    auroc_txt = (
        f"Clean / JPEG50 AUROC:\n"
        f"Orig vs Hard: {e3_cl['pair_auroc']['orig_vs_hard']['auroc_rho']:.4f} / {e3_j5['pair_auroc']['orig_vs_hard']['auroc_rho']:.4f}\n"
        f"Rew1 vs Hard: {e3_cl['pair_auroc']['rew1_vs_hard']['auroc_rho']:.4f} / {e3_j5['pair_auroc']['rew1_vs_hard']['auroc_rho']:.4f}\n"
        f"Digit Tamper: {e3_cl['pair_auroc']['orig_vs_num_tampered']['auroc_rho']:.4f} / {e3_j5['pair_auroc']['orig_vs_num_tampered']['auroc_rho']:.4f}"
    )
    ax1.text(
        0.98, 0.56, auroc_txt, transform=ax1.transAxes, ha="right", va="center",
        fontsize=7.8, bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.90, "edgecolor": "#cccccc"},
    )

    # Panel (b): N=5,000 FPR verification
    sw = fpr5k["seed50_sweep_on_5000"]
    fz = fpr5k["frozen_seed_eval"]
    labels_b = [
        "Vanilla\nMean", "Vanilla\nMax",
        "Freq-Uni\nMean", "Freq-Uni\nMax",
        "Frozen\nL64", "Frozen\nL128", "Frozen\nFull\n@2.71", "Frozen\nFull\n@3.09"
    ]
    vals_b = [
        sw["vanilla_unigram"]["mean_fpr_2.7119"] * 100.0,
        sw["vanilla_unigram"]["max_fpr_2.7119"] * 100.0,
        sw["freq_unigram"]["mean_fpr_2.7119"] * 100.0,
        sw["freq_unigram"]["max_fpr_2.7119"] * 100.0,
        fz["L64"]["fpr_at_2.7119"] * 100.0,
        fz["L128"]["fpr_at_2.7119"] * 100.0,
        fz["full"]["fpr_at_2.7119"] * 100.0,
        fz["full"]["fpr_at_3.0902"] * 100.0,
    ]
    cols_b = ["#d62728", "#8b0000", "#ff7f0e", "#cc5500", "#1f77b4", "#1f77b4", "#0d3b66", "#2ca02c"]
    xb = np.arange(len(labels_b))
    bars = ax2.bar(xb, vals_b, 0.60, color=cols_b)
    ax2.set_yscale("symlog", linthresh=0.5)
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=0.9, alpha=0.65, label="Nominal alpha=1%")
    for b, v in zip(bars, vals_b):
        ax2.text(b.get_x() + b.get_width() / 2.0, v * 1.12 + 0.02, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=7.8)
    ax2.set_ylim(0, 140)
    ax2.set_ylabel("Empirical Null FPR (%) [symlog]")
    ax2.set_title("(b) N=5,000 Text FPR: 50-Seed & Out-of-Sample Frozen")
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_v4_e3_binding_and_fpr5000.png")
    fig.savefig(fig_dir / "fig3_v4_e3_binding_and_fpr5000.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 4: Val=500 Capacity Allocation Ablation & Janus-Pro-7B Discrete VQ
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=300)
    arms = [
        ("A_fixed", "A. Fixed\n(0 param)"),
        ("C_gain_only", "C. Gain-Only\n(0 param)"),
        ("G_heuristic_plus_gain", "G. Heur+Gain\n(0 param)"),
        ("V4_learned_allocator", "V4 Learned\n(4.49M)"),
    ]
    xa = np.arange(len(arms))
    w4 = 0.25
    fg_v = [val500["fidelity"][k]["fg_ssim"] * 100.0 for k, _ in arms]
    c75_v = [val500["robustness"][k]["crop75"]["vis_only_tpr"] * 100.0 for k, _ in arms]
    c50_v = [val500["robustness"][k]["crop50"]["vis_only_tpr"] * 100.0 for k, _ in arms]
    lp_v = [val500["fidelity"][k]["lpips"] for k, _ in arms]
    ax1.bar(xa - w4, fg_v, w4, color="#2ca02c", label="FG-SSIM (%)")
    ax1.bar(xa, c75_v, w4, color="#1f77b4", label="Crop75 Vis TPR (%)")
    ax1.bar(xa + w4, c50_v, w4, color="#ff7f0e", label="Crop50 Vis TPR (%)")
    for idx, lpv in enumerate(lp_v):
        top_y = max(fg_v[idx], c75_v[idx], c50_v[idx]) + 2.5
        ax1.text(xa[idx], top_y, f"LPIPS={lpv:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(xa)
    ax1.set_xticklabels([lbl for _, lbl in arms], fontsize=8.5)
    ax1.set_ylim(0, 120)
    ax1.set_ylabel("Metric / Detection Rate (%)")
    ax1.set_title("(a) Val=500 Visual Capacity Allocation Ablation")
    ax1.legend(loc="upper right", fontsize=7.8, ncol=3, framealpha=0.95)

    j_methods = [("no_wm", "No-WM"), ("static", "Static"), ("ltw_entropy_only", "LTW-Ent"), ("cm_ltw", "CM-LTW")]
    xj = np.arange(len(j_methods))
    w3 = 0.25
    acc500 = []
    for mk, _ in j_methods:
        if mk == "no_wm":
            acc500.append(j_pareto["no_wm"]["chartqa_relaxed_acc"] * 100.0)
        else:
            acc500.append(j_pareto["pareto_sweep"]["delta_4.5"][mk]["chartqa_relaxed_acc"] * 100.0)
    jpg50_s = [j_joint["modes"][mk]["sidak_tpr_keep_txt_jpg50"] * 100.0 for mk, _ in j_methods]
    spl_j = [j_joint["modes"][mk].get("splice_auroc", 0.5) * 100.0 for mk, _ in j_methods]
    ax2.bar(xj - w3, acc500, w3, color="#2ca02c", label="ChartQA-500 Acc (%)")
    ax2.bar(xj, jpg50_s, w3, color="#1f77b4", label="Joint-200 KeepTxt+JPG50 (%)")
    ax2.bar(xj + w3, spl_j, w3, color="#9467bd", label="Joint-200 Splice AUROC (x100)")
    ax2.set_xticks(xj)
    ax2.set_xticklabels([lbl for _, lbl in j_methods], fontsize=8.8)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Accuracy / TPR / AUROC (%)")
    ax2.set_title("(b) Zero-Shot Janus-Pro-7B Discrete VQ Evaluation")
    ax2.legend(loc="upper center", fontsize=7.8, ncol=2, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_v4_val500_ablation_and_janus.png")
    fig.savefig(fig_dir / "fig4_v4_val500_ablation_and_janus.pdf")
    plt.close(fig)
    print("Generated all 4 v4 publication figures cleanly.")


if __name__ == "__main__":
    main()
