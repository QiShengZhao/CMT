"""Generate publication-grade figures (PDF + 300-dpi PNG) under docs/figures/ directly from docs/results/*.json."""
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
        "font.size": 10.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    v3_600 = _load("unified_v3_600_summary.json")
    regen_200 = _load("unified_v3_200_regen_summary.json")
    abl_100 = _load("stage_c3_ablation100_summary.json")
    j_pareto = _load("stage_t1_chartqa500_pareto_summary.json")
    j_joint = _load("stage_t2_joint200_final_joint_summary.json")

    # ------------------------------------------------------------------
    # Fig 1: V3 N=600 Joint Robustness (rew1 + Image) & Text-Only
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [2.4, 1.0]}, dpi=300)
    sys_styles = [
        ("no_wm", "#7f7f7f", "No-WM (Emp. FPR)"),
        ("baseline_kgw_fixed", "#d62728", "Baseline (KGW + Fixed)"),
        ("funi_plus_fixed", "#ff7f0e", "Freq-Unigram + Fixed"),
        ("funi_plus_adap_l1f70", "#1f77b4", "Freq-Unigram + Adap-L1F70 (Ours)"),
    ]
    atk_list = [
        ("clean", "Clean"), ("jpeg50", "JPG50"), ("jpeg15", "JPG15"), ("noise08", "Noise08"),
        ("resize25", "Res25"), ("blur2", "Blur2"), ("crop75", "Crop75"),
        ("crop50", "Crop50"), ("crop30", "Crop30"), ("crop50_jpeg50", "C50+J50"),
    ]
    x = np.arange(len(atk_list))
    w = 0.20
    for idx, (sk, col, lbl) in enumerate(sys_styles):
        vals = [v3_600["joint"][sk][ak]["rew1"]["all"] * 100.0 for ak, _ in atk_list]
        ax1.bar(x + (idx - 1.5) * w, vals, w, color=col, label=lbl)
    ax1.axhline(1.0, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in atk_list], rotation=22, ha="right")
    ax1.set_ylim(0, 109)
    ax1.set_ylabel("Joint Šidák TPR @ ~1% FPR (%)")
    ax1.set_title("(a) Joint Detection Under Text Paraphrase (rew1) + Image Attack (N=600)")
    ax1.legend(loc="lower left", fontsize=8.5, ncol=2)

    t_list = [("clean", "Clean"), ("trunc50", "Trunc50"), ("rew1", "Rew1"), ("rew2", "Rew2")]
    xt = np.arange(len(t_list))
    for idx, (sk, col, lbl) in enumerate(sys_styles):
        vals = [v3_600["text_only"][sk][tk]["all"] * 100.0 for tk, _ in t_list]
        ax2.bar(xt + (idx - 1.5) * w, vals, w, color=col)
    ax2.set_xticks(xt)
    ax2.set_xticklabels([lbl for _, lbl in t_list])
    ax2.set_ylim(0, 109)
    ax2.set_ylabel("Text-Only TPR (%)")
    ax2.set_title("(b) Text-Only Survival (N=600)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_v3_600_joint_robustness.png")
    fig.savefig(fig_dir / "fig1_v3_600_joint_robustness.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2: V3 N=600 Domain Fidelity (LPIPS, FG_SSIM, CLIP-FID)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=300)
    doms = [("all", "Overall"), ("coco_nat", "MS-COCO (Nat)"), ("chartqa_sci", "ChartQA (Sci)")]
    wm_sys = sys_styles[1:]
    xd = np.arange(len(doms))
    w3 = 0.25
    for idx, (sk, col, lbl) in enumerate(wm_sys):
        vals = [v3_600["fidelity"][sk][dk]["lpips"] for dk, _ in doms]
        ax1.bar(xd + (idx - 1) * w3, vals, w3, color=col, label=lbl)
    ax1.set_xticks(xd)
    ax1.set_xticklabels([lbl for _, lbl in doms])
    ax1.set_ylabel("LPIPS (AlexNet) ↓")
    ax1.set_title("(a) Perceptual Distance vs No-WM (N=600, Iso-Gain=1.00)")
    ax1.legend(fontsize=8.5)

    for idx, (sk, col, lbl) in enumerate(wm_sys):
        vals = [v3_600["fidelity"][sk][dk]["clip_fid"] for dk, _ in doms]
        ax2.bar(xd + (idx - 1) * w3, vals, w3, color=col, label=lbl)
    ax2.set_xticks(xd)
    ax2.set_xticklabels([lbl for _, lbl in doms])
    ax2.set_ylabel("CLIP-FID ↓")
    ax2.set_title("(b) Domain Distribution Shift CLIP-FID (N=600)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_v3_600_fidelity_domain.png")
    fig.savefig(fig_dir / "fig2_v3_600_fidelity_domain.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 3: Visual Mechanism Ablation (N=100) + Flow-Matching Regen (N=200)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=300)
    abl_modes = [
        ("static_mid", "Static Mid"),
        ("sel_exact_rms", "+Exact RMS"),
        ("sel_inv_aware", "+Inv Aware"),
        ("sel_domain_adaptive_v2", "+Domain Adap"),
    ]
    xa = np.arange(len(abl_modes))
    fg = [abl_100["modes"][k]["overall"]["fg_ssim"] * 100.0 for k, _ in abl_modes]
    j50_all = [abl_100["modes"][k]["overall"]["double_rew_jpg50_rate"] * 100.0 for k, _ in abl_modes]
    j50_ch = [abl_100["modes"][k]["regime2_chart"]["double_rew_jpg50_rate"] * 100.0 for k, _ in abl_modes]
    ax1.bar(xa - w3, fg, w3, color="#2ca02c", label="Overall FG-SSIM (%)")
    ax1.bar(xa, j50_all, w3, color="#1f77b4", label="Overall Dbl Rew+JPG50 (%)")
    ax1.bar(xa + w3, j50_ch, w3, color="#ff7f0e", label="ChartQA Dbl Rew+JPG50 (%)")
    ax1.set_xticks(xa)
    ax1.set_xticklabels([lbl for _, lbl in abl_modes])
    ax1.set_ylim(60, 105)
    ax1.set_ylabel("Score / Detection Rate (%)")
    ax1.set_title("(a) Show-o2 Spatial Mechanism Ablation (N=100)")
    ax1.legend(fontsize=8.5, loc="lower right")

    reg_cats = [
        ("regen_t75", "image_only", "t=0.75\n(Img Only)"),
        ("regen_t75", "rew1", "t=0.75\n(rew1+Img)"),
        ("regen_t50", "image_only", "t=0.50\n(Img Only)"),
        ("regen_t50", "rew1", "t=0.50\n(rew1+Img)"),
    ]
    xr = np.arange(len(reg_cats))
    for idx, (sk, col, lbl) in enumerate(sys_styles):
        vals = []
        for atk, kind, _ in reg_cats:
            if kind == "image_only":
                vals.append(regen_200["image_only"][atk][sk]["all"] * 100.0)
            else:
                vals.append(regen_200["joint"][atk][sk]["rew1"]["all"] * 100.0)
        ax2.bar(xr + (idx - 1.5) * w, vals, w, color=col, label=lbl)
    ax2.set_xticks(xr)
    ax2.set_xticklabels([lbl for _, _, lbl in reg_cats])
    ax2.set_ylim(0, 109)
    ax2.set_ylabel("TPR @ <=0.5% FPR (%)")
    ax2.set_title("(b) Flow-Matching Regeneration Attack (N=200)")
    ax2.legend(fontsize=8.0, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_ablation_and_regen.png")
    fig.savefig(fig_dir / "fig3_ablation_and_regen.pdf")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 4: Cross-Architecture Comparison on Janus-Pro-7B 4-bit (N=500 & N=200)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=300)
    deltas = ["delta_3.5", "delta_4.5", "delta_5.5"]
    no_wm_acc = j_pareto["no_wm"]["chartqa_relaxed_acc"] * 100.0
    for m, fmt, col, lbl in [
        ("static", "s--", "#d62728", "Static (KGW)"),
        ("ltw_entropy_only", "^-.", "#ff7f0e", "LTW (Entropy MGDA)"),
        ("cm_ltw", "o-", "#1f77b4", "CM-LTW (Middle-Layer A_t2v)"),
    ]:
        xs = [j_pareto["pareto_sweep"][d][m]["tpr_at_z271"] * 100.0 for d in deltas]
        ys = [j_pareto["pareto_sweep"][d][m]["chartqa_relaxed_acc"] * 100.0 for d in deltas]
        ax1.plot(xs, ys, fmt, color=col, linewidth=2.0, markersize=7, label=lbl)
        for xv, yv, d in zip(xs, ys, deltas):
            ax1.annotate(f"$\\delta$={d.split('_')[1]}", (xv, yv), xytext=(4, 4), textcoords="offset points", fontsize=8.5, color=col)
    ax1.axhline(no_wm_acc, color="#2ca02c", linestyle=":", linewidth=1.6, label=f"No-WM ({no_wm_acc:.1f}%)")
    ax1.set_xlabel("Text-Only TPR @ 0.6% FPR (%)")
    ax1.set_ylabel("ChartQA Relaxed Accuracy (%)")
    ax1.set_title("(a) Janus-Pro-7B ChartQA-500 Pareto Sweep")
    ax1.legend(fontsize=8.5, loc="lower left")

    jm = j_joint["modes"]
    j_atks = [
        ("sidak_tpr_clean", "Clean"),
        ("sidak_tpr_keep_img_rew_txt", "RewTxt"),
        ("sidak_tpr_keep_txt_jpg70", "JPG70"),
        ("sidak_tpr_keep_txt_jpg50", "JPG50"),
        ("sidak_tpr_keep_txt_noise", "Noise"),
    ]
    xj = np.arange(len(j_atks))
    for idx, (m, col, lbl) in enumerate([
        ("no_wm", "#7f7f7f", "No-WM (FPR)"),
        ("static", "#d62728", "Static VQ+Txt"),
        ("ltw_entropy_only", "#ff7f0e", "LTW + Static Vis"),
        ("cm_ltw", "#1f77b4", "CM-LTW (VQ Mask)"),
    ]):
        vals = [jm[m][k] * 100.0 for k, _ in j_atks]
        ax2.bar(xj + (idx - 1.5) * w, vals, w, color=col, label=lbl)
    ax2.set_xticks(xj)
    ax2.set_xticklabels([lbl for _, lbl in j_atks])
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Šidák TPR (%)")
    ax2.set_title("(b) Janus-Pro-7B Discrete VQ Joint Matrix (N=200)")
    ax2.legend(fontsize=8.0, loc="lower left")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_janus_cross_arch.png")
    fig.savefig(fig_dir / "fig4_janus_cross_arch.pdf")
    plt.close(fig)
    print("Saved 4 figures (PDF + PNG) to docs/figures/")


if __name__ == "__main__":
    main()
