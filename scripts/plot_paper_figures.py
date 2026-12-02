import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    fig_dir = Path("outputs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})

    # 1. ChartQA-200 Pareto Front
    pareto_path = Path("outputs/stage2_chartqa_pareto/pareto_summary.json")
    if pareto_path.exists():
        data = json.loads(pareto_path.read_text(encoding="utf-8"))
        no_wm_acc = data["no_wm"]["chartqa_relaxed_acc"]
        deltas = ["delta_3.5", "delta_4.5", "delta_5.5"]

        fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=300)
        styles = {
            "static": ("s--", "#d62728", "Static Watermark (KGW)"),
            "ltw_entropy_only": ("^-.", "#ff7f0e", "LTW (Entropy-Only MGDA)"),
            "cm_ltw": ("o-", "#1f77b4", "CM-LTW (Ours, Middle-Layer $A_{t\\to v}$)"),
        }
        for m, (fmt, col, lbl) in styles.items():
            xs = [data["pareto_sweep"][d][m]["tpr_at_z271"] * 100.0 for d in deltas]
            ys = [data["pareto_sweep"][d][m]["chartqa_relaxed_acc"] * 100.0 for d in deltas]
            ax.plot(xs, ys, fmt, color=col, linewidth=2.2, markersize=8, label=lbl)
            for x, y, d in zip(xs, ys, deltas):
                ax.annotate(f"$\\delta={d.split('_')[1]}$", (x, y), textcoords="offset points", xytext=(5, 5), fontsize=9, color=col)

        ax.axhline(no_wm_acc * 100.0, color="#2ca02c", linestyle=":", linewidth=1.8, label=f"No-WM Upper Bound ({no_wm_acc*100:.1f}%)")
        ax.set_xlabel("Text Detection TPR @ 1% FPR (%)")
        ax.set_ylabel("ChartQA Relaxed Accuracy (%)")
        ax.set_title("ChartQA-200 Pareto Frontier (Janus-Pro-7B 4-bit, Budget-Free MGDA)")
        ax.legend(loc="lower left", frameon=True)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig1_chartqa_pareto.png")
        plt.close(fig)

        # 2. Spontaneous Gate Separation (Numeric vs Non-Numeric)
        fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
        x = np.arange(len(deltas))
        w = 0.2
        ltw_num = [data["pareto_sweep"][d]["ltw_entropy_only"]["p_t_numeric"] for d in deltas]
        ltw_non = [data["pareto_sweep"][d]["ltw_entropy_only"]["p_t_non_numeric"] for d in deltas]
        cm_num = [data["pareto_sweep"][d]["cm_ltw"]["p_t_numeric"] for d in deltas]
        cm_non = [data["pareto_sweep"][d]["cm_ltw"]["p_t_non_numeric"] for d in deltas]

        ax.bar(x - 1.5 * w, ltw_num, w, label="LTW Numeric $p_t$", color="#ffbb78")
        ax.bar(x - 0.5 * w, ltw_non, w, label="LTW Non-Numeric $p_t$", color="#ff7f0e")
        ax.bar(x + 0.5 * w, cm_num, w, label="CM-LTW Numeric $p_t$", color="#aec7e8")
        ax.bar(x + 1.5 * w, cm_non, w, label="CM-LTW Non-Numeric $p_t$", color="#1f77b4")
        ax.set_xticks(x)
        ax.set_xticklabels([f"$\\delta={d.split('_')[1]}$" for d in deltas])
        ax.set_ylabel("Mean Learned Gate Probability $p_t$")
        ax.set_title("Budget-Free MGDA Spontaneous Protection of Chart Numbers")
        ax.legend(ncol=2, fontsize=9)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig2_gate_separation.png")
        plt.close(fig)

    # 3. Joint Multimodal Attack Matrix & Ablation Splice AUROC
    joint_path = Path("outputs/final_joint_7b/final_joint_summary.json")
    abl_path = Path("outputs/phase3_ablations/ablation_summary.json")
    if joint_path.exists() and abl_path.exists():
        jdata = json.loads(joint_path.read_text(encoding="utf-8"))["modes"]
        adata = json.loads(abl_path.read_text(encoding="utf-8"))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=300)
        atk_keys = [
            ("sidak_tpr_clean", "Clean"),
            ("sidak_tpr_keep_img_rew_txt", "Rewrite-Txt\n(Qwen-3B)"),
            ("sidak_tpr_keep_img_trunc_txt", "Trunc-50%"),
            ("sidak_tpr_keep_txt_jpg70", "JPEG-70"),
            ("sidak_tpr_keep_txt_jpg50", "JPEG-50"),
            ("sidak_tpr_keep_txt_noise", "Noise"),
        ]
        x = np.arange(len(atk_keys))
        w = 0.25
        for idx, (m, col, lbl) in enumerate([
            ("static", "#d62728", "Static Union"),
            ("ltw_entropy_only", "#ff7f0e", "LTW + Static Vis"),
            ("cm_ltw", "#1f77b4", "CM-LTW (Ours)"),
        ]):
            vals = [jdata[m][k] * 100.0 for k, _ in atk_keys]
            ax1.bar(x + (idx - 1) * w, vals, w, color=col, label=lbl)
        ax1.set_xticks(x)
        ax1.set_xticklabels([lbl for _, lbl in atk_keys], fontsize=9)
        ax1.set_ylabel("Šidák TPR @ 1% FPR (%)")
        ax1.set_ylim(0, 112)
        ax1.set_title("Joint Multimodal Attack Robustness (Janus-Pro-7B)")
        ax1.legend(fontsize=9, loc="lower left")

        abl_labels = {
            "full_cm_ltw_tuned": "Full CM-LTW",
            "abl_no_cross_signals": "w/o Cross Sig",
            "abl_fixed_weights": "Fixed Weights",
            "abl_unnorm_mgda": "Unnorm MGDA",
            "abl_no_asym_mask": "w/o Asym Mask",
        }
        names = [abl_labels.get(a["variant"], a["variant"]) for a in adata]
        sp_vals = [a["splice_auroc"] * 100.0 for a in adata]
        colors = ["#1f77b4"] + ["#7f7f7f"] * (len(names) - 1)
        ax2.barh(names[::-1], sp_vals[::-1], color=colors[::-1])
        ax2.set_xlabel("Cross-Source Splice Detection AUROC (%)")
        ax2.set_xlim(70, 100)
        ax2.set_title("Ablation Study: Cross-Modal Provenance Binding")
        for i, v in enumerate(sp_vals[::-1]):
            ax2.text(v + 0.4, i, f"{v:.1f}%", va="center", fontsize=9)

        fig.tight_layout()
        fig.savefig(fig_dir / "fig3_joint_attacks_and_ablation.png")
        plt.close(fig)

    print(f"Figures saved to {fig_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
