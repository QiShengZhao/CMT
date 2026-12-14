"""Generate Fig. 5: Unbiased near-median qualitative comparison grid (4 x 6) on Show-o2-1.5B.

Samples are selected strictly by near-median LPIPS of funi_plus_adap_l1f70 in each domain
(2 MS-COCO + 2 ChartQA) from outputs/unified_v3_200 to avoid cherry-picking.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from run_adaptive_bg_attack_200 import apply_white_bg_attack

SAMPLES = [
    (80, "coco_080", "MS-COCO #80\n(Natural)"),
    (39, "coco_039", "MS-COCO #39\n(Natural)"),
    (139, "cqa_0039", "ChartQA #39\n(Chart/Text)"),
    (198, "cqa_0098", "ChartQA #98\n(Chart/Text)"),
]


def main():
    v3 = Path("outputs/unified_v3_200")
    fid_ours = json.loads((v3 / "fidelity.json").read_text(encoding="utf-8"))["per_sys"]["funi_plus_adap_l1f70"]["rows"]
    fid_ext = json.loads((v3 / "external_baselines" / "fidelity.json").read_text(encoding="utf-8"))["per_sys"]
    zv_white = json.loads((v3 / "zv" / "funi_plus_adap_l1f70__adv_white_bg.json").read_text(encoding="utf-8"))
    ref_cfgs = torch.load(v3 / "cfg_maps_no_wm.pt", map_location="cpu")

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.5,
    })

    fig, axes = plt.subplots(4, 6, figsize=(15.5, 11.2), dpi=300)
    col_titles = [
        "No Watermark (Ref)",
        "Tree-Ring (NeurIPS'23)",
        "Gaussian Shading (CVPR'24)",
        "CM-LTW (Ours, L1+f70)",
        "3x |Ours - Ref|",
        "White-Box BG Attack (Ours)",
    ]

    for r_idx, (idx, sid, row_lbl) in enumerate(SAMPLES):
        im_ref = Image.open(v3 / "images" / "no_wm" / f"{sid}.png").convert("RGB")
        im_tr = Image.open(v3 / "external_baselines" / "images" / "tree_ring" / f"{sid}.png").convert("RGB")
        im_gs = Image.open(v3 / "external_baselines" / "images" / "gaussian_shading" / f"{sid}.png").convert("RGB")
        im_ours = Image.open(v3 / "images" / "funi_plus_adap_l1f70" / f"{sid}.png").convert("RGB")
        im_adv = apply_white_bg_attack(im_ours, ref_cfgs[idx], seed=850 + idx)

        arr_ref = np.asarray(im_ref, dtype=np.float32)
        arr_ours = np.asarray(im_ours, dtype=np.float32)
        diff_3x = np.clip(np.abs(arr_ours - arr_ref) * 3.0, 0, 255).astype(np.uint8)

        tr_row = fid_ext["tree_ring"]["rows"][idx]
        gs_row = fid_ext["gaussian_shading"]["rows"][idx]
        ours_row = fid_ours[idx]
        zv_val = zv_white[idx]["zv"]

        panels = [
            (im_ref, "Seed=2026 baseline"),
            (im_tr, f"LPIPS={tr_row['lpips']:.3f} | FG={tr_row['fg_ssim']:.3f}"),
            (im_gs, f"LPIPS={gs_row['lpips']:.3f} | FG={gs_row['fg_ssim']:.3f}"),
            (im_ours, f"LPIPS={ours_row['lpips']:.3f} | FG={ours_row['fg_ssim']:.3f}"),
            (diff_3x, "Max preserved on FG/text"),
            (im_adv, f"60% BG degraded | Zv={zv_val:.1f}"),
        ]

        for c_idx, (img_data, sub_txt) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            ax.imshow(img_data)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CCCCCC" if c_idx != 3 else "#1F77B4")
                sp.set_linewidth(0.8 if c_idx != 3 else 1.8)
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=9.5, fontweight="bold", pad=6)
            if c_idx == 0:
                ax.set_ylabel(row_lbl, fontsize=9.0, fontweight="bold", labelpad=6)
            ax.set_xlabel(sub_txt, fontsize=8.0, labelpad=3)

    fig.suptitle(
        "Unbiased Near-Median Qualitative Comparison on Show-o2-1.5B (N=200 Paired Suite)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.968], h_pad=1.0, w_pad=0.6)

    out_dir = Path("docs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig5_qualitative_comparison.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig5_qualitative_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("[Fig5] Saved docs/figures/fig5_qualitative_comparison.{pdf,png}", flush=True)


if __name__ == "__main__":
    main()
