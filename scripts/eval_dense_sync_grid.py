"""Offline evaluation of crop-sync detector variants on cached inverted latents.

Variants differ only in the searched crop-area grid. For every variant the per-image statistic is the
Sidak-equivalent single-test z over all hypotheses (all scales x all valid offsets), then fed to the same
Max-Stouffer detector (text channel = clean / rew1 / rew2). FPR is measured empirically on no_wm latents
under the SAME attack and SAME detector, so any threshold inflation / null drift is visible.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch

from cmltw.detection import CalibratedMaxStoufferDetector, compute_visual_fm_z_scores_sync
from cmltw.watermark import DualLayerKeyManager
from run_attack_sweep import SYSTEMS, TEXT_ATTACKS
from run_stage_b2_joint_eval import _sync_z_to_equiv_z
from run_stage_d1_large200 import build_public_200_suite

out = Path("outputs/attack_sweep")
ATTACKS = ["crop75", "crop50", "crop30", "crop50_jpeg50"]
GRIDS = {
    "coarse_3 (current)": (1.0, 0.75, 0.50),
    "dense_to_0.5": tuple(round(a, 2) for a in np.arange(1.0, 0.499, -0.05)),
    "dense_to_0.3": tuple(round(a, 2) for a in np.arange(1.0, 0.299, -0.05)),
    "dense_to_0.2": tuple(round(a, 2) for a in np.arange(1.0, 0.199, -0.05)),
}

suite = build_public_200_suite(coco_json=Path("data/coco/captions_500.json"), n_coco=100, n_chartqa=100)
texts = json.loads((out / "texts.json").read_text(encoding="utf-8"))
km = DualLayerKeyManager(master_key=b"cm-ltw-attack-sweep-key")
det = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
th = det.threshold
doms = np.array([it["domain"] for it in suite])
masks = {"all": np.ones(len(suite), bool), "coco_nat": doms == "coco_nat", "chartqa_sci": doms == "chartqa_sci"}
kind_of = {s[0]: s[1] for s in SYSTEMS}

res = {"threshold": th, "grids": {k: list(v) for k, v in GRIDS.items()}, "rate": {}}
for gname, grid in GRIDS.items():
    res["rate"][gname] = {}
    for sys_name, *_ in SYSTEMS:
        kind = kind_of[sys_name]
        zt = {a: np.array([x["z_t"][a] for x in texts[kind]]) for a in TEXT_ATTACKS}
        res["rate"][gname][sys_name] = {}
        for atk in ATTACKS:
            p = out / "latents" / f"{sys_name}__{atk}.pt"
            if not p.exists():
                continue
            lats = torch.load(p).float()
            zeq = []
            for i in range(lats.shape[0]):
                z, _, m = compute_visual_fm_z_scores_sync(
                    lats[i : i + 1], texts[kind][i]["txt"], km, orthogonal_channels=True,
                    bind_channel_frac=0.375, area_scales=grid)
                zeq.append(_sync_z_to_equiv_z(z, m))
            zeq = np.array(zeq)
            cell = {"image_only": {dn: round(float((zeq[mk] > th).mean()), 4) for dn, mk in masks.items()}}
            for ta in ("clean", "rew1"):
                s = np.array([det.score(float(zt[ta][i]), float(zeq[i]), 0.0).s_final for i in range(len(suite))])
                cell[f"joint_{ta}"] = {dn: round(float((s[mk] > th).mean()), 4) for dn, mk in masks.items()}
            res["rate"][gname][sys_name][atk] = cell
        print(gname, sys_name, {a: res["rate"][gname][sys_name][a]["joint_rew1"]["all"] for a in res["rate"][gname][sys_name]}, flush=True)

(out / "dense_grid_eval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("\n=== joint (rew1) detection, all domains | threshold", round(th, 3))
for gname in GRIDS:
    print("\n--", gname, "M-grid:", len(GRIDS[gname]), "scales")
    print(f"{'attack':16s}" + "".join(f"{s[0]:>13s}" for s in SYSTEMS))
    for atk in ATTACKS:
        row = [res["rate"][gname][s[0]].get(atk, {}).get("joint_rew1", {}).get("all") for s in SYSTEMS]
        print(f"{atk:16s}" + "".join(f"{('-' if v is None else format(v, '.3f')):>13s}" for v in row))
