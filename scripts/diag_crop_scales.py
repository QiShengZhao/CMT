"""Diagnostic: is crop failure due to lost watermark or to the coarse sync search grid?
Uses saved attack_sweep images (fixed / no_wm), re-inverts a small subset, and scores per crop-area hypothesis.
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cmltw.attacks.image_attacks import center_or_random_crop
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import compute_visual_fm_z_scores_sync
from cmltw.watermark import DualLayerKeyManager
from run_stage_b2_joint_eval import _sync_z_to_equiv_z
from run_stage_d1_large200 import build_public_200_suite

out = Path("outputs/attack_sweep")
suite = build_public_200_suite(coco_json=Path("data/coco/captions_500.json"), n_coco=100, n_chartqa=100)
texts = json.loads((out / "texts.json").read_text(encoding="utf-8"))
km = DualLayerKeyManager(master_key=b"cm-ltw-attack-sweep-key")
adapter = ShowO2Adapter(num_inference_steps=20)
adapter.load(eager_attention=False)

idx = list(range(0, 24)) + list(range(100, 124))
areas = [1.0, 0.9, 0.75, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2]
res = {}
for sys_name, kind in [("fixed", "ltw_cal"), ("no_wm", "no_wm")]:
    for crop_area in [0.75, 0.5, 0.3]:
        imgs, prompts, prec = [], [], []
        for i in idx:
            im = Image.open(out / "images" / sys_name / f"{suite[i]['sample_id']}.png").convert("RGB")
            imgs.append(center_or_random_crop(im, area_ratio=crop_area, seed=700 + i))
            prompts.append(suite[i]["image_prompt"])
            prec.append(texts[kind][i]["txt"])
        per_scale = {a: [] for a in areas}
        for s in range(0, len(idx), 12):
            z0 = adapter.invert_image_batch(imgs[s : s + 12], prompts[s : s + 12], steps=15)
            for j in range(z0.shape[0]):
                lat = z0[j : j + 1].to(adapter.device)
                for a in areas:
                    z, _, m = compute_visual_fm_z_scores_sync(lat, prec[s + j], km, orthogonal_channels=True, bind_channel_frac=0.375, area_scales=(a,))
                    per_scale[a].append(_sync_z_to_equiv_z(z, m))
            torch.cuda.empty_cache()
        res[f"{sys_name}_crop{crop_area}"] = {str(a): round(float(np.mean(v)), 2) for a, v in per_scale.items()}
        print(sys_name, "crop_area", crop_area, "mean equiv-z per searched scale:", res[f"{sys_name}_crop{crop_area}"], flush=True)
(out / "diag_crop_scales.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("latent shape", tuple(z0.shape), "threshold ~2.71")
