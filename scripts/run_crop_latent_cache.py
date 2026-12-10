"""Invert crop-type attacked images and cache the recovered latents (fp16) so detector variants can be
evaluated offline without re-inverting."""
import argparse
import time
from pathlib import Path

import torch
from PIL import Image

from cmltw.backbones.showo2_adapter import ShowO2Adapter
from run_attack_sweep import IMAGE_ATTACKS, SYSTEMS
from run_stage_d1_large200 import build_public_200_suite

KEEP = ["crop75", "crop50", "crop30", "crop50_jpeg50"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="outputs/attack_sweep")
    ap.add_argument("--coco-json", default="data/coco/captions_500.json")
    ap.add_argument("--batch-size-inv", type=int, default=12)
    ap.add_argument("--invert-steps", type=int, default=15)
    args = ap.parse_args()
    out = Path(args.out_dir)
    (out / "latents").mkdir(exist_ok=True)
    suite = build_public_200_suite(coco_json=Path(args.coco_json), n_coco=100, n_chartqa=100)
    prompts = [it["image_prompt"] for it in suite]
    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)
    fns = {n: f for n, f, _ in IMAGE_ATTACKS}
    for atk in KEEP:
        for sys_name, *_ in SYSTEMS:
            p = out / "latents" / f"{sys_name}__{atk}.pt"
            if p.exists():
                continue
            t0 = time.time()
            imgs = []
            for i, it in enumerate(suite):
                im = Image.open(out / "images" / sys_name / f"{it['sample_id']}.png").convert("RGB")
                imgs.append(fns[atk](im, 700 + i))
            lats = []
            for s in range(0, len(suite), args.batch_size_inv):
                z0 = adapter.invert_image_batch(imgs[s : s + args.batch_size_inv], prompts[s : s + args.batch_size_inv], steps=args.invert_steps)
                lats.append(z0.detach().float().cpu().half())
                torch.cuda.empty_cache()
            torch.save(torch.cat(lats, 0), p)
            print(f"[Cache] {atk:14s} {sys_name:12s} saved in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
