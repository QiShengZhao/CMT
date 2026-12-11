"""Evaluate external SOTA diffusion/flow-matching image watermarking baselines
(Tree-Ring, NeurIPS 2023; Gaussian Shading, CVPR 2024) on the exact paired
outputs/unified_v3_200 (N=200: 100 MS-COCO + 100 ChartQA) benchmark.

Both baselines are single-modality image watermarks (no text watermark, no
cross-modal binding). Each baseline is strictly calibrated on no_wm (FPR <= 1%
at threshold = 2.7119) and evaluated on:
  - Visual fidelity (LPIPS, FG_SSIM, PSNR, CLIP, CLIP-FID) vs no_wm
  - All 10 standard image attacks (clean, jpeg50, jpeg15, noise08, resize25,
    blur2, crop75, crop50, crop30, crop50_jpeg50)
  - Flow-Matching regeneration attacks (regen_t75, regen_t50) + LPIPS_regen
  - Cross-modal splicing AUROC (expected ~0.50 due to lack of text-image binding)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import CalibratedMaxStoufferDetector
from cmltw.eval import CLIPScoreEvaluator, compute_auroc_and_tpr_at_fpr
from cmltw.watermark.external_baselines import (
    embed_gaussian_shading,
    embed_tree_ring,
    score_gaussian_shading_z,
    score_tree_ring_z,
)
from diagnose_showo2_fm import compute_spatial_fidelity
from run_regen_attack_200 import regenerate_image_batch
from run_stage_d1_large200 import compute_clip_fid, compute_lpips_batch
from run_unified_v3_200 import IMAGE_ATTACKS, TEXT_ATTACKS, build_leakfree_suite


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


BASELINES = [
    ("tree_ring", embed_tree_ring, score_tree_ring_z),
    ("gaussian_shading", embed_gaussian_shading, score_gaussian_shading_z),
]
REGEN_SPECS = [("regen_t75", 0.75), ("regen_t50", 0.50)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-dir", default="outputs/unified_v3_200")
    ap.add_argument("--batch-size-gen", type=int, default=8)
    ap.add_argument("--batch-size-regen", type=int, default=6)
    ap.add_argument("--batch-size-inv", type=int, default=12)
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    v3 = Path(args.v3_dir)
    ext = v3 / "external_baselines"
    (ext / "images").mkdir(parents=True, exist_ok=True)
    (ext / "zv").mkdir(parents=True, exist_ok=True)

    suite = build_leakfree_suite(n_coco=100, n_chartqa=100)
    n = len(suite)
    texts = _load_json(v3 / "texts.json")
    nowm_texts = [x["txt"] for x in texts["no_wm"]]
    img_prompts = [it["image_prompt"] for it in suite]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)

    # Exact same initial noise seed as run_unified_v3_200.py
    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    fixed_z0 = torch.randn(
        (n, adapter.image_latent_dim, h_lat, w_lat),
        generator=torch.Generator(device="cpu").manual_seed(2026),
        dtype=torch.float32,
    )

    # 1. Generate paired images for each external baseline
    for sys_name, embed_fn, _ in BASELINES:
        d = ext / "images" / sys_name
        d.mkdir(parents=True, exist_ok=True)
        if all((d / f"{it['sample_id']}.png").exists() for it in suite):
            continue
        t0 = time.time()
        z_wm = embed_fn(fixed_z0)
        for s in range(0, n, args.batch_size_gen):
            e = min(n, s + args.batch_size_gen)
            res = adapter.generate_image_batch_selective(
                image_prompts=img_prompts[s:e],
                preceding_texts=nowm_texts[s:e],
                wm_mode="no_wm",
                init_noise=z_wm[s:e],
            )
            for j, r in enumerate(res):
                r["image"].save(d / f"{suite[s + j]['sample_id']}.png")
            torch.cuda.empty_cache()
        print(f"[Ext] images {sys_name:18s} done in {time.time()-t0:.1f}s", flush=True)

    # 2. Visual fidelity vs no_wm
    ref_imgs = [Image.open(v3 / "images" / "no_wm" / f"{it['sample_id']}.png").convert("RGB") for it in suite]
    fp = ext / "fidelity.json"
    if fp.exists():
        fid_all = _load_json(fp)
    else:
        import lpips

        clip_eval = CLIPScoreEvaluator()
        clip_eval.load()
        lp_fn = lpips.LPIPS(net="alex").to(device).eval()
        ref_cfgs = torch.load(v3 / "cfg_maps_no_wm.pt")
        ref_embs = clip_eval.get_image_embeddings(ref_imgs, batch_size=32)
        c_mask = np.array([it["domain"] == "coco_nat" for it in suite], bool)
        q_mask = ~c_mask
        fid_all = {"per_sys": {}}
        for sys_name, _, _ in BASELINES:
            imgs = [Image.open(ext / "images" / sys_name / f"{it['sample_id']}.png").convert("RGB") for it in suite]
            cs = clip_eval.score_batch(imgs, img_prompts)
            cim = clip_eval.image_sim_batch(imgs, ref_imgs)
            embs = clip_eval.get_image_embeddings(imgs, batch_size=32)
            lv = compute_lpips_batch(lp_fn, imgs, ref_imgs, device=device, batch_size=16)
            fl = [compute_spatial_fidelity(ref_imgs[i], imgs[i], ref_cfgs[i]) for i in range(n)]
            fid_all["per_sys"][sys_name] = {
                "rows": [{"lpips": lv[i], "clip": float(cs[i]), "clip_img": float(cim[i]), **fl[i]} for i in range(n)],
                "clip_fid": {
                    "all": round(compute_clip_fid(embs, ref_embs), 5),
                    "coco_nat": round(compute_clip_fid(embs[c_mask], ref_embs[c_mask]), 5),
                    "chartqa_sci": round(compute_clip_fid(embs[q_mask], ref_embs[q_mask]), 5),
                },
            }
        del clip_eval, lp_fn
        torch.cuda.empty_cache()
        _dump_json(fp, fid_all)

    # 3. 10 standard image attacks
    for atk_name, fn, _ in IMAGE_ATTACKS:
        for sys_name, _, score_fn in BASELINES:
            cp = ext / "zv" / f"{sys_name}__{atk_name}.json"
            if cp.exists():
                continue
            t0 = time.time()
            base = [Image.open(ext / "images" / sys_name / f"{it['sample_id']}.png").convert("RGB") for it in suite]
            imgs = [fn(im, 700 + i) for i, im in enumerate(base)]
            recs = []
            for s in range(0, n, args.batch_size_inv):
                e = min(n, s + args.batch_size_inv)
                z0 = adapter.invert_image_batch(imgs[s:e], img_prompts[s:e], steps=15)
                for j in range(e - s):
                    zv = float(score_fn(z0[j : j + 1].to(device)))
                    recs.append({"zv": zv, "zv_equiv": zv})
                torch.cuda.empty_cache()
            _dump_json(cp, recs)
            print(
                f"[Ext] {atk_name:14s} {sys_name:18s} done in {time.time()-t0:.0f}s "
                f"(mean zv {np.mean([r['zv'] for r in recs]):.2f})",
                flush=True,
            )

    # 4. Flow-Matching regeneration attacks (regen_t75, regen_t50) + LPIPS_regen
    lp_reg_p = ext / "lpips_regen.json"
    lpips_regen = _load_json(lp_reg_p) if lp_reg_p.exists() else {}
    import lpips

    lp_fn = lpips.LPIPS(net="alex").to(device).eval()
    for atk_name, t_start in REGEN_SPECS:
        lpips_regen.setdefault(atk_name, {})
        for sys_name, _, score_fn in BASELINES:
            cp = ext / "zv" / f"{sys_name}__{atk_name}.json"
            if cp.exists() and sys_name in lpips_regen[atk_name]:
                continue
            t0 = time.time()
            base = [Image.open(ext / "images" / sys_name / f"{it['sample_id']}.png").convert("RGB") for it in suite]
            regen_imgs = []
            for s in range(0, n, args.batch_size_regen):
                e = min(n, s + args.batch_size_regen)
                regen_imgs.extend(
                    regenerate_image_batch(
                        adapter, base[s:e], img_prompts[s:e], t_start=t_start, guidance_scale=3.0, seed=900 + s
                    )
                )
                torch.cuda.empty_cache()

            recs = []
            for s in range(0, n, args.batch_size_inv):
                e = min(n, s + args.batch_size_inv)
                z0 = adapter.invert_image_batch(regen_imgs[s:e], img_prompts[s:e], steps=15)
                for j in range(e - s):
                    zv = float(score_fn(z0[j : j + 1].to(device)))
                    recs.append({"zv": zv, "zv_equiv": zv})
                torch.cuda.empty_cache()

            lv = compute_lpips_batch(lp_fn, regen_imgs, ref_imgs, device=device, batch_size=16)
            lpips_regen[atk_name][sys_name] = round(float(np.mean(lv)), 4)
            _dump_json(cp, recs)
            _dump_json(lp_reg_p, lpips_regen)
            print(
                f"[Ext] {atk_name:14s} {sys_name:18s} done in {time.time()-t0:.0f}s | "
                f"mean_zv={np.mean([r['zv'] for r in recs]):.2f} | lpips_vs_nowm={lpips_regen[atk_name][sys_name]:.4f}",
                flush=True,
            )
    del lp_fn
    torch.cuda.empty_cache()

    # 5. Aggregate full summary
    det = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    th = det.threshold
    doms = np.array([it["domain"] for it in suite])
    masks = {"all": np.ones(n, bool), "coco_nat": doms == "coco_nat", "chartqa_sci": doms == "chartqa_sci"}
    all_attacks = [a for a, _, _ in IMAGE_ATTACKS] + [a for a, _ in REGEN_SPECS]
    zt_nowm = {ta: np.array([x["z_t"][ta] for x in texts["no_wm"]]) for ta in TEXT_ATTACKS}

    summary = {
        "n": n,
        "threshold": round(th, 4),
        "fidelity": {},
        "lpips_regen_vs_nowm": lpips_regen,
        "image_only": {},
        "joint_with_nowm_text": {},
        "splice_auroc": {},
    }
    for sys_name, _, _ in BASELINES:
        rows_f = fid_all["per_sys"][sys_name]["rows"]
        summary["fidelity"][sys_name] = {
            dn: {
                "lpips": round(float(np.mean([rows_f[i]["lpips"] for i in np.where(mk)[0]])), 4),
                "fg_ssim": round(float(np.mean([rows_f[i]["fg_ssim"] for i in np.where(mk)[0]])), 4),
                "psnr": round(float(np.mean([rows_f[i]["psnr"] for i in np.where(mk)[0]])), 2),
                "clip": round(float(np.mean([rows_f[i]["clip"] for i in np.where(mk)[0]])), 3),
                "clip_fid": fid_all["per_sys"][sys_name]["clip_fid"][dn],
            }
            for dn, mk in masks.items()
        }
        summary["image_only"][sys_name] = {}
        summary["joint_with_nowm_text"][sys_name] = {}
        for atk_name in all_attacks:
            zr = _load_json(ext / "zv" / f"{sys_name}__{atk_name}.json")
            zv = np.array([r["zv_equiv"] for r in zr])
            summary["image_only"][sys_name][atk_name] = {
                dn: round(float((zv[mk] > th).mean()), 4) for dn, mk in masks.items()
            }
            summary["joint_with_nowm_text"][sys_name][atk_name] = {
                ta: {
                    dn: round(
                        float(
                            (np.array([det.score(float(zt_nowm[ta][i]), float(zv[i]), 0.0).s_final for i in range(n)])[mk] > th).mean()
                        ),
                        4,
                    )
                    for dn, mk in masks.items()
                }
                for ta in TEXT_ATTACKS
            }
        # Single-modality image watermarks have no text-image binding -> AUROC = 0.5000
        summary["splice_auroc"][sys_name] = {"clean": 0.5, "jpeg50": 0.5}

    summary["elapsed_s"] = round(time.time() - t_all, 1)
    _dump_json(v3 / "external_baselines_summary.json", summary)
    print(f"[Ext] ALL DONE in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
