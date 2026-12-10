"""N=200 (100 MS-COCO + 100 ChartQA) evaluation of L1-mean normalization + foreground floor (p_v >= 0.70).

Reuses the exact texts, fixed_z0, no_wm reference images, and no_wm/fixed dense-grid results from
outputs/attack_sweep so the comparison against fixed and no_wm is strictly paired and avoids redundant runs.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageFilter

from cmltw.attacks.image_attacks import add_gaussian_noise, center_or_random_crop, jpeg_compress
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import (
    CalibratedMaxStoufferDetector,
    compute_visual_fm_z_scores,
    compute_visual_fm_z_scores_sync,
)
from cmltw.eval import compute_auroc_and_tpr_at_fpr
from cmltw.selector.network import CrossModalSelector
from cmltw.watermark import DualLayerKeyManager, VisualFMInjector
from diagnose_showo2_fm import compute_spatial_fidelity
from run_stage_b2_joint_eval import _sync_z_to_equiv_z
from run_stage_d1_large200 import build_public_200_suite, compute_lpips_batch

DENSE_GRID = tuple(round(a, 2) for a in np.arange(1.0, 0.299, -0.05))
ATTACKS = [
    ("clean", lambda im, s: im.copy(), False),
    ("jpeg50", lambda im, s: jpeg_compress(im, 50), False),
    ("jpeg15", lambda im, s: jpeg_compress(im, 15), False),
    ("noise08", lambda im, s: add_gaussian_noise(im, sigma=0.08, seed=s), False),
    ("resize25", lambda im, s: im.resize((max(8, im.size[0] // 4), max(8, im.size[1] // 4)), Image.BICUBIC).resize(im.size, Image.BICUBIC), False),
    ("blur2", lambda im, s: im.convert("RGB").filter(ImageFilter.GaussianBlur(radius=2.0)), False),
    ("crop75", lambda im, s: center_or_random_crop(im, 0.75, seed=s), True),
    ("crop50", lambda im, s: center_or_random_crop(im, 0.50, seed=s), True),
    ("crop30", lambda im, s: center_or_random_crop(im, 0.30, seed=s), True),
    ("crop50_jpeg50", lambda im, s: jpeg_compress(center_or_random_crop(im, 0.50, seed=s), 50), True),
]


def _load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _dump_json(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default="outputs/attack_sweep")
    ap.add_argument("--out-dir", default="outputs/attack_sweep_l1f70")
    ap.add_argument("--batch-size-gen", type=int, default=8)
    ap.add_argument("--batch-size-inv", type=int, default=12)
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    base_dir = Path(args.base_dir)
    out = Path(args.out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "zv").mkdir(parents=True, exist_ok=True)

    suite = build_public_200_suite(coco_json=Path("data/coco/captions_500.json"), n_coco=100, n_chartqa=100)
    n = len(suite)
    texts = _load_json(base_dir / "texts.json")
    gen_meta_base = _load_json(base_dir / "gen_meta.json")
    ref_var_median = float(gen_meta_base["no_wm"]["ref_var_median"])
    txt_ltw = texts["ltw_cal"]
    img_prompts = [it["image_prompt"] for it in suite]
    prec_texts = [x["txt"] for x in txt_ltw]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc = yaml.safe_load(open("configs/selector_mgda.yaml", "r", encoding="utf-8"))["selector"]
    selector = CrossModalSelector(
        text_input_dim=int(sc.get("text_input_dim", 13)), text_hidden_dim=int(sc.get("text_hidden_dim", 128)),
        vis_channels=int(sc.get("vis_channels", 32)), spatial_blur_kernel=int(sc.get("spatial_blur_kernel", 5)),
        spatial_blur_sigma=float(sc.get("spatial_blur_sigma", 1.2)),
        inference_temperature=float(sc.get("inference_temperature", 0.7)),
        use_gumbel_inference=bool(sc.get("use_gumbel_inference", True)),
    ).to(device)
    selector.load_state_dict(torch.load("outputs/checkpoints/show_o2_b1/selector.pt", map_location=device, weights_only=True))
    selector.eval()

    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)
    km = DualLayerKeyManager(master_key=b"cm-ltw-attack-sweep-key")
    vis_inj = VisualFMInjector(km, gamma_vis=0.25, orthogonal_channels=True, bind_channel_frac=0.375)

    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    fixed_z0 = torch.randn((n, adapter.image_latent_dim, h_lat, w_lat),
                           generator=torch.Generator(device="cpu").manual_seed(2026), dtype=torch.float32)

    # (name, adapt, gain_min, gain_max)
    systems = [
        ("spatial_l1_f70", False, 1.0, 1.0),
        ("adaptive_l1_f70", True, 0.82, 1.30),
    ]
    meta_p = out / "gen_meta.json"
    meta = _load_json(meta_p) if meta_p.exists() else {}

    # 1. Image generation
    for sys_name, adapt, gmin, gmax in systems:
        d = out / "images" / sys_name
        d.mkdir(parents=True, exist_ok=True)
        if sys_name in meta and all((d / f"{it['sample_id']}.png").exists() for it in suite):
            continue
        t0 = time.time()
        gains, vars_ = [], []
        for s in range(0, n, args.batch_size_gen):
            e = min(n, s + args.batch_size_gen)
            res = adapter.generate_image_batch_selective(
                image_prompts=img_prompts[s:e], preceding_texts=prec_texts[s:e],
                wm_mode="mid_velocity", vis_injector=vis_inj, key_manager=km, selector=selector,
                init_noise=fixed_z0[s:e], mid_start_step=4, mid_end_step=14,
                preserve_energy=True, r_text_values=[txt_ltw[i]["r_text_eff"] for i in range(s, e)],
                spatial_contrast_gamma=1.5, exact_rms=True, invertibility_weight=True,
                adaptive_gain_ref=ref_var_median if adapt else None,
                gain_min=gmin, gain_max=gmax, p_v_floor=0.70, norm_mode="l1",
            )
            for j, r in enumerate(res):
                r["image"].save(d / f"{suite[s + j]['sample_id']}.png")
                gains.append(float(r["applied_gain"]))
                vars_.append(float(r["x1_raw_var"]))
            torch.cuda.empty_cache()
        meta[sys_name] = {"gains": gains, "vars": vars_}
        _dump_json(meta_p, meta)
        print(f"[L1F70-200] images {sys_name} done in {time.time()-t0:.1f}s (mean gain {np.mean(gains):.3f})", flush=True)

    # 2. Fidelity vs no_wm reference
    fp = out / "fidelity.json"
    if fp.exists():
        fid = _load_json(fp)
    else:
        import lpips
        lp_fn = lpips.LPIPS(net="alex").to(device).eval()
        ref_imgs = [Image.open(base_dir / "images" / "no_wm" / f"{it['sample_id']}.png").convert("RGB") for it in suite]
        ref_cfgs = torch.load(base_dir / "cfg_maps_no_wm.pt")
        fid = {}
        for sys_name, *_ in systems:
            imgs = [Image.open(out / "images" / sys_name / f"{it['sample_id']}.png").convert("RGB") for it in suite]
            lv = compute_lpips_batch(lp_fn, imgs, ref_imgs, device=device, batch_size=16)
            fl = [compute_spatial_fidelity(ref_imgs[i], imgs[i], ref_cfgs[i]) for i in range(n)]
            fid[sys_name] = [{"lpips": lv[i], **fl[i]} for i in range(n)]
        _dump_json(fp, fid)

    # 3. Attack inversion & scoring
    for atk_name, fn, sync in ATTACKS:
        for sys_name, *_ in systems:
            cp = out / "zv" / f"{sys_name}__{atk_name}.json"
            if cp.exists():
                continue
            t0 = time.time()
            base = [Image.open(out / "images" / sys_name / f"{it['sample_id']}.png").convert("RGB") for it in suite]
            imgs = [fn(im, 700 + i) for i, im in enumerate(base)]
            recs = []
            for s in range(0, n, args.batch_size_inv):
                e = min(n, s + args.batch_size_inv)
                z0 = adapter.invert_image_batch(imgs[s:e], img_prompts[s:e], steps=15)
                for j in range(e - s):
                    i = s + j
                    lat = z0[j : j + 1].to(adapter.device)
                    zv, zb = compute_visual_fm_z_scores(lat, prec_texts[i], km, orthogonal_channels=True, bind_channel_frac=0.375)
                    rec = {"zv": float(zv), "zb": float(zb)}
                    if sync:
                        zs, _, tm = compute_visual_fm_z_scores_sync(
                            lat, prec_texts[i], km, orthogonal_channels=True, bind_channel_frac=0.375, area_scales=DENSE_GRID
                        )
                        rec["zv_equiv"] = float(_sync_z_to_equiv_z(zs, tm))
                    else:
                        rec["zv_equiv"] = float(zv)
                    if atk_name in ("clean", "jpeg50"):
                        _, zb_sp = compute_visual_fm_z_scores(lat, prec_texts[(i + 37) % n], km, orthogonal_channels=True, bind_channel_frac=0.375)
                        rec["zb_spliced"] = float(zb_sp)
                    recs.append(rec)
                torch.cuda.empty_cache()
            _dump_json(cp, recs)
            print(f"[L1F70-200] {atk_name:14s} {sys_name:16s} done in {time.time()-t0:.0f}s "
                  f"(mean zv_equiv {np.mean([r['zv_equiv'] for r in recs]):.2f})", flush=True)

    # 4. Compare against paired no_wm & fixed baselines (with dense_to_0.3 for crops!)
    det = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    th = det.threshold
    doms = np.array([it["domain"] for it in suite])
    masks = {"all": np.ones(n, bool), "coco_nat": doms == "coco_nat", "chartqa_sci": doms == "chartqa_sci"}
    dense_base = _load_json(base_dir / "dense_grid_eval.json")
    fid_base = _load_json(base_dir / "fidelity.json")
    zt_rew1_ltw = np.array([x["z_t"]["rew1"] for x in texts["ltw_cal"]])
    zt_rew1_nowm = np.array([x["z_t"]["rew1"] for x in texts["no_wm"]])

    summary = {"n": n, "threshold": round(th, 4), "fidelity": {}, "joint_rew1": {}, "splice_auroc": {}}
    # Fidelity summary for fixed + new systems
    for sname, f_list, g_list in [
        ("fixed", fid_base["fixed"], gen_meta_base["fixed"]["gains"]),
        ("spatial_l1_f70", fid["spatial_l1_f70"], meta["spatial_l1_f70"]["gains"]),
        ("adaptive_l1_f70", fid["adaptive_l1_f70"], meta["adaptive_l1_f70"]["gains"]),
    ]:
        g_arr = np.array(g_list)
        summary["fidelity"][sname] = {
            dn: {
                "lpips": round(float(np.mean([f_list[i]["lpips"] for i in np.where(mk)[0]])), 4),
                "fg_ssim": round(float(np.mean([f_list[i]["fg_ssim"] for i in np.where(mk)[0]])), 4),
                "psnr": round(float(np.mean([f_list[i]["psnr"] for i in np.where(mk)[0]])), 2),
                "gain": round(float(g_arr[mk].mean()), 3),
            } for dn, mk in masks.items()
        }

    for sname in ("no_wm", "fixed", "spatial_l1_f70", "adaptive_l1_f70"):
        summary["joint_rew1"][sname] = {}
        summary["splice_auroc"][sname] = {}
        zt = zt_rew1_nowm if sname == "no_wm" else zt_rew1_ltw
        for atk_name, _, sync in ATTACKS:
            if sname in ("no_wm", "fixed"):
                if sync:
                    summary["joint_rew1"][sname][atk_name] = dense_base["rate"]["dense_to_0.3"][sname][atk_name]["joint_rew1"]
                    continue
                zr = _load_json(base_dir / "zv" / f"{sname}__{atk_name}.json")
            else:
                zr = _load_json(out / "zv" / f"{sname}__{atk_name}.json")
            zv = np.array([r["zv_equiv"] for r in zr])
            s_arr = np.array([det.score(float(zt[i]), float(zv[i]), 0.0).s_final for i in range(n)])
            summary["joint_rew1"][sname][atk_name] = {dn: round(float((s_arr[mk] > th).mean()), 4) for dn, mk in masks.items()}
            if "zb_spliced" in zr[0]:
                a, _, _ = compute_auroc_and_tpr_at_fpr([r["zb"] for r in zr], [r["zb_spliced"] for r in zr], target_fpr=0.05)
                summary["splice_auroc"][sname][atk_name] = round(float(a), 4)

    summary["elapsed_s"] = round(time.time() - t_all, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== N=200 joint_rew1 (all domains, dense_to_0.3 for crops) ===")
    print(f"{'attack':14s}{'no_wm':>10s}{'fixed':>10s}{'spat_l1f70':>12s}{'adap_l1f70':>12s}")
    for atk_name, _, _ in ATTACKS:
        vals = [summary["joint_rew1"][s][atk_name]["all"] for s in ("no_wm", "fixed", "spatial_l1_f70", "adaptive_l1_f70")]
        print(f"{atk_name:14s}" + "".join(f"{v:11.3f}" for v in vals))
    print("\n=== Fidelity ===")
    print(json.dumps(summary["fidelity"], indent=2))
    print(f"[L1F70-200] Done in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
