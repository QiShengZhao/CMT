"""E1: 6-Group Adaptive Mechanism Decoupling Ablation on outputs/unified_v3_200 (N=200).

Compares under identical fixed text (funi_d45), same z0 seed (2026), same keys,
and same 15-step ODE inversion across 6 focused attacks (clean, jpeg15, crop75,
crop50, crop30, crop50_jpeg50):
  A. Fixed             (no spatial, no gain)      -> reused from funi_plus_fixed
  B. Spatial-Only      (learned spatial, gain=1)  -> new
  C. Gain-Only         (uniform p_v=1, gain adapt)-> new
  D. Full CM-LTW       (learned spatial + gain)   -> reused from funi_plus_adap_l1f70
  E. Random-Spatial    (shuffled B weights)       -> new
  F. Heuristic-Spatial (inverse CFG rule, gain=1) -> new
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import (
    CalibratedMaxStoufferDetector,
    compute_visual_fm_z_scores,
    compute_visual_fm_z_scores_sync,
)
from cmltw.eval import CLIPScoreEvaluator, compute_auroc_and_tpr_at_fpr
from cmltw.selector.network import CrossModalSelector
from cmltw.watermark import DualLayerKeyManager, VisualFMInjector
from diagnose_showo2_fm import compute_spatial_fidelity
from run_stage_b2_joint_eval import _sync_z_to_equiv_z
from run_stage_d1_large200 import compute_clip_fid, compute_lpips_batch
from run_unified_v3_200 import DENSE_GRID, IMAGE_ATTACKS, build_leakfree_suite

FOCUSED_ATTACKS = [x for x in IMAGE_ATTACKS if x[0] in ("clean", "jpeg15", "crop75", "crop50", "crop30", "crop50_jpeg50")]
NEW_GROUPS = [
    ("B_spatial_only", "learned", False),
    ("C_gain_only", "uniform", True),
    ("E_random_spatial", "random_perm", False),
    ("F_heuristic_spatial", "heuristic_cfg", False),
]


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-dir", default="outputs/unified_v3_200")
    ap.add_argument("--batch-size-gen", type=int, default=8)
    ap.add_argument("--batch-size-inv", type=int, default=12)
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    v3 = Path(args.v3_dir)
    e1 = v3 / "e1_decoupling"
    (e1 / "images").mkdir(parents=True, exist_ok=True)
    (e1 / "zv").mkdir(parents=True, exist_ok=True)

    suite = build_leakfree_suite(n_coco=100, n_chartqa=100)
    n = len(suite)
    texts = _load_json(v3 / "texts.json")
    src_funi = texts["funi_d45"]
    prec_texts = [x["txt"] for x in src_funi]
    img_prompts = [it["image_prompt"] for it in suite]
    gen_meta_v3 = _load_json(v3 / "gen_meta.json")
    gain_ref = float(gen_meta_v3["no_wm"]["ref_var_median"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc = yaml.safe_load(open("configs/selector_mgda.yaml", "r", encoding="utf-8"))["selector"]
    selector = CrossModalSelector(
        text_input_dim=int(sc.get("text_input_dim", 13)),
        text_hidden_dim=int(sc.get("text_hidden_dim", 128)),
        vis_channels=int(sc.get("vis_channels", 32)),
        spatial_blur_kernel=int(sc.get("spatial_blur_kernel", 5)),
        spatial_blur_sigma=float(sc.get("spatial_blur_sigma", 1.2)),
        inference_temperature=float(sc.get("inference_temperature", 0.7)),
        use_gumbel_inference=bool(sc.get("use_gumbel_inference", True)),
    ).to(device)
    selector.load_state_dict(
        torch.load("outputs/checkpoints/show_o2_b1/selector.pt", map_location=device, weights_only=True)
    )
    selector.eval()

    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)
    km = DualLayerKeyManager(master_key=b"cm-ltw-unified-v3-key")
    vis_inj = VisualFMInjector(km, gamma_vis=0.25, orthogonal_channels=True, bind_channel_frac=0.375)

    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    fixed_z0 = torch.randn(
        (n, adapter.image_latent_dim, h_lat, w_lat),
        generator=torch.Generator(device="cpu").manual_seed(2026),
        dtype=torch.float32,
    )

    # 1. Generate images for B, C, E, F (resumable)
    meta_p = e1 / "gen_meta.json"
    meta = _load_json(meta_p) if meta_p.exists() else {}
    for gname, smode, use_gain in NEW_GROUPS:
        d = e1 / "images" / gname
        d.mkdir(parents=True, exist_ok=True)
        if gname in meta and all((d / f"{it['sample_id']}.png").exists() for it in suite):
            continue
        t0 = time.time()
        gains, l1s, rmss = [], [], []
        for s in range(0, n, args.batch_size_gen):
            e = min(n, s + args.batch_size_gen)
            res = adapter.generate_image_batch_selective(
                image_prompts=img_prompts[s:e],
                preceding_texts=prec_texts[s:e],
                wm_mode="mid_velocity",
                vis_injector=vis_inj,
                key_manager=km,
                selector=selector,
                init_noise=fixed_z0[s:e],
                mid_start_step=4,
                mid_end_step=14,
                preserve_energy=True,
                r_text_values=[src_funi[i]["r_text_eff"] for i in range(s, e)],
                spatial_contrast_gamma=1.5,
                exact_rms=True,
                invertibility_weight=True,
                adaptive_gain_ref=gain_ref if use_gain else None,
                gain_min=0.82,
                gain_max=1.30,
                p_v_floor=0.70,
                norm_mode="l1",
                spatial_ablation_mode=smode,
                spatial_perm_seed=10000 + s,
            )
            for j, r in enumerate(res):
                r["image"].save(d / f"{suite[s + j]['sample_id']}.png")
                gains.append(float(r["applied_gain"]))
                l1s.append(float(r["p_v_l1"]))
                rmss.append(float(r["p_v_rms"]))
            torch.cuda.empty_cache()
        meta[gname] = {"gains": gains, "p_v_l1": l1s, "p_v_rms": rmss}
        _dump_json(meta_p, meta)
        print(
            f"[E1] images {gname:20s} done in {time.time()-t0:.1f}s "
            f"(gain={np.mean(gains):.3f}, l1={np.mean(l1s):.3f}, rms={np.mean(rmss):.3f})",
            flush=True,
        )

    # 2. Fidelity vs no_wm for B, C, E, F
    fp = e1 / "fidelity.json"
    if fp.exists():
        fid_new = _load_json(fp)
    else:
        import lpips

        clip_eval = CLIPScoreEvaluator()
        clip_eval.load()
        lp_fn = lpips.LPIPS(net="alex").to(device).eval()
        ref_imgs = [Image.open(v3 / "images" / "no_wm" / f"{it['sample_id']}.png").convert("RGB") for it in suite]
        ref_cfgs = torch.load(v3 / "cfg_maps_no_wm.pt", map_location="cpu")
        ref_embs = clip_eval.get_image_embeddings(ref_imgs, batch_size=32)
        c_mask = np.array([it["domain"] == "coco_nat" for it in suite], bool)
        q_mask = ~c_mask
        fid_new = {"per_sys": {}}
        for gname, *_ in NEW_GROUPS:
            imgs = [Image.open(e1 / "images" / gname / f"{it['sample_id']}.png").convert("RGB") for it in suite]
            cs = clip_eval.score_batch(imgs, img_prompts)
            embs = clip_eval.get_image_embeddings(imgs, batch_size=32)
            lv = compute_lpips_batch(lp_fn, imgs, ref_imgs, device=device, batch_size=16)
            fl = [compute_spatial_fidelity(ref_imgs[i], imgs[i], ref_cfgs[i]) for i in range(n)]
            fid_new["per_sys"][gname] = {
                "rows": [{"lpips": lv[i], "clip": float(cs[i]), **fl[i]} for i in range(n)],
                "clip_fid": {
                    "all": round(compute_clip_fid(embs, ref_embs), 5),
                    "coco_nat": round(compute_clip_fid(embs[c_mask], ref_embs[c_mask]), 5),
                    "chartqa_sci": round(compute_clip_fid(embs[q_mask], ref_embs[q_mask]), 5),
                },
            }
        del clip_eval, lp_fn
        torch.cuda.empty_cache()
        _dump_json(fp, fid_new)

    # 3. 6-attack sweep for B, C, E, F
    for atk_name, fn, sync in FOCUSED_ATTACKS:
        for gname, *_ in NEW_GROUPS:
            cp = e1 / "zv" / f"{gname}__{atk_name}.json"
            if cp.exists():
                continue
            t0 = time.time()
            base = [Image.open(e1 / "images" / gname / f"{it['sample_id']}.png").convert("RGB") for it in suite]
            imgs = [fn(im, 700 + i) for i, im in enumerate(base)]
            recs = []
            for s in range(0, n, args.batch_size_inv):
                e = min(n, s + args.batch_size_inv)
                z0 = adapter.invert_image_batch(imgs[s:e], img_prompts[s:e], steps=15)
                for j in range(e - s):
                    i = s + j
                    lat = z0[j : j + 1].to(device)
                    zv, zb = compute_visual_fm_z_scores(
                        lat, prec_texts[i], km, orthogonal_channels=True, bind_channel_frac=0.375
                    )
                    rec = {"zv": float(zv), "zb": float(zb)}
                    if sync:
                        zs, _, tm = compute_visual_fm_z_scores_sync(
                            lat, prec_texts[i], km, orthogonal_channels=True, bind_channel_frac=0.375, area_scales=DENSE_GRID
                        )
                        rec["zv_equiv"] = float(_sync_z_to_equiv_z(zs, tm))
                    else:
                        rec["zv_equiv"] = float(zv)
                    if atk_name == "clean":
                        _, zb_sp = compute_visual_fm_z_scores(
                            lat, prec_texts[(i + 37) % n], km, orthogonal_channels=True, bind_channel_frac=0.375
                        )
                        rec["zb_spliced"] = float(zb_sp)
                    recs.append(rec)
                torch.cuda.empty_cache()
            _dump_json(cp, recs)
            print(
                f"[E1] {atk_name:14s} {gname:20s} done in {time.time()-t0:.0f}s "
                f"(mean zv {np.mean([r['zv_equiv'] for r in recs]):.2f})",
                flush=True,
            )

    # 4. Aggregate all 6 groups side-by-side (A..F)
    fid_v3 = _load_json(v3 / "fidelity.json")
    det = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    th = det.threshold
    doms = np.array([it["domain"] for it in suite])
    masks = {"all": np.ones(n, bool), "coco_nat": doms == "coco_nat", "chartqa_sci": doms == "chartqa_sci"}
    zt_rew1 = np.array([x["z_t"]["rew1"] for x in src_funi])

    all_groups = [
        ("A_fixed", "v3", "funi_plus_fixed"),
        ("B_spatial_only", "e1", "B_spatial_only"),
        ("C_gain_only", "e1", "C_gain_only"),
        ("D_full_cmltw", "v3", "funi_plus_adap_l1f70"),
        ("E_random_spatial", "e1", "E_random_spatial"),
        ("F_heuristic_spatial", "e1", "F_heuristic_spatial"),
    ]

    summary = {"n": n, "threshold": round(th, 4), "groups": {}, "paired_delta_vs_A_rew1": {}}
    zv_cache = {}
    for gname, src_kind, sys_key in all_groups:
        if src_kind == "v3":
            f_entry = fid_v3["per_sys"][sys_key]
            gains = np.array(gen_meta_v3[sys_key]["gains"])
            l1s = gains.copy()  # Fixed=1.0; Full L1-normalized mean equals applied_gain
            rmss = None
            zv_root = v3 / "zv"
        else:
            f_entry = fid_new["per_sys"][sys_key]
            gains = np.array(meta[sys_key]["gains"])
            l1s = np.array(meta[sys_key]["p_v_l1"])
            rmss = np.array(meta[sys_key]["p_v_rms"])
            zv_root = e1 / "zv"

        rows_f = f_entry["rows"]
        g_rec = {
            "fidelity": {
                dn: {
                    "lpips": round(float(np.mean([rows_f[i]["lpips"] for i in np.where(mk)[0]])), 4),
                    "fg_ssim": round(float(np.mean([rows_f[i]["fg_ssim"] for i in np.where(mk)[0]])), 4),
                    "bg_ssim": round(float(np.mean([rows_f[i]["bg_ssim"] for i in np.where(mk)[0]])), 4),
                    "psnr": round(float(np.mean([rows_f[i]["psnr"] for i in np.where(mk)[0]])), 2),
                    "clip": round(float(np.mean([rows_f[i]["clip"] for i in np.where(mk)[0]])), 3),
                    "clip_fid": f_entry["clip_fid"][dn],
                    "gain": round(float(gains[mk].mean()), 3),
                    "p_v_l1": round(float(l1s[mk].mean()), 3),
                    "p_v_rms": round(float(rmss[mk].mean()), 3) if rmss is not None else None,
                }
                for dn, mk in masks.items()
            },
            "image_only": {},
            "joint_rew1": {},
            "splice_auroc_clean": None,
        }

        for atk_name, _, _ in FOCUSED_ATTACKS:
            zr = _load_json(zv_root / f"{sys_key}__{atk_name}.json")
            zv = np.array([float(r["zv_equiv"]) for r in zr])
            zv_cache[(gname, atk_name)] = zv
            g_rec["image_only"][atk_name] = {
                dn: round(float((zv[mk] > th).mean()), 4) for dn, mk in masks.items()
            }
            j_hits = np.array([det.score(float(zt_rew1[i]), float(zv[i]), 0.0).is_watermarked for i in range(n)], dtype=bool)
            g_rec["joint_rew1"][atk_name] = {
                dn: round(float(j_hits[mk].mean()), 4) for dn, mk in masks.items()
            }
            if atk_name == "clean":
                a, _, _ = compute_auroc_and_tpr_at_fpr([r["zb"] for r in zr], [r["zb_spliced"] for r in zr], target_fpr=0.05)
                g_rec["splice_auroc_clean"] = round(float(a), 4)
        summary["groups"][gname] = g_rec

    # Paired win/loss vs A_fixed on crop attacks (joint rew1)
    for atk_name in ("crop75", "crop50", "crop30", "crop50_jpeg50"):
        summary["paired_delta_vs_A_rew1"][atk_name] = {}
        zv_a = zv_cache[("A_fixed", atk_name)]
        hit_a = np.array([det.score(float(zt_rew1[i]), float(zv_a[i]), 0.0).is_watermarked for i in range(n)], dtype=bool)
        for gname, *_ in all_groups[1:]:
            zv_g = zv_cache[(gname, atk_name)]
            hit_g = np.array([det.score(float(zt_rew1[i]), float(zv_g[i]), 0.0).is_watermarked for i in range(n)], dtype=bool)
            summary["paired_delta_vs_A_rew1"][atk_name][gname] = {
                dn: {
                    "gained": int((hit_g[mk] & ~hit_a[mk]).sum()),
                    "lost": int((~hit_g[mk] & hit_a[mk]).sum()),
                    "net": int((hit_g[mk] & ~hit_a[mk]).sum()) - int((~hit_g[mk] & hit_a[mk]).sum()),
                }
                for dn, mk in masks.items()
            }

    summary["elapsed_s"] = round(time.time() - t_all, 1)
    _dump_json(v3 / "e1_decoupling_200_summary.json", summary)
    _dump_json(Path("docs/results/e1_decoupling_200_summary.json"), summary)
    print(f"[E1] ALL DONE in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
