"""N=24 test of L1-mean normalization + foreground floor (p_v >= 0.70) on Show-o2 (white-noise carrier,
which already passed 200-sample no_wm FPR <= 1%). Compares fixed vs spatial_l1_f70 vs adaptive_l1_f70.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from cmltw.attacks.image_attacks import center_or_random_crop, jpeg_compress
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

ATTACKS = [
    ("clean", lambda im, s: im.copy(), False),
    ("jpeg50", lambda im, s: jpeg_compress(im, 50), False),
    ("crop75", lambda im, s: center_or_random_crop(im, 0.75, seed=s), True),
    ("crop50", lambda im, s: center_or_random_crop(im, 0.50, seed=s), True),
    ("crop30", lambda im, s: center_or_random_crop(im, 0.30, seed=s), True),
    ("crop50_jpeg50", lambda im, s: jpeg_compress(center_or_random_crop(im, 0.50, seed=s), 50), True),
]
DENSE = tuple(round(a, 2) for a in np.arange(1.0, 0.299, -0.05))


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    base_dir = Path("outputs/attack_sweep")
    out = Path("outputs/image_l1_floor_small24")
    out.mkdir(parents=True, exist_ok=True)

    suite_all = build_public_200_suite(coco_json=Path("data/coco/captions_500.json"), n_coco=100, n_chartqa=100)
    texts_all = json.loads((base_dir / "texts.json").read_text(encoding="utf-8"))
    ref_var_median = float(json.loads((base_dir / "gen_meta.json").read_text(encoding="utf-8"))["no_wm"]["ref_var_median"])

    idxs = list(range(0, 12)) + list(range(100, 112))
    suite = [suite_all[i] for i in idxs]
    txt_ltw = [texts_all["ltw_cal"][i] for i in idxs]
    n = len(suite)
    doms = np.array([it["domain"] for it in suite])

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
    det = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    th = det.threshold

    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    fixed_z0 = torch.randn((len(suite_all), adapter.image_latent_dim, h_lat, w_lat),
                           generator=torch.Generator(device="cpu").manual_seed(2026), dtype=torch.float32)[idxs]
    ref_imgs = [Image.open(base_dir / "images" / "no_wm" / f"{it['sample_id']}.png").convert("RGB") for it in suite]
    ref_cfgs = [torch.load(base_dir / "cfg_maps_no_wm.pt")[i] for i in idxs]

    import lpips
    lp_fn = lpips.LPIPS(net="alex").to(device).eval()

    img_prompts = [it["image_prompt"] for it in suite]
    prec_texts = [x["txt"] for x in txt_ltw]
    zt_rew1 = np.array([x["z_t"]["rew1"] for x in txt_ltw])

    # (name, wm_mode, norm_mode, floor, adapt, gmin, gmax)
    configs = [
        ("fixed", "static_mid_velocity", "rms", 0.0, False, 1.0, 1.0),
        ("spatial_l1_f70", "mid_velocity", "l1", 0.70, False, 1.0, 1.0),
        ("adaptive_l1_f70", "mid_velocity", "l1", 0.70, True, 0.90, 1.35),
    ]
    results = {"n": n, "threshold": round(th, 4), "systems": {}}
    for name, wm_mode, nmode, floor, adapt, gmin, gmax in configs:
        gen_imgs, gains = [], []
        for s in range(0, n, 8):
            e = min(n, s + 8)
            res = adapter.generate_image_batch_selective(
                image_prompts=img_prompts[s:e], preceding_texts=prec_texts[s:e],
                wm_mode=wm_mode, vis_injector=vis_inj, key_manager=km,
                selector=selector if wm_mode == "mid_velocity" else None,
                init_noise=fixed_z0[s:e], mid_start_step=4, mid_end_step=14,
                preserve_energy=(wm_mode == "mid_velocity"),
                r_text_values=[txt_ltw[i]["r_text_eff"] for i in range(s, e)],
                spatial_contrast_gamma=1.5 if wm_mode == "mid_velocity" else 1.0,
                exact_rms=(wm_mode == "mid_velocity"),
                invertibility_weight=(wm_mode == "mid_velocity"),
                adaptive_gain_ref=ref_var_median if adapt else None,
                gain_min=gmin, gain_max=gmax, p_v_floor=floor, norm_mode=nmode,
            )
            for r in res:
                gen_imgs.append(r["image"])
                gains.append(float(r["applied_gain"]))
            torch.cuda.empty_cache()

        lv = compute_lpips_batch(lp_fn, gen_imgs, ref_imgs, device=device, batch_size=12)
        fl = [compute_spatial_fidelity(ref_imgs[i], gen_imgs[i], ref_cfgs[i]) for i in range(n)]
        fid = {
            "all": {"lpips": round(float(np.mean(lv)), 4), "fg_ssim": round(float(np.mean([f["fg_ssim"] for f in fl])), 4), "psnr": round(float(np.mean([f["psnr"] for f in fl])), 2), "gain": round(float(np.mean(gains)), 3)},
            "coco": {"lpips": round(float(np.mean(np.array(lv)[doms == "coco_nat"])), 4), "gain": round(float(np.array(gains)[doms == "coco_nat"].mean()), 3)},
            "chart": {"lpips": round(float(np.mean(np.array(lv)[doms == "chartqa_sci"])), 4), "gain": round(float(np.array(gains)[doms == "chartqa_sci"].mean()), 3)},
        }

        atk_summary, splice = {}, {}
        for atk_name, fn, sync in ATTACKS:
            atk_imgs = [fn(im, 700 + idxs[i]) for i, im in enumerate(gen_imgs)]
            zeq, zb_list, zb_sp_list = [], [], []
            for s in range(0, n, 12):
                e = min(n, s + 12)
                z0 = adapter.invert_image_batch(atk_imgs[s:e], img_prompts[s:e], steps=15)
                for j in range(e - s):
                    i = s + j
                    lat = z0[j : j + 1].to(adapter.device)
                    if sync:
                        zv_s, _, m = compute_visual_fm_z_scores_sync(
                            lat, prec_texts[i], km, orthogonal_channels=True, bind_channel_frac=0.375, area_scales=DENSE,
                        )
                        zeq.append(_sync_z_to_equiv_z(zv_s, m))
                    else:
                        zv, zb = compute_visual_fm_z_scores(lat, prec_texts[i], km, orthogonal_channels=True, bind_channel_frac=0.375)
                        zeq.append(zv)
                        zb_list.append(zb)
                        _, zb_sp = compute_visual_fm_z_scores(lat, prec_texts[(i + 7) % n], km, orthogonal_channels=True, bind_channel_frac=0.375)
                        zb_sp_list.append(zb_sp)
                torch.cuda.empty_cache()
            zeq = np.array(zeq)
            s_rew1 = np.array([det.score(float(zt_rew1[i]), float(zeq[i]), 0.0).s_final for i in range(n)])
            atk_summary[atk_name] = {
                "mean_zeq": round(float(zeq.mean()), 2),
                "all": round(float((s_rew1 > th).mean()), 4),
                "coco": round(float((s_rew1[doms == "coco_nat"] > th).mean()), 4),
                "chart": round(float((s_rew1[doms == "chartqa_sci"] > th).mean()), 4),
            }
            if zb_sp_list:
                a, _, _ = compute_auroc_and_tpr_at_fpr(zb_list, zb_sp_list, target_fpr=0.05)
                splice[atk_name] = round(float(a), 4)
        results["systems"][name] = {"fidelity": fid, "attacks_rew1": atk_summary, "splice": splice}
        print(f"[L1F70:{name:16s}] fid={fid['all']} | c75={atk_summary['crop75']['all']:.3f} c50={atk_summary['crop50']['all']:.3f} "
              f"c30={atk_summary['crop30']['all']:.3f} c50j50={atk_summary['crop50_jpeg50']['all']:.3f} spJ50={splice.get('jpeg50')}", flush=True)

    (out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[L1F70] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
