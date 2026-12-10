"""Small-sample (N=24: 12 COCO + 12 ChartQA) validation of periodic tiling (tile_size=9, 18)
plus 200-sample empirical FPR verification on cached no_wm latents.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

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

ATTACKS = [
    ("clean", lambda im, s: im.copy(), False),
    ("jpeg50", lambda im, s: jpeg_compress(im, 50), False),
    ("crop75", lambda im, s: center_or_random_crop(im, 0.75, seed=s), True),
    ("crop50", lambda im, s: center_or_random_crop(im, 0.50, seed=s), True),
    ("crop30", lambda im, s: center_or_random_crop(im, 0.30, seed=s), True),
    ("crop50_jpeg50", lambda im, s: jpeg_compress(center_or_random_crop(im, 0.50, seed=s), 50), True),
]
DENSE_GRID = tuple(round(a, 2) for a in np.arange(1.0, 0.299, -0.05))


def main():
    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    base_dir = Path("outputs/attack_sweep")
    out = Path("outputs/tiling_small24")
    out.mkdir(parents=True, exist_ok=True)

    suite_all = build_public_200_suite(coco_json=Path("data/coco/captions_500.json"), n_coco=100, n_chartqa=100)
    texts_all = json.loads((base_dir / "texts.json").read_text(encoding="utf-8"))
    gen_meta = json.loads((base_dir / "gen_meta.json").read_text(encoding="utf-8"))
    ref_var_median = float(gen_meta["no_wm"]["ref_var_median"])

    km = DualLayerKeyManager(master_key=b"cm-ltw-attack-sweep-key")
    det = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    th = det.threshold

    # 1. Empirical FPR check on ALL 200 cached no_wm crop latents for tile_size = None, 9, 18
    fpr_200 = {}
    zt_no_wm_rew1 = np.array([x["z_t"]["rew1"] for x in texts_all["no_wm"]])
    for ts in (None, 9, 18):
        key = f"tile_{ts}" if ts else "notile"
        fpr_200[key] = {}
        for atk in ("crop75", "crop50", "crop30", "crop50_jpeg50"):
            lats = torch.load(base_dir / "latents" / f"no_wm__{atk}.pt").float()
            zeq = []
            m_last = 1
            for i in range(lats.shape[0]):
                z, _, m_last = compute_visual_fm_z_scores_sync(
                    lats[i : i + 1], texts_all["no_wm"][i]["txt"], km,
                    orthogonal_channels=True, bind_channel_frac=0.375,
                    area_scales=DENSE_GRID, tile_size=ts,
                )
                zeq.append(_sync_z_to_equiv_z(z, m_last))
            zeq = np.array(zeq)
            s_joint = np.array([det.score(float(zt_no_wm_rew1[i]), float(zeq[i]), 0.0).s_final for i in range(len(zeq))])
            fpr_200[key][atk] = {
                "M": m_last,
                "img_fpr": round(float((zeq > th).mean()), 4),
                "joint_rew1_fpr": round(float((s_joint > th).mean()), 4),
            }
        print(f"[FPR-200 {key}] {fpr_200[key]}", flush=True)

    # 2. Small-sample (N=24: 12 COCO + 12 ChartQA) generation & attack eval
    idxs = list(range(0, 12)) + list(range(100, 112))
    suite = [suite_all[i] for i in idxs]
    txt_ltw = [texts_all["ltw_cal"][i] for i in idxs]
    n = len(suite)
    doms = np.array([it["domain"] for it in suite])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(open("configs/selector_mgda.yaml", "r", encoding="utf-8"))
    sc = cfg["selector"]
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

    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    g_full = torch.Generator(device="cpu").manual_seed(2026)
    fixed_z0_all = torch.randn((len(suite_all), adapter.image_latent_dim, h_lat, w_lat), generator=g_full, dtype=torch.float32)
    fixed_z0 = fixed_z0_all[idxs]

    ref_imgs = [Image.open(base_dir / "images" / "no_wm" / f"{it['sample_id']}.png").convert("RGB") for it in suite]
    ref_cfgs_all = torch.load(base_dir / "cfg_maps_no_wm.pt")
    ref_cfgs = [ref_cfgs_all[i] for i in idxs]

    import lpips
    lp_fn = lpips.LPIPS(net="alex").to(device).eval()

    # (name, wm_mode, tile_size, adaptive)
    configs = [
        ("fixed_notile", "static_mid_velocity", None, False),
        ("fixed_tile9", "static_mid_velocity", 9, False),
        ("fixed_tile18", "static_mid_velocity", 18, False),
        ("adaptive_tile9", "mid_velocity", 9, True),
    ]

    results = {"n": n, "threshold": round(th, 4), "fpr_200": fpr_200, "systems": {}}
    img_prompts = [it["image_prompt"] for it in suite]
    prec_texts = [x["txt"] for x in txt_ltw]
    zt_rew1 = np.array([x["z_t"]["rew1"] for x in txt_ltw])

    for name, wm_mode, ts, adapt in configs:
        t0 = time.time()
        vis_inj = VisualFMInjector(km, gamma_vis=0.25, orthogonal_channels=True, bind_channel_frac=0.375, tile_size=ts)
        gen_imgs, gains = [], []
        for s in range(0, n, 8):
            e = min(n, s + 8)
            res = adapter.generate_image_batch_selective(
                image_prompts=img_prompts[s:e],
                preceding_texts=prec_texts[s:e],
                wm_mode=wm_mode,
                vis_injector=vis_inj,
                key_manager=km,
                selector=selector if wm_mode == "mid_velocity" else None,
                init_noise=fixed_z0[s:e],
                mid_start_step=4,
                mid_end_step=14,
                preserve_energy=(wm_mode == "mid_velocity"),
                r_text_values=[txt_ltw[i]["r_text_eff"] for i in range(s, e)],
                spatial_contrast_gamma=1.5 if wm_mode == "mid_velocity" else 1.0,
                exact_rms=(wm_mode == "mid_velocity"),
                invertibility_weight=(wm_mode == "mid_velocity"),
                adaptive_gain_ref=ref_var_median if adapt else None,
                gain_min=0.80,
                gain_max=1.35,
            )
            for r in res:
                gen_imgs.append(r["image"])
                gains.append(float(r["applied_gain"]))
            torch.cuda.empty_cache()

        lv = compute_lpips_batch(lp_fn, gen_imgs, ref_imgs, device=device, batch_size=12)
        fl = [compute_spatial_fidelity(ref_imgs[i], gen_imgs[i], ref_cfgs[i]) for i in range(n)]
        fid = {
            "lpips": round(float(np.mean(lv)), 4),
            "fg_ssim": round(float(np.mean([f["fg_ssim"] for f in fl])), 4),
            "psnr": round(float(np.mean([f["psnr"] for f in fl])), 2),
            "gain": round(float(np.mean(gains)), 3),
        }

        atk_summary = {}
        splice_summary = {}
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
                        zv_s, zb_s, m = compute_visual_fm_z_scores_sync(
                            lat, prec_texts[i], km, orthogonal_channels=True,
                            bind_channel_frac=0.375, area_scales=DENSE_GRID, tile_size=ts,
                        )
                        zeq.append(_sync_z_to_equiv_z(zv_s, m))
                    else:
                        zv, zb = compute_visual_fm_z_scores(
                            lat, prec_texts[i], km, orthogonal_channels=True,
                            bind_channel_frac=0.375, tile_size=ts,
                        )
                        zeq.append(zv)
                        zb_list.append(zb)
                        wrong = prec_texts[(i + 7) % n]
                        _, zb_sp = compute_visual_fm_z_scores(
                            lat, wrong, km, orthogonal_channels=True,
                            bind_channel_frac=0.375, tile_size=ts,
                        )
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
                auroc, _, _ = compute_auroc_and_tpr_at_fpr(zb_list, zb_sp_list, target_fpr=0.05)
                splice_summary[atk_name] = round(float(auroc), 4)

        results["systems"][name] = {"fidelity": fid, "attacks_rew1": atk_summary, "splice_auroc": splice_summary}
        print(f"[Tiling24] {name:16s} ({time.time()-t0:.0f}s) | fid={fid} | "
              f"crop75={atk_summary['crop75']['all']:.3f} crop50={atk_summary['crop50']['all']:.3f} "
              f"crop30={atk_summary['crop30']['all']:.3f} c50j50={atk_summary['crop50_jpeg50']['all']:.3f} "
              f"spJ50={splice_summary.get('jpeg50')}", flush=True)

    results["elapsed_s"] = round(time.time() - t_all, 1)
    (out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Tiling24] Done in {results['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
