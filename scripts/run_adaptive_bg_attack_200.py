"""Evaluate targeted adaptive background-degradation attacks (gray-box gradient-based
and white-box oracle cfg_sens_map-based) on the existing outputs/unified_v3_200 (N=200) suite.

Tests whether an adversary who degrades only the low-sensitivity background (bottom 60%
of foreground/edge map) while leaving high-sensitivity foreground/text intact can erase
funi_plus_adap_l1f70, comparing against funi_plus_fixed and no_wm with 95% bootstrap CIs.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from cmltw.attacks.image_attacks import add_gaussian_noise
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import CalibratedMaxStoufferDetector, compute_visual_fm_z_scores
from cmltw.eval import compute_auroc_and_tpr_at_fpr
from cmltw.watermark import DualLayerKeyManager
from diagnose_showo2_fm import compute_spatial_fidelity
from run_stage_d1_large200 import compute_lpips_batch
from run_unified_v3_200 import TEXT_ATTACKS, build_leakfree_suite

SYSTEMS = [
    ("no_wm", "no_wm"),
    ("funi_plus_fixed", "funi_d45"),
    ("funi_plus_adap_l1f70", "funi_d45"),
]


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _feather_mask(m_bg: np.ndarray, radius: float = 4.0) -> np.ndarray:
    m_pil = Image.fromarray(np.clip(m_bg * 255.0, 0, 255).astype(np.uint8))
    m_blur = m_pil.filter(ImageFilter.GaussianBlur(radius=radius))
    return (np.asarray(m_blur, dtype=np.float32) / 255.0)[..., None]


def apply_gray_bg_attack(img: Image.Image, seed: int) -> Image.Image:
    """Gray-box adaptive attack: degrade smoothed low-gradient background (bottom 60%)."""
    rgb = img.convert("RGB")
    orig_arr = np.asarray(rgb, dtype=np.float32)
    orig_01 = orig_arr / 255.0
    gray = 0.299 * orig_01[..., 0] + 0.587 * orig_01[..., 1] + 0.114 * orig_01[..., 2]
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = torch.from_numpy((gx + gy).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    grad_smooth = F.avg_pool2d(grad, kernel_size=17, stride=1, padding=8)[0, 0].numpy()
    thresh = float(np.quantile(grad_smooth, 0.60))
    m_bg = _feather_mask((grad_smooth <= thresh).astype(np.float32), radius=4.0)

    deg = add_gaussian_noise(rgb.filter(ImageFilter.GaussianBlur(radius=3.0)), sigma=0.08, seed=seed)
    deg_arr = np.asarray(deg, dtype=np.float32)
    blended = np.clip(m_bg * deg_arr + (1.0 - m_bg) * orig_arr, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended)


def apply_white_bg_attack(img: Image.Image, cfg_map: torch.Tensor, seed: int) -> Image.Image:
    """White-box oracle attack: degrade bottom 60% of cfg_sens_map while keeping foreground."""
    rgb = img.convert("RGB")
    orig_arr = np.asarray(rgb, dtype=np.float32)
    h, w = orig_arr.shape[:2]
    cfg_up = F.interpolate(cfg_map.float(), size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()
    thresh = float(np.quantile(cfg_up, 0.60))
    m_bg = _feather_mask((cfg_up <= thresh).astype(np.float32), radius=4.0)

    deg = add_gaussian_noise(rgb.filter(ImageFilter.GaussianBlur(radius=3.0)), sigma=0.10, seed=seed)
    deg_arr = np.asarray(deg, dtype=np.float32)
    blended = np.clip(m_bg * deg_arr + (1.0 - m_bg) * orig_arr, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(blended)


def bootstrap_ci(hits: np.ndarray, n_boot: int = 2000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(hits)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = hits[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-dir", default="outputs/unified_v3_200")
    ap.add_argument("--inv-batch-size", type=int, default=12)
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    v3 = Path(args.v3_dir)
    suite = build_leakfree_suite(n_coco=100, n_chartqa=100)
    n = len(suite)
    texts = _load_json(v3 / "texts.json")
    ref_cfgs = torch.load(v3 / "cfg_maps_no_wm.pt", map_location="cpu")
    img_prompts = [it["image_prompt"] for it in suite]
    ref_imgs = [Image.open(v3 / "images" / "no_wm" / f"{it['sample_id']}.png").convert("RGB") for it in suite]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)
    km = DualLayerKeyManager(master_key=b"cm-ltw-unified-v3-key")

    import lpips

    lp_fn = lpips.LPIPS(net="alex").to(device).eval()
    fid_p = v3 / "adaptive_bg_fidelity.json"
    atk_fid = _load_json(fid_p) if fid_p.exists() else {}

    attack_names = ["adv_gray_bg", "adv_white_bg"]
    for atk_name in attack_names:
        atk_fid.setdefault(atk_name, {})
        for sys_name, t_kind in SYSTEMS:
            cp = v3 / "zv" / f"{sys_name}__{atk_name}.json"
            if cp.exists() and sys_name in atk_fid[atk_name]:
                continue
            t0 = time.time()
            base_imgs = [Image.open(v3 / "images" / sys_name / f"{it['sample_id']}.png").convert("RGB") for it in suite]
            if atk_name == "adv_gray_bg":
                adv_imgs = [apply_gray_bg_attack(base_imgs[i], seed=800 + i) for i in range(n)]
            else:
                adv_imgs = [apply_white_bg_attack(base_imgs[i], ref_cfgs[i], seed=850 + i) for i in range(n)]

            if not cp.exists():
                prec_texts = [x["txt"] for x in texts[t_kind]]
                recs = []
                for s in range(0, n, args.inv_batch_size):
                    e = min(n, s + args.inv_batch_size)
                    z0 = adapter.invert_image_batch(adv_imgs[s:e], img_prompts[s:e], steps=15)
                    for j in range(e - s):
                        i = s + j
                        lat = z0[j : j + 1].to(device)
                        zv, zb = compute_visual_fm_z_scores(
                            lat, prec_texts[i], km, orthogonal_channels=True, bind_channel_frac=0.375
                        )
                        _, zb_sp = compute_visual_fm_z_scores(
                            lat, prec_texts[(i + 37) % n], km, orthogonal_channels=True, bind_channel_frac=0.375
                        )
                        recs.append(
                            {"zv": float(zv), "zb": float(zb), "zv_equiv": float(zv), "zb_spliced": float(zb_sp)}
                        )
                    torch.cuda.empty_cache()
                _dump_json(cp, recs)
            else:
                recs = _load_json(cp)

            lv = compute_lpips_batch(lp_fn, adv_imgs, ref_imgs, device=device, batch_size=16)
            fl = [compute_spatial_fidelity(ref_imgs[i], adv_imgs[i], ref_cfgs[i]) for i in range(n)]
            atk_fid[atk_name][sys_name] = {
                "lpips": round(float(np.mean(lv)), 4),
                "fg_ssim": round(float(np.mean([r["fg_ssim"] for r in fl])), 4),
                "bg_ssim": round(float(np.mean([r["bg_ssim"] for r in fl])), 4),
            }
            _dump_json(fid_p, atk_fid)
            print(
                f"[AdvBG] {atk_name:12s} {sys_name:20s} done in {time.time()-t0:.0f}s | "
                f"mean_zv={np.mean([r['zv'] for r in recs]):.2f} | "
                f"fg_ssim={atk_fid[atk_name][sys_name]['fg_ssim']:.4f} bg_ssim={atk_fid[atk_name][sys_name]['bg_ssim']:.4f}",
                flush=True,
            )

    del lp_fn
    torch.cuda.empty_cache()

    det = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    th = det.threshold
    doms = np.array([it["domain"] for it in suite])
    masks = {"all": np.ones(n, bool), "coco_nat": doms == "coco_nat", "chartqa_sci": doms == "chartqa_sci"}

    summary = {
        "n": n,
        "threshold": round(th, 4),
        "bootstrap_B": 2000,
        "attack_fidelity": atk_fid,
        "image_only": {},
        "joint": {},
        "ci95_all": {},
        "splice_auroc": {},
    }
    for atk_name in attack_names:
        summary["image_only"][atk_name] = {}
        summary["joint"][atk_name] = {}
        summary["ci95_all"][atk_name] = {}
        summary["splice_auroc"][atk_name] = {}
        for sys_name, t_kind in SYSTEMS:
            zr = _load_json(v3 / "zv" / f"{sys_name}__{atk_name}.json")
            zv = np.array([r["zv_equiv"] for r in zr])
            zt = {ta: np.array([x["z_t"][ta] for x in texts[t_kind]]) for ta in TEXT_ATTACKS}

            img_hits = (zv > th).astype(np.float64)
            summary["image_only"][atk_name][sys_name] = {
                dn: round(float(img_hits[mk].mean()), 4) for dn, mk in masks.items()
            }
            summary["joint"][atk_name][sys_name] = {}
            rew1_hits = None
            for ta in TEXT_ATTACKS:
                j_hits = np.array([det.score(float(zt[ta][i]), float(zv[i]), 0.0).s_final > th for i in range(n)], dtype=np.float64)
                if ta == "rew1":
                    rew1_hits = j_hits
                summary["joint"][atk_name][sys_name][ta] = {
                    dn: round(float(j_hits[mk].mean()), 4) for dn, mk in masks.items()
                }
            summary["ci95_all"][atk_name][sys_name] = {
                "image_only": bootstrap_ci(img_hits, n_boot=2000, seed=42),
                "joint_rew1": bootstrap_ci(rew1_hits, n_boot=2000, seed=42),
            }
            a, _, _ = compute_auroc_and_tpr_at_fpr(
                [r["zb"] for r in zr], [r["zb_spliced"] for r in zr], target_fpr=0.05
            )
            summary["splice_auroc"][atk_name][sys_name] = round(float(a), 4)

    summary["elapsed_s"] = round(time.time() - t_all, 1)
    _dump_json(v3 / "adaptive_bg_attack_summary.json", summary)
    print(f"[AdvBG] ALL DONE in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
