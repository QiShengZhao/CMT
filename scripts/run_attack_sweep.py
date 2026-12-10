"""Attack-strength sweep on Show-o2: hard metric = joint-attack detection at fixed FPR.

Phases (all resumable, outputs under --out-dir):
  1. texts      : shared text sets (no_wm / static is skipped / ltw_cal) + text attacks (rewrite x1, x2, trunc50, trunc25)
  2. images     : generate and SAVE images for 4 systems (no_wm, fixed, spatial_g1, adaptive_v2)
  3. fidelity   : LPIPS / FG_SSIM / PSNR vs no_wm reference
  4. sweep      : image attacks x systems -> inverted-latent z scores (checkpoint per (attack, system))
  5. analyze    : detection matrices (text attack x image attack), null FPR, splice AUROC, summary.json
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageFilter
from scipy.stats import norm

from cmltw.attacks import QwenParaphraser
from cmltw.attacks.image_attacks import add_gaussian_noise, center_or_random_crop, jpeg_compress
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import (
    CalibratedMaxStoufferDetector,
    compute_text_z_score,
    compute_visual_fm_z_scores,
    compute_visual_fm_z_scores_sync,
)
from cmltw.eval import compute_auroc_and_tpr_at_fpr
from cmltw.selector.network import CrossModalSelector
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector, VisualFMInjector
from diagnose_showo2_fm import compute_spatial_fidelity
from run_stage_b2_joint_eval import _sync_z_to_equiv_z
from run_stage_d1_large200 import build_public_200_suite, compute_lpips_batch

TOTAL_M = 354

# (name, fn(img, seed) -> img, uses_sync_detection)
def _jpeg(q):
    return lambda im, s: jpeg_compress(im, quality=q)


def _crop(area):
    return lambda im, s: center_or_random_crop(im, area_ratio=area, seed=s)


def _resize(scale):
    def f(im, s):
        w, h = im.size
        small = im.resize((max(8, int(w * scale)), max(8, int(h * scale))), Image.BICUBIC)
        return small.resize((w, h), Image.BICUBIC)
    return f


def _blur(r):
    return lambda im, s: im.convert("RGB").filter(ImageFilter.GaussianBlur(radius=r))


def _noise(sig):
    return lambda im, s: add_gaussian_noise(im, sigma=sig, seed=s)


IMAGE_ATTACKS = [
    ("clean", lambda im, s: im.copy(), False),
    ("jpeg70", _jpeg(70), False),
    ("jpeg50", _jpeg(50), False),
    ("jpeg30", _jpeg(30), False),
    ("jpeg15", _jpeg(15), False),
    ("crop75", _crop(0.75), True),
    ("crop50", _crop(0.50), True),
    ("crop30", _crop(0.30), True),
    ("resize50", _resize(0.5), False),
    ("resize25", _resize(0.25), False),
    ("blur2", _blur(2.0), False),
    ("noise03", _noise(0.03), False),
    ("noise08", _noise(0.08), False),
    ("jpeg50_noise03", lambda im, s: add_gaussian_noise(jpeg_compress(im, 50), sigma=0.03, seed=s), False),
    ("crop50_jpeg50", lambda im, s: jpeg_compress(center_or_random_crop(im, 0.5, seed=s), 50), True),
]
TEXT_ATTACKS = ["clean", "rew1", "rew2", "trunc50", "trunc25"]

# system name -> (text_kind, wm_mode, selector?, preserve_energy, exact_rms, inv_weight, adaptive, contrast_gamma_is_cfg)
SYSTEMS = [
    ("no_wm", "no_wm", "no_wm", False, False, False, False),
    ("fixed", "ltw_cal", "static_mid_velocity", False, False, False, False),
    ("spatial_g1", "ltw_cal", "mid_velocity", True, True, True, False),
    ("adaptive_v2", "ltw_cal", "mid_velocity", True, True, True, True),
]


def _load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _dump_json(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def phase_texts(args, out, adapter, suite, km, text_inj):
    tp = out / "texts.json"
    if tp.exists():
        return _load_json(tp)
    n = len(suite)
    thresh = 0.14
    ents_all: list[float] = []
    texts: dict[str, list[dict]] = {}
    for kind, t_mode in [("no_wm", "no_wm"), ("ltw_cal", "ltw_entropy")]:
        t0 = time.time()
        lst = []
        tb = args.text_batch_size
        for s in range(0, n, tb):
            chunk = suite[s : s + tb]
            res = adapter.generate_text_batch_with_stats(
                prompts=[it["text_prompt"] for it in chunk],
                max_new_tokens_list=[it["max_new_tokens"] for it in chunk],
                mode=t_mode,
                text_injector=text_inj if t_mode != "no_wm" else None,
                ltw_entropy_thresh=thresh,
            )
            for off, (txt, ids, ents, p_t) in enumerate(res):
                if kind == "no_wm":
                    ents_all.extend(ents)
                p_mean = float(np.mean(p_t)) if p_t else 0.0
                lst.append({
                    "idx": s + off, "txt": txt, "txt_ids": [int(x) for x in ids],
                    "p_t_mean": p_mean,
                    "r_text_eff": p_mean * min(1.0, len(ids) / 96.0),
                })
        if kind == "no_wm":
            thresh = float(np.quantile(ents_all, 0.60))
            print(f"[Sweep] calibrated ltw_thresh={thresh:.4f}", flush=True)
        texts[kind] = lst
        print(f"[Sweep] text kind={kind} done in {time.time() - t0:.1f}s", flush=True)
    texts["_ltw_thresh"] = thresh

    # text attacks
    tok, vocab = adapter.tokenizer, adapter.vocab_size
    para = QwenParaphraser()
    para.load()
    for kind in ("no_wm", "ltw_cal"):
        lst = texts[kind]
        rew1 = para.paraphrase_batch([x["txt"] for x in lst], batch_size=16, max_new_tokens=110)
        rew2 = para.paraphrase_batch(rew1, batch_size=16, max_new_tokens=110)
        for x, r1, r2 in zip(lst, rew1, rew2):
            ids = x["txt_ids"]
            x["z_t"] = {
                "clean": compute_text_z_score(ids, km, vocab, gamma=0.25),
                "rew1": compute_text_z_score(tok.encode(r1, add_special_tokens=False), km, vocab, gamma=0.25),
                "rew2": compute_text_z_score(tok.encode(r2, add_special_tokens=False), km, vocab, gamma=0.25),
                "trunc50": compute_text_z_score(ids[: max(4, int(len(ids) * 0.5))], km, vocab, gamma=0.25),
                "trunc25": compute_text_z_score(ids[: max(4, int(len(ids) * 0.25))], km, vocab, gamma=0.25),
            }
            x["rew1_txt"], x["rew2_txt"] = r1, r2
    para.unload()
    gc.collect()
    torch.cuda.empty_cache()
    _dump_json(tp, texts)
    return texts


def phase_images(args, out, adapter, suite, km, vis_inj, selector, texts):
    n = len(suite)
    img_root = out / "images"
    meta_p = out / "gen_meta.json"
    meta = _load_json(meta_p) if meta_p.exists() else {}
    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    g = torch.Generator(device="cpu").manual_seed(2026)
    fixed_z0 = torch.randn((n, adapter.image_latent_dim, h_lat, w_lat), generator=g, dtype=torch.float32)

    for sys_name, kind, vis_mode, pres, exrms, invw, adapt in SYSTEMS:
        d = img_root / sys_name
        d.mkdir(parents=True, exist_ok=True)
        if sys_name in meta and all((d / f"{it['sample_id']}.png").exists() for it in suite):
            continue
        t0 = time.time()
        src = texts[kind]
        gain_ref = meta.get("no_wm", {}).get("ref_var_median") if adapt else None
        gains, vars_, cfgs = [], [], []
        bs = args.batch_size_gen
        start = 0
        while start < n:
            end = min(n, start + bs)
            res = adapter.generate_image_batch_selective(
                image_prompts=[suite[i]["image_prompt"] for i in range(start, end)],
                preceding_texts=[src[i]["txt"] for i in range(start, end)],
                wm_mode=vis_mode,
                vis_injector=vis_inj if vis_mode != "no_wm" else None,
                key_manager=km,
                selector=selector if vis_mode == "mid_velocity" else None,
                init_noise=fixed_z0[start:end],
                mid_start_step=4,
                mid_end_step=14,
                preserve_energy=pres,
                r_text_values=[src[i]["r_text_eff"] for i in range(start, end)],
                spatial_contrast_gamma=args.contrast_gamma if vis_mode == "mid_velocity" else 1.0,
                exact_rms=exrms,
                invertibility_weight=invw,
                adaptive_gain_ref=gain_ref,
                gain_min=0.80,
                gain_max=1.35,
            )
            for j, r in enumerate(res):
                r["image"].save(d / f"{suite[start + j]['sample_id']}.png")
                gains.append(float(r["applied_gain"]))
                vars_.append(float(r["x1_raw_var"]))
                cfgs.append(r["cfg_sens_map"].cpu())
            start = end
            torch.cuda.empty_cache()
        m = {"gains": gains, "vars": vars_}
        if sys_name == "no_wm":
            m["ref_var_median"] = float(np.median(vars_))
            torch.save(cfgs, out / "cfg_maps_no_wm.pt")
        meta[sys_name] = m
        _dump_json(meta_p, meta)
        print(f"[Sweep] images {sys_name} done in {time.time() - t0:.1f}s (mean gain {np.mean(gains):.3f})", flush=True)
    return meta


def phase_fidelity(args, out, suite, device):
    fp = out / "fidelity.json"
    if fp.exists():
        return _load_json(fp)
    import lpips
    lp = lpips.LPIPS(net="alex").to(device).eval()
    cfgs = torch.load(out / "cfg_maps_no_wm.pt")
    load = lambda s: [Image.open(out / "images" / s / f"{it['sample_id']}.png").convert("RGB") for it in suite]
    ref = load("no_wm")
    res = {}
    for sys_name, *_ in SYSTEMS[1:]:
        imgs = load(sys_name)
        lv = compute_lpips_batch(lp, imgs, ref, device=device, batch_size=16)
        fl = [compute_spatial_fidelity(ref[i], imgs[i], cfgs[i]) for i in range(len(suite))]
        res[sys_name] = [{"lpips": lv[i], **fl[i]} for i in range(len(suite))]
    _dump_json(fp, res)
    return res


def phase_sweep(args, out, adapter, suite, km, texts):
    n = len(suite)
    zd = out / "zv"
    zd.mkdir(exist_ok=True)
    img_prompts = [it["image_prompt"] for it in suite]
    prec = {k: [x["txt"] for x in texts[k]] for k in ("no_wm", "ltw_cal")}
    bs = args.batch_size_inv
    for atk_name, fn, sync in IMAGE_ATTACKS:
        for sys_name, kind, *_ in SYSTEMS:
            cp = zd / f"{sys_name}__{atk_name}.json"
            if cp.exists():
                continue
            t0 = time.time()
            base = [Image.open(out / "images" / sys_name / f"{it['sample_id']}.png").convert("RGB") for it in suite]
            imgs = [fn(im, 700 + i) for i, im in enumerate(base)]
            recs = []
            for s in range(0, n, bs):
                e = min(n, s + bs)
                z0 = adapter.invert_image_batch(imgs[s:e], img_prompts[s:e], steps=args.invert_steps)
                for j in range(e - s):
                    i = s + j
                    lat = z0[j : j + 1]
                    zv, zb = compute_visual_fm_z_scores(lat, prec[kind][i], km, orthogonal_channels=True, bind_channel_frac=0.375)
                    rec = {"zv": float(zv), "zb": float(zb)}
                    if sync:
                        zs, _, tm = compute_visual_fm_z_scores_sync(
                            lat.to(adapter.device), prec[kind][i], km, orthogonal_channels=True, bind_channel_frac=0.375
                        )
                        rec["zv_equiv"] = float(_sync_z_to_equiv_z(zs, tm))
                    else:
                        rec["zv_equiv"] = float(zv)
                    if atk_name in ("clean", "jpeg50", "jpeg30"):
                        wrong = prec[kind][(i + 37) % n]
                        _, zb_sp = compute_visual_fm_z_scores(lat, wrong, km, orthogonal_channels=True, bind_channel_frac=0.375)
                        rec["zb_spliced"] = float(zb_sp)
                    recs.append(rec)
                torch.cuda.empty_cache()
            _dump_json(cp, recs)
            print(f"[Sweep] {atk_name:16s} {sys_name:12s} done in {time.time() - t0:.0f}s "
                  f"(mean zv_equiv {np.mean([r['zv_equiv'] for r in recs]):.2f})", flush=True)


def analyze(args, out, suite):
    texts = _load_json(out / "texts.json")
    fid = _load_json(out / "fidelity.json") if (out / "fidelity.json").exists() else {}
    meta = _load_json(out / "gen_meta.json")
    det = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    th = det.threshold
    doms = np.array([it["domain"] for it in suite])
    masks = {"all": np.ones(len(suite), bool), "coco_nat": doms == "coco_nat", "chartqa_sci": doms == "chartqa_sci"}
    summary = {"threshold": round(th, 4), "n": len(suite), "fidelity": {}, "image_only": {}, "joint": {}, "text_only": {}, "splice_auroc": {}}

    for sys_name, kind, *_ in SYSTEMS:
        zt = {a: np.array([x["z_t"][a] for x in texts[kind]]) for a in TEXT_ATTACKS}
        gains = np.array(meta[sys_name]["gains"])
        if sys_name in fid:
            f = fid[sys_name]
            summary["fidelity"][sys_name] = {
                dn: {
                    "lpips": round(float(np.mean([f[i]["lpips"] for i in np.where(mk)[0]])), 4),
                    "fg_ssim": round(float(np.mean([f[i]["fg_ssim"] for i in np.where(mk)[0]])), 4),
                    "psnr": round(float(np.mean([f[i]["psnr"] for i in np.where(mk)[0]])), 2),
                    "gain": round(float(gains[mk].mean()), 3),
                } for dn, mk in masks.items()
            }
        summary["text_only"][sys_name] = {a: round(float((zt[a] > th).mean()), 4) for a in TEXT_ATTACKS}
        summary["image_only"][sys_name] = {}
        summary["joint"][sys_name] = {}
        summary["splice_auroc"][sys_name] = {}
        for atk_name, _, _ in IMAGE_ATTACKS:
            cp = out / "zv" / f"{sys_name}__{atk_name}.json"
            if not cp.exists():
                continue
            zr = _load_json(cp)
            zv = np.array([r["zv_equiv"] for r in zr])
            summary["image_only"][sys_name][atk_name] = {dn: round(float((zv[mk] > th).mean()), 4) for dn, mk in masks.items()}
            jm = {}
            for ta in TEXT_ATTACKS:
                s = np.array([det.score(float(zt[ta][i]), float(zv[i]), 0.0).s_final for i in range(len(suite))])
                jm[ta] = {dn: round(float((s[mk] > th).mean()), 4) for dn, mk in masks.items()}
            summary["joint"][sys_name][atk_name] = jm
            if "zb_spliced" in zr[0]:
                a, _, _ = compute_auroc_and_tpr_at_fpr([r["zb"] for r in zr], [r["zb_spliced"] for r in zr], target_fpr=0.05)
                summary["splice_auroc"][sys_name][atk_name] = round(float(a), 4)
    (out / "sweep_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # concise console report: rate (all domains) for text=clean / rew1 / rew2 under each image attack
    for ta in ("clean", "rew1", "rew2"):
        print(f"\n=== joint detection, text attack = {ta} (all domains, threshold {th:.3f}) ===")
        print(f"{'image attack':16s}" + "".join(f"{s[0]:>13s}" for s in SYSTEMS))
        for atk_name, _, _ in IMAGE_ATTACKS:
            row = [summary["joint"][s[0]].get(atk_name, {}).get(ta, {}).get("all") for s in SYSTEMS]
            if all(v is None for v in row):
                continue
            print(f"{atk_name:16s}" + "".join(f"{('-' if v is None else format(v, '.3f')):>13s}" for v in row))
    print("\n=== fidelity vs no_wm ===")
    for s, v in summary["fidelity"].items():
        print(s, v)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/selector_mgda.yaml")
    ap.add_argument("--ckpt", default="outputs/checkpoints/show_o2_b1/selector.pt")
    ap.add_argument("--coco-json", default="data/coco/captions_500.json")
    ap.add_argument("--n-coco", type=int, default=100)
    ap.add_argument("--n-chartqa", type=int, default=100)
    ap.add_argument("--text-batch-size", type=int, default=16)
    ap.add_argument("--batch-size-gen", type=int, default=8)
    ap.add_argument("--batch-size-inv", type=int, default=12)
    ap.add_argument("--delta-text", type=float, default=3.5)
    ap.add_argument("--gamma-vis", type=float, default=0.25)
    ap.add_argument("--invert-steps", type=int, default=15)
    ap.add_argument("--contrast-gamma", type=float, default=1.5)
    ap.add_argument("--out-dir", default="outputs/attack_sweep")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--max-attacks", type=int, default=0, help="smoke test: only first K image attacks")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    suite = build_public_200_suite(coco_json=Path(args.coco_json), n_coco=args.n_coco, n_chartqa=args.n_chartqa)
    if args.max_attacks:
        IMAGE_ATTACKS[:] = IMAGE_ATTACKS[: args.max_attacks]
    if args.analyze_only:
        analyze(args, out, suite)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    sc = cfg["selector"]
    selector = CrossModalSelector(
        text_input_dim=int(sc.get("text_input_dim", 13)), text_hidden_dim=int(sc.get("text_hidden_dim", 128)),
        vis_channels=int(sc.get("vis_channels", 32)), spatial_blur_kernel=int(sc.get("spatial_blur_kernel", 5)),
        spatial_blur_sigma=float(sc.get("spatial_blur_sigma", 1.2)),
        inference_temperature=float(sc.get("inference_temperature", 0.7)),
        use_gumbel_inference=bool(sc.get("use_gumbel_inference", True)),
    ).to(device)
    selector.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    selector.eval()

    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)
    km = DualLayerKeyManager(master_key=b"cm-ltw-attack-sweep-key")
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=args.delta_text)
    vis_inj = VisualFMInjector(km, gamma_vis=args.gamma_vis, orthogonal_channels=True, bind_channel_frac=0.375)

    t_all = time.time()
    texts = phase_texts(args, out, adapter, suite, km, text_inj)
    phase_images(args, out, adapter, suite, km, vis_inj, selector, texts)
    phase_fidelity(args, out, suite, device)
    phase_sweep(args, out, adapter, suite, km, texts)
    analyze(args, out, suite)
    print(f"[Sweep] total {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
