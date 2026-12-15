"""E3: Full 9-scenario N=200 cross-modal binding & anti-splicing evaluation with
64-bit mean-centered CLIP-Text SimHash bit-wise orthogonal sub-block binding.

Evaluates clean & jpeg50 images across:
  1. intact_orig (A + A)
  2. paraphrase_rew1 (A' + A)
  3. paraphrase_rew2 (A'' + A)
  4. dual_wm_rand_swap (B_rand + A)
  5. hard_same_topic_swap (B_hard + A)
  6. human_text_swap (no_wm_txt + A_img)
  7. human_img_swap (A_txt + no_wm_img)
  8. num_tampered (A_num + A, samples with digits)
  9. unwatermarked (no_wm_txt + no_wm_img)
"""
import argparse
import gc
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from cmltw.attacks.image_attacks import jpeg_compress
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import CalibratedMaxStoufferDetector, compute_visual_fm_z_scores
from cmltw.eval import compute_auroc_and_tpr_at_fpr
from cmltw.selector.network import CrossModalSelector
from cmltw.watermark import DualLayerKeyManager, VisualFMInjector
from diagnose_showo2_fm import compute_spatial_fidelity
from run_stage_d1_large200 import compute_clip_fid, compute_lpips_batch
from run_unified_v3_200 import build_leakfree_suite


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _tamper_digits(txt: str) -> str:
    return re.sub(r"[0-9]", lambda m: str((int(m.group(0)) + 3) % 10), txt)


class CachedCenteredCLIPTextEncoder:
    """Mean-centered CLIP-Text embedding cache for fast deterministic SimHash lookup."""

    def __init__(self, cache: dict[str, np.ndarray], mu: np.ndarray):
        self.cache = cache
        self.mu = mu.reshape(-1).astype(np.float32)

    def __call__(self, text: str) -> np.ndarray:
        raw = self.cache[text]
        centered = raw - self.mu
        norm = float(np.linalg.norm(centered))
        return (centered / max(norm, 1e-8)).astype(np.float32)


def _pr_f1(y_pos_scores: np.ndarray, y_neg_scores: np.ndarray, thresh: float) -> dict:
    tp = int((y_pos_scores > thresh).sum())
    fn = int((y_pos_scores <= thresh).sum())
    fp = int((y_neg_scores > thresh).sum())
    tn = int((y_neg_scores <= thresh).sum())
    prec = float(tp / max(tp + fp, 1))
    rec = float(tp / max(tp + fn, 1))
    f1 = float(2.0 * prec * rec / max(prec + rec, 1e-12))
    far = float(fp / max(fp + tn, 1))
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "intact_false_alarm": round(far, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-dir", default="outputs/unified_v3_200")
    ap.add_argument("--calib-path", default="outputs/unified_v3_600/calib_400_texts.json")
    ap.add_argument("--batch-size-gen", type=int, default=8)
    ap.add_argument("--batch-size-inv", type=int, default=12)
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    v3 = Path(args.v3_dir)
    e3_dir = v3 / "e3_bitwise"
    img_dir = e3_dir / "images"
    lat_dir = e3_dir / "latents"
    img_dir.mkdir(parents=True, exist_ok=True)
    lat_dir.mkdir(parents=True, exist_ok=True)

    suite = build_leakfree_suite(n_coco=100, n_chartqa=100)
    n = len(suite)
    texts = _load_json(v3 / "texts.json")
    gen_meta = _load_json(v3 / "gen_meta.json")
    gain_ref = float(gen_meta["no_wm"]["ref_var_median"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Show-o2 adapter & selector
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
    tok = adapter.tokenizer

    # 2. Compute leak-free CLIP mean on disjoint 400 texts + cache all N=200 scenario strings
    cal_ids = _load_json(Path(args.calib_path))
    cal_strs = [tok.decode(ids, skip_special_tokens=True).strip() for ids in cal_ids]

    funi_orig = [x["txt"] for x in texts["funi_d45"]]
    funi_rew1 = [x["rew1_txt"] for x in texts["funi_d45"]]
    funi_rew2 = [x["rew2_txt"] for x in texts["funi_d45"]]
    nowm_orig = [x["txt"] for x in texts["no_wm"]]
    funi_num = [_tamper_digits(s) for s in funi_orig]
    unique_strs = list(dict.fromkeys(cal_strs + funi_orig + funi_rew1 + funi_rew2 + nowm_orig + funi_num))

    clip_m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(device).eval()
    clip_p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    emb_cache: dict[str, np.ndarray] = {}
    for s in range(0, len(unique_strs), 64):
        chunk = unique_strs[s : s + 64]
        inp = clip_p(text=chunk, padding=True, truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            vecs = F.normalize(clip_m.get_text_features(**inp).float(), dim=-1).cpu().numpy()
        for st, vec in zip(chunk, vecs):
            emb_cache[st] = vec.astype(np.float32)
    del clip_m, clip_p
    torch.cuda.empty_cache()

    mu_cal = np.mean([emb_cache[s] for s in cal_strs], axis=0)
    enc = CachedCenteredCLIPTextEncoder(emb_cache, mu_cal)
    km_bit = DualLayerKeyManager(
        master_key=b"cm-ltw-e3-bitwise-key", lsh_bits=64, embed_dim=512, text_encoder=enc
    )
    vis_inj_bit = VisualFMInjector(
        km_bit, gamma_vis=0.25, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True
    )

    # Hard same-topic mismatch inside each domain (COCO [0:100], ChartQA [100:200])
    emb_mat = np.stack([emb_cache[s] for s in funi_orig], axis=0)
    sim_mat = emb_mat @ emb_mat.T
    hard_idx = np.zeros(n, dtype=int)
    for i in range(n):
        lo, hi = (0, 100) if i < 100 else (100, 200)
        row = sim_mat[i, lo:hi].copy()
        row[i - lo] = -2.0
        hard_idx[i] = lo + int(np.argmax(row))
    rand_idx = np.array([(i + 37) % n for i in range(n)])
    has_digit = np.array([bool(re.search(r"[0-9]", s)) for s in funi_orig])

    # 3. Generate N=200 bitwise-bound funi_plus_adap_l1f70 images (same z0 seed=2026)
    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    fixed_z0 = torch.randn(
        (n, adapter.image_latent_dim, h_lat, w_lat),
        generator=torch.Generator(device="cpu").manual_seed(2026),
        dtype=torch.float32,
    )
    img_prompts = [it["image_prompt"] for it in suite]

    if not all((img_dir / f"{it['sample_id']}.png").exists() for it in suite):
        t0 = time.time()
        src = texts["funi_d45"]
        for s in range(0, n, args.batch_size_gen):
            e = min(n, s + args.batch_size_gen)
            res = adapter.generate_image_batch_selective(
                image_prompts=img_prompts[s:e],
                preceding_texts=[src[i]["txt"] for i in range(s, e)],
                wm_mode="mid_velocity",
                vis_injector=vis_inj_bit,
                key_manager=km_bit,
                selector=selector,
                init_noise=fixed_z0[s:e],
                mid_start_step=4,
                mid_end_step=14,
                preserve_energy=True,
                r_text_values=[src[i]["r_text_eff"] for i in range(s, e)],
                spatial_contrast_gamma=1.5,
                exact_rms=True,
                invertibility_weight=True,
                adaptive_gain_ref=gain_ref,
                gain_min=0.82,
                gain_max=1.30,
                p_v_floor=0.70,
                norm_mode="l1",
            )
            for j, r in enumerate(res):
                r["image"].save(img_dir / f"{suite[s + j]['sample_id']}.png")
            torch.cuda.empty_cache()
        print(f"[E3] Generated 200 bitwise images in {time.time()-t0:.1f}s", flush=True)

    # 4. Invert clean & jpeg50 for bitwise_adap and no_wm (cache float16 latents)
    for sys_name, base_folder in [("bitwise_adap", img_dir), ("no_wm", v3 / "images" / "no_wm")]:
        for atk_name in ("clean", "jpeg50"):
            lp = lat_dir / f"{sys_name}__{atk_name}.pt"
            if lp.exists():
                continue
            t0 = time.time()
            base_imgs = [Image.open(base_folder / f"{it['sample_id']}.png").convert("RGB") for it in suite]
            if atk_name == "jpeg50":
                imgs = [jpeg_compress(im, 50) for im in base_imgs]
            else:
                imgs = base_imgs
            chunks = []
            for s in range(0, n, args.batch_size_inv):
                e = min(n, s + args.batch_size_inv)
                z0 = adapter.invert_image_batch(imgs[s:e], img_prompts[s:e], steps=15)
                chunks.append(z0.half().cpu())
                torch.cuda.empty_cache()
            torch.save(torch.cat(chunks, dim=0), lp)
            print(f"[E3] Inverted {sys_name:12s} {atk_name:6s} in {time.time()-t0:.1f}s", flush=True)

    del adapter, selector
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Fidelity check on bitwise images vs no_wm
    import lpips
    from cmltw.eval import CLIPScoreEvaluator

    ref_imgs = [Image.open(v3 / "images" / "no_wm" / f"{it['sample_id']}.png").convert("RGB") for it in suite]
    bit_imgs = [Image.open(img_dir / f"{it['sample_id']}.png").convert("RGB") for it in suite]
    ref_cfgs = torch.load(v3 / "cfg_maps_no_wm.pt", map_location="cpu")
    lp_fn = lpips.LPIPS(net="alex").to(device).eval()
    clip_eval = CLIPScoreEvaluator()
    clip_eval.load()
    lv = compute_lpips_batch(lp_fn, bit_imgs, ref_imgs, device=device, batch_size=16)
    fl = [compute_spatial_fidelity(ref_imgs[i], bit_imgs[i], ref_cfgs[i]) for i in range(n)]
    fid_bit = {
        "lpips": round(float(np.mean(lv)), 4),
        "fg_ssim": round(float(np.mean([r["fg_ssim"] for r in fl])), 4),
        "psnr": round(float(np.mean([r["psnr"] for r in fl])), 2),
        "clip": round(float(np.mean(clip_eval.score_batch(bit_imgs, img_prompts))), 3),
        "clip_fid": round(
            compute_clip_fid(
                clip_eval.get_image_embeddings(bit_imgs, batch_size=32),
                clip_eval.get_image_embeddings(ref_imgs, batch_size=32),
            ),
            5,
        ),
    }
    del lp_fn, clip_eval
    torch.cuda.empty_cache()

    # 6. Score all 9 scenarios on clean & jpeg50 recovered latents
    det = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    th = det.threshold
    zt_funi_clean = np.array([x["z_t"]["clean"] for x in texts["funi_d45"]])
    zt_funi_rew1 = np.array([x["z_t"]["rew1"] for x in texts["funi_d45"]])
    zt_funi_rew2 = np.array([x["z_t"]["rew2"] for x in texts["funi_d45"]])
    zt_nowm_clean = np.array([x["z_t"]["clean"] for x in texts["no_wm"]])
    d_idx = np.where(has_digit)[0]

    summary = {
        "n": n,
        "threshold": round(th, 4),
        "mean_clip_cos_hard": round(float(np.mean([sim_mat[i, hard_idx[i]] for i in range(n)])), 4),
        "mean_clip_cos_rand": round(float(np.mean([sim_mat[i, rand_idx[i]] for i in range(n)])), 4),
        "fidelity_bitwise_adap": fid_bit,
        "scenarios": {},
        "integrity_eval": {},
        "elapsed_s": 0.0,
    }

    for atk_name in ("clean", "jpeg50"):
        lat_bit = torch.load(lat_dir / f"bitwise_adap__{atk_name}.pt", map_location="cpu").float()
        lat_nowm = torch.load(lat_dir / f"no_wm__{atk_name}.pt", map_location="cpu").float()

        def _eval_scen(lat_tensor: torch.Tensor, txts: list[str], zt_arr: np.ndarray, idxs=None):
            use_idx = range(n) if idxs is None else idxs
            zvs, zbs, rhos, attrs, spls = [], [], [], [], []
            for i in use_idx:
                zv, zb = compute_visual_fm_z_scores(
                    lat_tensor[i : i + 1].to(device),
                    txts[i],
                    km_bit,
                    orthogonal_channels=True,
                    bind_channel_frac=0.375,
                    bitwise_bind=True,
                )
                rho = (zb / math.sqrt(6.0)) / max(zv / math.sqrt(10.0), 1e-3)
                res = det.score(float(zt_arr[i]), float(zv), float(zb))
                zvs.append(zv)
                zbs.append(zb)
                rhos.append(rho)
                attrs.append(float(res.is_watermarked))
                spls.append(float(res.is_spliced))
            return {
                "n": len(zvs),
                "zv_arr": np.asarray(zvs),
                "zb_arr": np.asarray(zbs),
                "rho_arr": np.asarray(rhos),
                "stats": {
                    "n": len(zvs),
                    "mean_zv": round(float(np.mean(zvs)), 3),
                    "mean_zb": round(float(np.mean(zbs)), 3),
                    "std_zb": round(float(np.std(zbs)), 3),
                    "mean_rho": round(float(np.mean(rhos)), 3),
                    "attr_rate": round(float(np.mean(attrs)), 4),
                    "fixed_rule_splice_rate": round(float(np.mean(spls)), 4),
                },
            }

        sc_out = {
            "intact_orig": _eval_scen(lat_bit, funi_orig, zt_funi_clean),
            "paraphrase_rew1": _eval_scen(lat_bit, funi_rew1, zt_funi_rew1),
            "paraphrase_rew2": _eval_scen(lat_bit, funi_rew2, zt_funi_rew2),
            "dual_wm_rand_swap": _eval_scen(lat_bit, [funi_orig[rand_idx[i]] for i in range(n)], zt_funi_clean[rand_idx]),
            "hard_same_topic_swap": _eval_scen(lat_bit, [funi_orig[hard_idx[i]] for i in range(n)], zt_funi_clean[hard_idx]),
            "human_text_swap": _eval_scen(lat_bit, nowm_orig, zt_nowm_clean),
            "human_img_swap": _eval_scen(lat_nowm, funi_orig, zt_funi_clean),
            "num_tampered": _eval_scen(lat_bit, funi_num, zt_funi_clean, idxs=d_idx),
            "unwatermarked": _eval_scen(lat_nowm, nowm_orig, zt_nowm_clean),
        }
        summary["scenarios"][atk_name] = {k: v["stats"] for k, v in sc_out.items()}

        # Calibrate 1%-FAR threshold for intact_orig vs swapped, plus three-state decision (intact / uncertain / spliced)
        # Check both raw -zb and scale-invariant -rho
        integ = {}
        pairs = [
            ("orig_vs_rand", "intact_orig", "dual_wm_rand_swap"),
            ("orig_vs_hard", "intact_orig", "hard_same_topic_swap"),
            ("rew1_vs_rand", "paraphrase_rew1", "dual_wm_rand_swap"),
            ("rew1_vs_hard", "paraphrase_rew1", "hard_same_topic_swap"),
        ]
        for pname, neg_k, pos_k in pairs:
            zb_neg = sc_out[neg_k]["zb_arr"]
            zb_pos = sc_out[pos_k]["zb_arr"]
            auroc_zb, tpr1_zb, tau1_zb = compute_auroc_and_tpr_at_fpr(-zb_pos, -zb_neg, target_fpr=0.01)

            rho_neg = sc_out[neg_k]["rho_arr"]
            rho_pos = sc_out[pos_k]["rho_arr"]
            auroc_rho, tpr1_rho, tau1_rho = compute_auroc_and_tpr_at_fpr(-rho_pos, -rho_neg, target_fpr=0.01)

            integ[pname] = {
                "auroc_zb": round(auroc_zb, 4),
                "tpr_at_1pct_far_zb": round(tpr1_zb, 4),
                "at_1pct_far_zb": _pr_f1(-zb_pos, -zb_neg, tau1_zb),
                "at_zb_1.645": _pr_f1(-zb_pos, -zb_neg, -1.645),
                "auroc_rho": round(auroc_rho, 4),
                "tpr_at_1pct_far_rho": round(tpr1_rho, 4),
                "at_1pct_far_rho": _pr_f1(-rho_pos, -rho_neg, tau1_rho),
            }

        # Three-state triage via rho: spliced (rho < 0.35), uncertain (0.35 <= rho <= 0.65), intact (rho > 0.65)
        tri = {}
        for sk in ("intact_orig", "paraphrase_rew1", "dual_wm_rand_swap", "hard_same_topic_swap", "human_text_swap"):
            r = sc_out[sk]["rho_arr"]
            tri[sk] = {
                "intact_pct": round(float((r > 0.65).mean()), 4),
                "uncertain_pct": round(float(((r >= 0.35) & (r <= 0.65)).mean()), 4),
                "spliced_pct": round(float((r < 0.35).mean()), 4),
            }
        integ["three_state_rho_0.35_0.65"] = tri
        summary["integrity_eval"][atk_name] = integ

    summary["elapsed_s"] = round(time.time() - t_all, 1)
    _dump_json(v3 / "e3_binding_200_summary.json", summary)
    _dump_json(Path("docs/results/e3_binding_200_summary.json"), summary)
    print(f"[E3] ALL DONE in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
