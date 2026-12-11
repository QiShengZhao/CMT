"""Unified N=200 (100 MS-COCO + 100 ChartQA, zero ground-truth leak) benchmark combining:
  - Text: Frequency-stratified Unigram (400-sample disjoint corpus, delta=4.5, numeric-skip)
  - Image: L1-normalized + foreground-floored (p_v >= 0.70) domain-adaptive Flow Matching
Systems compared (paired same-seed):
  1. no_wm                 : unwatermarked baseline (empirical FPR across all attacks)
  2. baseline_kgw_fixed    : KGW ltw_cal text + fixed static_mid_velocity image
  3. funi_plus_fixed       : Freq-Unigram d4.5 text + fixed static_mid_velocity image
  4. funi_plus_adap_l1f70  : Freq-Unigram d4.5 text + adaptive_l1_f70 image
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageFilter
from transformers import CLIPModel, CLIPProcessor

from cmltw.attacks import QwenParaphraser
from cmltw.attacks.image_attacks import add_gaussian_noise, center_or_random_crop, jpeg_compress
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import (
    CalibratedMaxStoufferDetector,
    compute_text_z_score,
    compute_visual_fm_z_scores,
    compute_visual_fm_z_scores_sync,
)
from cmltw.eval import CLIPScoreEvaluator, compute_auroc_and_tpr_at_fpr
from cmltw.selector.network import CrossModalSelector
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector, VisualFMInjector
from diagnose_showo2_fm import compute_spatial_fidelity
from eval_freq_unigram_long import build_freq_stratified_mask, build_numeric_token_mask, score_unigram
from run_stage_b2_joint_eval import _sync_z_to_equiv_z
from run_stage_d1_large200 import build_public_200_suite, compute_clip_fid, compute_lpips_batch

DENSE_GRID = tuple(round(a, 2) for a in np.arange(1.0, 0.299, -0.05))
IMAGE_ATTACKS = [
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
TEXT_ATTACKS = ["clean", "rew1", "rew2", "trunc50"]


def _load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _dump_json(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


@torch.inference_mode()
def generate_freq_unigram_batch(
    adapter: ShowO2Adapter,
    prompts: list[str],
    max_new_tokens: int,
    mask_gpu: torch.Tensor,
    num_mask_gpu: torch.Tensor,
    delta: float = 4.5,
    skip_numeric: bool = True,
    temperature: float = 0.8,
    top_p: float = 0.95,
) -> list[tuple[str, list[int], float]]:
    """Left-padded batched KV-cache generation for frequency-stratified Unigram with numeric protection."""
    b = len(prompts)
    if b == 0:
        return []
    tok = adapter.tokenizer
    sys_ids = tok("system\nYou are a helpful assistant.<|im_end|>", add_special_tokens=False)["input_ids"]
    role_a = tok("\n<|im_start|>user\n", add_special_tokens=False)["input_ids"]
    role_b = tok("\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    seqs = [[adapter.showo_token_ids["bos_id"]] + sys_ids + role_a + tok(p, add_special_tokens=False)["input_ids"] + role_b for p in prompts]
    max_len = max(len(s) for s in seqs)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else adapter.showo_token_ids["eos_id"]

    input_ids = torch.full((b, max_len), int(pad_id), dtype=torch.long, device=adapter.device)
    valid_mask = torch.zeros((b, max_len), dtype=torch.bool, device=adapter.device)
    cur_pos = []
    for i, s in enumerate(seqs):
        input_ids[i, max_len - len(s) :] = torch.tensor(s, dtype=torch.long, device=adapter.device)
        valid_mask[i, max_len - len(s) :] = True
        cur_pos.append(len(s))

    position_ids = (valid_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
    causal_2d = torch.tril(torch.ones((max_len, max_len), dtype=torch.bool, device=adapter.device))
    eye_2d = torch.eye(max_len, dtype=torch.bool, device=adapter.device)
    attn_mask_4d = ((causal_2d.unsqueeze(0) & valid_mask.unsqueeze(1)) | eye_2d.unsqueeze(0)).unsqueeze(1)

    gen: list[list[int]] = [[] for _ in range(b)]
    pts: list[list[float]] = [[] for _ in range(b)]
    finished = [False] * b
    eos_id, tok_eos = adapter.showo_token_ids["eos_id"], tok.eos_token_id
    bias = delta * mask_gpu.to(torch.float32).unsqueeze(0)
    past_kv = None
    ones_col = torch.ones((b, 1), dtype=torch.bool, device=adapter.device)
    next_pos = torch.tensor(cur_pos, dtype=torch.long, device=adapter.device)

    for _ in range(max_new_tokens):
        if all(finished):
            break
        out = adapter.model.showo(
            input_ids=input_ids, attention_mask=attn_mask_4d, position_ids=position_ids,
            use_cache=True, past_key_values=past_kv, output_hidden_states=False,
        )
        past_kv = out.past_key_values
        logits = out.logits[:, -1, :].float()
        top1s = torch.argmax(logits, dim=-1).tolist()
        for i in range(b):
            if finished[i]:
                continue
            t1 = int(top1s[i])
            if skip_numeric and 0 <= t1 < num_mask_gpu.numel() and bool(num_mask_gpu[t1].item()):
                pts[i].append(0.0)
            else:
                logits[i : i + 1] = logits[i : i + 1] + bias
                pts[i].append(1.0)

        scaled = logits / max(temperature, 1e-5)
        s_log, s_idx = torch.sort(scaled, descending=True)
        cp = torch.cumsum(F.softmax(s_log, dim=-1), dim=-1)
        rm = cp > top_p
        rm[:, 1:] = rm[:, :-1].clone()
        rm[:, 0] = False
        s_log[rm] = float("-inf")
        nt_list = s_idx.gather(-1, torch.multinomial(F.softmax(s_log, dim=-1), 1)).squeeze(-1).tolist()

        step_ids = []
        for i, nt in enumerate(nt_list):
            if finished[i] or nt == eos_id or nt == tok_eos:
                finished[i] = True
                step_ids.append(int(pad_id))
            else:
                gen[i].append(int(nt))
                step_ids.append(int(nt))

        input_ids = torch.tensor(step_ids, dtype=torch.long, device=adapter.device).unsqueeze(1)
        attn_mask_4d = torch.cat([attn_mask_4d[:, :, -1:, :], ones_col.unsqueeze(1).unsqueeze(1)], dim=-1)
        position_ids = next_pos.unsqueeze(1)
        next_pos = next_pos + 1

    return [(tok.decode(g, skip_special_tokens=True), g, float(np.mean(p)) if p else 0.0) for g, p in zip(gen, pts)]


def build_leakfree_suite(n_coco: int = 100, n_chartqa: int = 100, offset_coco: int = 0, offset_chartqa: int = 0) -> list[dict]:
    raw = build_public_200_suite(
        coco_json=Path("data/coco/captions_500.json"),
        n_coco=offset_coco + n_coco,
        n_chartqa=offset_chartqa + n_chartqa,
    )
    coco_part = raw[: offset_coco + n_coco][offset_coco:]
    chart_part = raw[offset_coco + n_coco :][offset_chartqa:]
    suite = []
    for it in coco_part + chart_part:
        c = dict(it)
        c["max_new_tokens"] = 220
        if c["domain"] == "chartqa_sci":
            q = c["image_prompt"].replace("A clean scientific chart on white background illustrating: ", "")
            c["text_prompt"] = f"Chart analysis question: {q} Give a detailed 160-word analytical explanation of what the chart measures and how to interpret it."
            c["gt_val"] = None
            c["gt_str"] = None
        else:
            c["text_prompt"] = c["text_prompt"].replace("80-word", "170-word")
        suite.append(c)
    return suite


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-coco", type=int, default=100)
    ap.add_argument("--n-chartqa", type=int, default=100)
    ap.add_argument("--out-dir", default="outputs/unified_v3_200")
    ap.add_argument("--text-batch-size", type=int, default=16)
    ap.add_argument("--batch-size-gen", type=int, default=8)
    ap.add_argument("--batch-size-inv", type=int, default=12)
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    out = Path(args.out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "zv").mkdir(parents=True, exist_ok=True)

    suite = build_leakfree_suite(n_coco=args.n_coco, n_chartqa=args.n_chartqa)
    n = len(suite)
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
    tok, vocab = adapter.tokenizer, adapter.vocab_size
    km = DualLayerKeyManager(master_key=b"cm-ltw-unified-v3-key")
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=3.5)
    vis_inj = VisualFMInjector(km, gamma_vis=0.25, orthogonal_channels=True, bind_channel_frac=0.375)

    # Disjoint 400-text frequency-stratified mask
    if args.n_coco <= 100 and args.n_chartqa <= 100 and Path("outputs/stage_d2_large600/texts_no_wm.json").exists():
        d2_texts = _load_json("outputs/stage_d2_large600/texts_no_wm.json")
        disjoint_ids = [tok.encode(x["txt"], add_special_tokens=False) for x in (d2_texts[100:300] + d2_texts[400:600])]
    else:
        cp_cal = out / "calib_400_texts.json"
        if cp_cal.exists():
            disjoint_ids = _load_json(cp_cal)
        else:
            cal_suite = build_leakfree_suite(n_coco=200, n_chartqa=200, offset_coco=args.n_coco, offset_chartqa=args.n_chartqa)
            disjoint_ids = []
            for s in range(0, len(cal_suite), args.text_batch_size):
                chunk = cal_suite[s : s + args.text_batch_size]
                res = adapter.generate_text_batch_with_stats(
                    prompts=[it["text_prompt"] for it in chunk], max_new_tokens_list=[220] * len(chunk), mode="no_wm"
                )
                disjoint_ids.extend([[int(x) for x in ids] for _, ids, _, _ in res])
            _dump_json(cp_cal, disjoint_ids)
            print(f"[V3] Generated {len(disjoint_ids)} disjoint calibration texts.", flush=True)
    mask_cpu = build_freq_stratified_mask(disjoint_ids, vocab, seed=202612)
    num_mask_cpu = build_numeric_token_mask(tok, vocab)
    mask_gpu, num_gpu = mask_cpu.to(device), num_mask_cpu.to(device)

    # 1. Text generation & paraphrasing (3 text kinds: no_wm, kgw_ltw, funi_d45)
    tp = out / "texts.json"
    if tp.exists():
        texts = _load_json(tp)
    else:
        t0 = time.time()
        texts = {}
        ltw_thresh = 0.14
        all_ents = []
        for kind, tmode in [("no_wm", "no_wm"), ("kgw_ltw", "ltw_entropy")]:
            lst = []
            for s in range(0, n, args.text_batch_size):
                chunk = suite[s : s + args.text_batch_size]
                res = adapter.generate_text_batch_with_stats(
                    prompts=[it["text_prompt"] for it in chunk],
                    max_new_tokens_list=[220] * len(chunk),
                    mode=tmode, text_injector=text_inj if tmode != "no_wm" else None,
                    ltw_entropy_thresh=ltw_thresh,
                )
                for off, (txt, ids, ents, pt) in enumerate(res):
                    if kind == "no_wm":
                        all_ents.extend(ents)
                    pm = float(np.mean(pt)) if pt else 0.0
                    lst.append({"idx": s + off, "txt": txt, "txt_ids": [int(x) for x in ids], "p_t_mean": pm,
                                "r_text_eff": pm * min(1.0, len(ids) / 220.0)})
            if kind == "no_wm":
                ltw_thresh = float(np.quantile(all_ents, 0.60))
                print(f"[V3] calibrated ltw_thresh={ltw_thresh:.4f}", flush=True)
            texts[kind] = lst

        funi_lst = []
        for s in range(0, n, args.text_batch_size):
            chunk = suite[s : s + args.text_batch_size]
            res = generate_freq_unigram_batch(adapter, [it["text_prompt"] for it in chunk], 220, mask_gpu, num_gpu, delta=4.5, skip_numeric=True)
            for off, (txt, ids, pm) in enumerate(res):
                funi_lst.append({"idx": s + off, "txt": txt, "txt_ids": [int(x) for x in ids], "p_t_mean": pm,
                                 "r_text_eff": pm * min(1.0, len(ids) / 220.0)})
        texts["funi_d45"] = funi_lst
        texts["_ltw_thresh"] = ltw_thresh
        print(f"[V3] 3 text sets generated in {time.time()-t0:.1f}s", flush=True)

        # Paraphrase with Qwen2.5-3B (temporarily unload ShowO2 to free VRAM? Wait: 16.6GB + 6GB fits? Better offload ShowO2 to CPU or reload!)
        adapter.model.to("cpu")
        torch.cuda.empty_cache()
        para = QwenParaphraser()
        para.load()
        for kind in ("no_wm", "kgw_ltw", "funi_d45"):
            lst = texts[kind]
            r1 = para.paraphrase_batch([x["txt"] for x in lst], batch_size=16, max_new_tokens=240)
            r2 = para.paraphrase_batch(r1, batch_size=16, max_new_tokens=240)
            for x, a, b in zip(lst, r1, r2):
                ids = x["txt_ids"]
                r1_ids = tok.encode(a, add_special_tokens=False)
                r2_ids = tok.encode(b, add_special_tokens=False)
                t50_ids = ids[: max(4, len(ids) // 2)]
                if kind == "kgw_ltw":
                    x["z_t"] = {k: compute_text_z_score(s_ids, km, vocab, 0.25) for k, s_ids in zip(TEXT_ATTACKS, (ids, r1_ids, r2_ids, t50_ids))}
                else:
                    x["z_t"] = {k: score_unigram(s_ids, mask_cpu) for k, s_ids in zip(TEXT_ATTACKS, (ids, r1_ids, r2_ids, t50_ids))}
                x["rew1_txt"], x["rew2_txt"] = a, b
        para.unload()
        del para
        gc.collect()
        adapter.model.to(device)
        torch.cuda.empty_cache()
        _dump_json(tp, texts)

    # Text-to-no_wm CLIP-Text similarity (semantic fidelity of generated text)
    clip_m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(device).eval()
    clip_p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)
    def _clip_txt_embs(lst):
        outs = []
        for s in range(0, len(lst), 64):
            inp = clip_p(text=lst[s : s + 64], padding=True, truncation=True, return_tensors="pt").to(device)
            with torch.no_grad():
                outs.append(F.normalize(clip_m.get_text_features(**inp).float(), dim=-1).cpu())
        return torch.cat(outs, 0)
    emb_nowm_t = _clip_txt_embs([x["txt"] for x in texts["no_wm"]])
    txt_sim_by_kind = {
        k: float((_clip_txt_embs([x["txt"] for x in texts[k]]) * emb_nowm_t).sum(dim=-1).mean().item())
        for k in ("no_wm", "kgw_ltw", "funi_d45")
    }
    del clip_m, clip_p
    torch.cuda.empty_cache()

    # 2. Visual generation across 4 paired systems
    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    fixed_z0 = torch.randn((n, adapter.image_latent_dim, h_lat, w_lat),
                           generator=torch.Generator(device="cpu").manual_seed(2026), dtype=torch.float32)

    # (sys_name, txt_kind, vis_mode, adapt)
    systems = [
        ("no_wm", "no_wm", "no_wm", False),
        ("baseline_kgw_fixed", "kgw_ltw", "static_mid_velocity", False),
        ("funi_plus_fixed", "funi_d45", "static_mid_velocity", False),
        ("funi_plus_adap_l1f70", "funi_d45", "mid_velocity", True),
    ]
    meta_p = out / "gen_meta.json"
    meta = _load_json(meta_p) if meta_p.exists() else {}
    img_prompts = [it["image_prompt"] for it in suite]

    for sys_name, t_kind, v_mode, adapt in systems:
        d = out / "images" / sys_name
        d.mkdir(parents=True, exist_ok=True)
        if sys_name in meta and all((d / f"{it['sample_id']}.png").exists() for it in suite):
            continue
        t0 = time.time()
        src = texts[t_kind]
        gain_ref = meta.get("no_wm", {}).get("ref_var_median") if adapt else None
        gains, vars_, cfgs = [], [], []
        for s in range(0, n, args.batch_size_gen):
            e = min(n, s + args.batch_size_gen)
            res = adapter.generate_image_batch_selective(
                image_prompts=img_prompts[s:e], preceding_texts=[src[i]["txt"] for i in range(s, e)],
                wm_mode=v_mode, vis_injector=vis_inj if v_mode != "no_wm" else None, key_manager=km,
                selector=selector if v_mode == "mid_velocity" else None, init_noise=fixed_z0[s:e],
                mid_start_step=4, mid_end_step=14, preserve_energy=(v_mode == "mid_velocity"),
                r_text_values=[src[i]["r_text_eff"] for i in range(s, e)],
                spatial_contrast_gamma=1.5 if v_mode == "mid_velocity" else 1.0,
                exact_rms=(v_mode == "mid_velocity"), invertibility_weight=(v_mode == "mid_velocity"),
                adaptive_gain_ref=gain_ref, gain_min=0.82, gain_max=1.30,
                p_v_floor=0.70 if v_mode == "mid_velocity" else 0.0,
                norm_mode="l1" if v_mode == "mid_velocity" else "rms",
            )
            for j, r in enumerate(res):
                r["image"].save(d / f"{suite[s + j]['sample_id']}.png")
                gains.append(float(r["applied_gain"]))
                vars_.append(float(r["x1_raw_var"]))
                if sys_name == "no_wm":
                    cfgs.append(r["cfg_sens_map"].cpu())
            torch.cuda.empty_cache()
        m = {"gains": gains, "vars": vars_}
        if sys_name == "no_wm":
            m["ref_var_median"] = float(np.median(vars_))
            torch.save(cfgs, out / "cfg_maps_no_wm.pt")
        meta[sys_name] = m
        _dump_json(meta_p, meta)
        print(f"[V3] images {sys_name:20s} done in {time.time()-t0:.1f}s (mean gain {np.mean(gains):.3f})", flush=True)

    # 3. Visual fidelity (LPIPS, FG_SSIM, PSNR, CLIPScore, CLIP-ImgSim, CLIP-FID)
    fp = out / "fidelity.json"
    if fp.exists():
        fid_all = _load_json(fp)
    else:
        import lpips
        clip_eval = CLIPScoreEvaluator()
        clip_eval.load()
        lp_fn = lpips.LPIPS(net="alex").to(device).eval()
        ref_imgs = [Image.open(out / "images" / "no_wm" / f"{it['sample_id']}.png").convert("RGB") for it in suite]
        ref_cfgs = torch.load(out / "cfg_maps_no_wm.pt")
        ref_embs = clip_eval.get_image_embeddings(ref_imgs, batch_size=32)
        c_mask = np.array([it["domain"] == "coco_nat" for it in suite], bool)
        q_mask = ~c_mask
        fid_all = {"per_sys": {}}
        for sys_name, *_ in systems:
            imgs = [Image.open(out / "images" / sys_name / f"{it['sample_id']}.png").convert("RGB") for it in suite]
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

    # 4. Image attack sweep (dense_to_0.3 for crops)
    for atk_name, fn, sync in IMAGE_ATTACKS:
        for sys_name, t_kind, *_ in systems:
            cp = out / "zv" / f"{sys_name}__{atk_name}.json"
            if cp.exists():
                continue
            t0 = time.time()
            prec_texts = [x["txt"] for x in texts[t_kind]]
            base = [Image.open(out / "images" / sys_name / f"{it['sample_id']}.png").convert("RGB") for it in suite]
            imgs = [fn(im, 700 + i) for i, im in enumerate(base)]
            recs = []
            for s in range(0, n, args.batch_size_inv):
                e = min(n, s + args.batch_size_inv)
                z0 = adapter.invert_image_batch(imgs[s:e], img_prompts[s:e], steps=15)
                for j in range(e - s):
                    i = s + j
                    lat = z0[j : j + 1].to(device)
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
            print(f"[V3] {atk_name:14s} {sys_name:20s} done in {time.time()-t0:.0f}s (mean zv {np.mean([r['zv_equiv'] for r in recs]):.2f})", flush=True)

    # 5. Aggregate full joint matrix & summary
    det = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    th = det.threshold
    doms = np.array([it["domain"] for it in suite])
    masks = {"all": np.ones(n, bool), "coco_nat": doms == "coco_nat", "chartqa_sci": doms == "chartqa_sci"}
    summary = {"n": n, "threshold": round(th, 4), "txt_clip_sim_vs_nowm": txt_sim_by_kind, "fidelity": {}, "text_only": {}, "joint": {}, "splice_auroc": {}}

    for sys_name, t_kind, *_ in systems:
        rows_f = fid_all["per_sys"][sys_name]["rows"]
        g_arr = np.array(meta[sys_name]["gains"])
        summary["fidelity"][sys_name] = {
            dn: {
                "lpips": round(float(np.mean([rows_f[i]["lpips"] for i in np.where(mk)[0]])), 4),
                "fg_ssim": round(float(np.mean([rows_f[i]["fg_ssim"] for i in np.where(mk)[0]])), 4),
                "psnr": round(float(np.mean([rows_f[i]["psnr"] for i in np.where(mk)[0]])), 2),
                "clip": round(float(np.mean([rows_f[i]["clip"] for i in np.where(mk)[0]])), 3),
                "clip_fid": fid_all["per_sys"][sys_name]["clip_fid"][dn],
                "gain": round(float(g_arr[mk].mean()), 3),
            } for dn, mk in masks.items()
        }
        zt = {ta: np.array([x["z_t"][ta] for x in texts[t_kind]]) for ta in TEXT_ATTACKS}
        summary["text_only"][sys_name] = {
            ta: {dn: round(float((zt[ta][mk] > th).mean()), 4) for dn, mk in masks.items()} for ta in TEXT_ATTACKS
        }
        summary["joint"][sys_name] = {}
        summary["splice_auroc"][sys_name] = {}
        for atk_name, _, _ in IMAGE_ATTACKS:
            zr = _load_json(out / "zv" / f"{sys_name}__{atk_name}.json")
            zv = np.array([r["zv_equiv"] for r in zr])
            summary["joint"][sys_name][atk_name] = {
                ta: {
                    dn: round(float((np.array([det.score(float(zt[ta][i]), float(zv[i]), 0.0).s_final for i in range(n)])[mk] > th).mean()), 4)
                    for dn, mk in masks.items()
                } for ta in TEXT_ATTACKS
            }
            if "zb_spliced" in zr[0]:
                a, _, _ = compute_auroc_and_tpr_at_fpr([r["zb"] for r in zr], [r["zb_spliced"] for r in zr], target_fpr=0.05)
                summary["splice_auroc"][sys_name][atk_name] = round(float(a), 4)

    summary["elapsed_s"] = round(time.time() - t_all, 1)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[V3] ALL DONE in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
