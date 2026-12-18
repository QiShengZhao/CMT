"""ICML M1 Strengthening Suite:
  1A. Fair Dense-15 Šidák crop-sync scoring for Tree-Ring & Gaussian Shading on Test=1,000 + missing no_wm__jpeg15 inversion.
  1B. Modern 2025 baseline PRC Watermark (Gunn et al., ICLR 2025) on N=200 paired suite (clean, jpeg15, crop75/50/30, regen t75/t50).
  1C. Full Test=1,000 text external baselines (KGW-LTW, Unigram, SynthID-Text, Freq-Unigram) + 2nd paraphraser family
      (HuggingFaceTB/SmolLM2-1.7B-Instruct) + Out-of-Sample E3 binding survival under SmolLM2 paraphrasing.
  1D. Adaptive attacks: (i) double Wan2.1 VAE re-encoding, (ii) JPEG30+Blur+ColorJitter combo, (iii) white-box PGD VAE latent removal,
      (iv) factual polarity & entity edit vs E3 binder, and (v) keyless forgery resistance (100 foreign candidates/img on Test=1,000).
"""
import argparse
import gc
import json
import math
import re
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from transformers import CLIPModel, CLIPProcessor

from cmltw.attacks import QwenParaphraser
from cmltw.attacks.image_attacks import center_or_random_crop, jpeg_compress
from cmltw.backbones.showo2_adapter import ShowO2Adapter, _resolve_hf_snapshot
from cmltw.detection import (
    CalibratedMaxStoufferDetector,
    compute_visual_fm_z_scores,
    sidak_early_exit_threshold,
    sync_z_to_equiv_z,
)
from cmltw.eval import CLIPScoreEvaluator, compute_auroc_and_tpr_at_fpr
from cmltw.watermark import ContrastiveBitBinder, DualLayerKeyManager, TextWatermarkInjector
from cmltw.watermark.external_baselines import (
    embed_prc_watermark,
    score_gaussian_shading_sync_z,
    score_gaussian_shading_z,
    score_prc_watermark_z,
    score_tree_ring_sync_z,
    score_tree_ring_z,
)
from cmltw.watermark.text_external_baselines import (
    build_global_unigram_mask,
    score_global_unigram,
    score_synthid_text,
)
from diagnose_showo2_fm import compute_spatial_fidelity
from eval_freq_unigram_long import build_numeric_token_mask, score_unigram
from run_stage_d1_large200 import compute_clip_fid, compute_lpips_batch
from run_text_external_baselines_200 import compute_qwen_ppl, generate_synthid_batch, numeric_jaccard
from run_unified_v3_200 import generate_freq_unigram_batch
from run_v4_phase2_ext_sota_1000 import DENSE_GRID, regenerate_image_batch_safe


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


@torch.inference_mode()
def _batched_early_exit_sync_vis_scores(
    latents_cpu: torch.Tensor,
    km: DualLayerKeyManager,
    orthogonal_channels: bool = True,
    bind_channel_frac: float = 0.375,
    is_crop: bool = False,
) -> list[float]:
    x_gpu = latents_cpu.float().cuda()
    n, c, h, w = x_gpu.shape
    c_bind = max(1, min(c - 1, int(round(c * bind_channel_frac)))) if (orthogonal_channels and c >= 2) else 0
    c_base = c - c_bind
    x_gpu = x_gpu[:, :c_base]
    g_base = torch.Generator(device="cpu").manual_seed(km.get_vis_base_seed(0) & ((1 << 63) - 1))
    pat_base = torch.randn((1, c_base, h, w), generator=g_base, dtype=torch.float32).cuda()
    m_dense = 3019
    z_exit = sidak_early_exit_threshold(2.7119, m_dense, margin=0.08)

    def _eval_scale(xb: torch.Tensor, area: float) -> float:
        lin = math.sqrt(float(area))
        ch = max(4, min(h, int(round(h * lin))))
        cw = max(4, min(w, int(round(w * lin))))
        xr = xb if (ch == h and cw == w) else F.interpolate(xb, size=(ch, cw), mode="bilinear", align_corners=False)
        xr = (xr - xr.mean()) / (xr.std() + 1e-8)
        corr = F.conv2d(pat_base, xr) / math.sqrt(float(c_base * ch * cw))
        return float(corr.max().item())

    out_zs = []
    for i in range(n):
        xb = x_gpu[i : i + 1]
        z1 = _eval_scale(xb, 1.0)
        if not is_crop:
            out_zs.append(z1)
            continue
        if z1 >= z_exit:
            out_zs.append(sync_z_to_equiv_z(z1, m_dense))
            continue
        best_z = z1
        for area in DENSE_GRID[1:]:
            z = _eval_scale(xb, area)
            if z > best_z:
                best_z = z
        out_zs.append(sync_z_to_equiv_z(best_z, m_dense))
    return out_zs


def _combo_distort(img: Image.Image) -> Image.Image:
    out = jpeg_compress(img, 30)
    out = out.filter(ImageFilter.GaussianBlur(radius=1.0))
    out = ImageEnhance.Brightness(out).enhance(1.06)
    out = ImageEnhance.Contrast(out).enhance(0.94)
    return out


_ANTONYM_PAIRS = [
    ("increase", "decrease"), ("increased", "decreased"), ("increasing", "decreasing"),
    ("higher", "lower"), ("highest", "lowest"), ("more", "less"),
    ("larger", "smaller"), ("largest", "smallest"), ("above", "below"),
    ("before", "after"), ("rise", "drop"), ("rose", "fell"), ("gain", "loss"),
    ("most", "least"), ("top", "bottom"), ("up", "down"), ("male", "female"),
]


def _factual_polarity_edit(txt: str) -> str:
    out = txt
    for a, b in _ANTONYM_PAIRS:
        if re.search(rf"\b{a}\b", out, flags=re.IGNORECASE):
            out = re.sub(rf"\b{a}\b", b, out, count=2, flags=re.IGNORECASE)
        elif re.search(rf"\b{b}\b", out, flags=re.IGNORECASE):
            out = re.sub(rf"\b{b}\b", a, out, count=2, flags=re.IGNORECASE)
    out = re.sub(r"[0-9]", lambda m: str((int(m.group(0)) + 5) % 10), out)
    if out == txt:
        out = txt.replace(" is ", " is not ", 1) if " is " in txt else ("Unlike reported, " + txt)
    return out


def _pgd_vae_attack_batch(
    adapter: ShowO2Adapter,
    imgs: list[Image.Image],
    pat_base: torch.Tensor,
    c_base: int,
    eps_px: float = 4.0 / 255.0,
    steps: int = 10,
) -> list[Image.Image]:
    """White-box PGD removal minimizing positive correlation with pat_base through frozen Wan2.1 VAE."""
    step_px = 0.6 / 255.0
    tensors = []
    for im in imgs:
        arr = (np.asarray(im.resize((adapter.resolution, adapter.resolution)), dtype=np.float32) / 127.5) - 1.0
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    x_orig = torch.stack(tensors, dim=0).unsqueeze(2).to(device=adapter.device, dtype=torch.float32)  # [B, 3, 1, H, W]
    delta = torch.zeros_like(x_orig, requires_grad=True)
    eps_norm = eps_px * 2.0  # [-1, 1] scale
    step_norm = step_px * 2.0
    pat_expand = pat_base.to(device=adapter.device, dtype=torch.float32).detach()
    pf = pat_expand.reshape(1, -1)
    denom = math.sqrt(float(pf.shape[1]))

    for p in adapter.vae.model.parameters():
        p.requires_grad_(False)

    for _ in range(steps):
        adv = torch.clamp(x_orig + delta, -1.0, 1.0)
        z_lat = adapter.vae.sample(adv).squeeze(2).float()  # [B, 16, 54, 54]
        xb = z_lat[:, :c_base].reshape(z_lat.shape[0], -1)
        xb = (xb - xb.mean(dim=1, keepdim=True)) / (xb.std(dim=1, keepdim=True) + 1e-8)
        corr = (xb * pf).sum(dim=1).mean() / denom
        grad = torch.autograd.grad(corr, delta)[0]
        with torch.no_grad():
            delta.sub_(step_norm * grad.sign())
            delta.clamp_(-eps_norm, eps_norm)
            delta.copy_(torch.clamp(x_orig + delta, -1.0, 1.0) - x_orig)

    with torch.no_grad():
        adv_final = torch.clamp(x_orig + delta, -1.0, 1.0).squeeze(2).cpu()
    out_imgs = []
    for k in range(adv_final.shape[0]):
        arr = ((adv_final[k].permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        out_imgs.append(Image.fromarray(arr))
    return out_imgs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-dir", default="outputs/v4_scale")
    ap.add_argument("--bs-gen", type=int, default=15)
    ap.add_argument("--bs-inv", type=int, default=30)
    ap.add_argument("--text-bs", type=int, default=120)
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda")

    v4 = Path(args.v4_dir)
    p2 = v4 / "phase2"
    t_dir = p2 / "test1000"
    ext_dir = t_dir / "ext_sota"
    m1_dir = v4 / "icml_m1"
    (m1_dir / "prc" / "images").mkdir(parents=True, exist_ok=True)
    (m1_dir / "prc" / "latents").mkdir(parents=True, exist_ok=True)
    (m1_dir / "prc" / "regen_images").mkdir(parents=True, exist_ok=True)
    (m1_dir / "adaptive" / "images").mkdir(parents=True, exist_ok=True)
    (m1_dir / "adaptive" / "latents").mkdir(parents=True, exist_ok=True)

    splits = _load_json(v4 / "splits.json")["splits"]
    test_items = [it for it in splits["test"] if it["domain"] == "coco_nat"][:500] + [
        it for it in splits["test"] if it["domain"] == "chartqa_sci"
    ][:500]
    n = len(test_items)
    assert n == 1000
    domains = [it["domain"] for it in test_items]
    img_prompts = [it["image_prompt"] for it in test_items]
    sub_idx = list(range(0, 100)) + list(range(500, 600))
    n_sub = len(sub_idx)
    sub_prompts = [img_prompts[i] for i in sub_idx]
    sub_idx_t = torch.tensor(sub_idx, dtype=torch.long)

    val_gate = _load_json(v4 / "val500_gate_summary.json")
    tau_sp = float(val_gate["e3_binding"]["calibrated_three_state_thresholds"]["tau_spliced"])
    tau_in = float(val_gate["e3_binding"]["calibrated_three_state_thresholds"]["tau_intact"])
    tau = 2.7119

    # ==================================================================
    # Part 1A & 1B & 1C-gen & 1D-visual: GPU work using Show-o2-1.5B
    # ==================================================================
    nowm_j15_path = t_dir / "latents" / "no_wm__jpeg15.pt"
    prc_img_dir = m1_dir / "prc" / "images" / "prc"
    prc_img_dir.mkdir(parents=True, exist_ok=True)
    prc_atks = [("clean", False), ("jpeg15", False), ("crop75", True), ("crop50", True), ("crop30", True), ("regen_t75", False), ("regen_t50", False)]
    prc_regen_specs = [("regen_t75", 0.75), ("regen_t50", 0.50)]

    adap_systems = ("no_wm", "A_fixed", "v4_robust", "v4_fidelity")
    adap_attacks = ("vae_2x", "combo", "pgd_vae")

    txt_test_path = p2 / "test1000_texts.json"
    txt_test = _load_json(txt_test_path)
    ext_txt_path = m1_dir / "test1000_text_ext.json"
    ext_txt = _load_json(ext_txt_path) if ext_txt_path.exists() else {}

    need_nowm_j15 = not nowm_j15_path.exists()
    need_prc_gen = len(list(prc_img_dir.glob("*.png"))) < n_sub
    need_prc_regen = any(len(list((m1_dir / "prc" / "regen_images" / rk).glob("*.png"))) < n_sub for rk, _ in prc_regen_specs)
    need_prc_inv = any(not (m1_dir / "prc" / "latents" / f"prc__{ak}.pt").exists() for ak, _ in prc_atks)
    need_txt_ext_gen = any(k not in ext_txt for k in ("kgw_ltw", "unigram_orig", "synthid_text"))
    need_adap_img = any(
        len(list((m1_dir / "adaptive" / "images" / ak / s).glob("*.png"))) < n_sub
        for ak in adap_attacks for s in adap_systems
    )
    need_adap_inv = any(
        not (m1_dir / "adaptive" / "latents" / f"{s}__{ak}.pt").exists()
        for ak in adap_attacks for s in adap_systems
    )

    if need_nowm_j15 or need_prc_gen or need_prc_regen or need_prc_inv or need_txt_ext_gen or need_adap_img or need_adap_inv:
        adapter = ShowO2Adapter(num_inference_steps=20)
        adapter.load(eager_attention=False)
        h_lat = adapter.latent_h * adapter.patch_size
        w_lat = adapter.latent_w * adapter.patch_size

        # 1. Missing Test=1,000 no_wm__jpeg15 inversion
        if need_nowm_j15:
            t0 = time.time()
            chunks = []
            nw_dir = t_dir / "images" / "no_wm"
            for s in range(0, n, args.bs_inv):
                e = min(n, s + args.bs_inv)
                imgs_b = [jpeg_compress(Image.open(nw_dir / f"{i:04d}.png").convert("RGB"), 15) for i in range(s, e)]
                chunks.append(adapter.invert_image_batch(imgs_b, img_prompts[s:e], steps=15).to(torch.bfloat16))
            torch.save(torch.cat(chunks, dim=0), nowm_j15_path)
            print(f"[1A] Inverted no_wm__jpeg15 (N=1000) in {time.time()-t0:.1f}s", flush=True)

        # 2. PRC 2025 N=200 Generation + Regen + Inversions
        if need_prc_gen:
            t0 = time.time()
            z0_sub = torch.cat(
                [torch.randn((1, adapter.image_latent_dim, h_lat, w_lat), generator=torch.Generator(device="cpu").manual_seed(20261200 + gi), dtype=torch.float32) for gi in sub_idx],
                dim=0,
            )
            z_prc = embed_prc_watermark(z0_sub)
            nowm_strs_sub = [txt_test["no_wm"][gi]["txt"] for gi in sub_idx]
            for s in range(0, n_sub, args.bs_gen):
                e = min(n_sub, s + args.bs_gen)
                if all((prc_img_dir / f"{j:04d}.png").exists() for j in range(s, e)):
                    continue
                res = adapter.generate_image_batch_selective(sub_prompts[s:e], nowm_strs_sub[s:e], wm_mode="no_wm", init_noise=z_prc[s:e])
                for k, it in enumerate(res):
                    it["image"].save(prc_img_dir / f"{s + k:04d}.png")
            print(f"[1B] Generated PRC N=200 in {time.time()-t0:.1f}s", flush=True)

        if need_prc_regen:
            for rk, t_st in prc_regen_specs:
                rd = m1_dir / "prc" / "regen_images" / rk
                rd.mkdir(parents=True, exist_ok=True)
                if len(list(rd.glob("*.png"))) == n_sub:
                    continue
                t0 = time.time()
                for s in range(0, n_sub, 10):
                    e = min(n_sub, s + 10)
                    if all((rd / f"{j:04d}.png").exists() for j in range(s, e)):
                        continue
                    in_im = [Image.open(prc_img_dir / f"{j:04d}.png").convert("RGB") for j in range(s, e)]
                    out_im = regenerate_image_batch_safe(adapter, in_im, sub_prompts[s:e], t_start=t_st, guidance_scale=3.0, num_steps=20, seed=999)
                    for k, im in enumerate(out_im):
                        im.save(rd / f"{s + k:04d}.png")
                print(f"[1B] Regen {rk} for PRC DONE in {time.time()-t0:.1f}s", flush=True)

        if need_prc_inv:
            for ak, _ in prc_atks:
                lf = m1_dir / "prc" / "latents" / f"prc__{ak}.pt"
                if lf.exists():
                    continue
                t0 = time.time()
                chunks = []
                for s in range(0, n_sub, args.bs_inv):
                    e = min(n_sub, s + args.bs_inv)
                    if ak.startswith("regen_"):
                        sd = m1_dir / "prc" / "regen_images" / ak
                        imgs_b = [Image.open(sd / f"{j:04d}.png").convert("RGB") for j in range(s, e)]
                    else:
                        imgs_b = []
                        for j in range(s, e):
                            im = Image.open(prc_img_dir / f"{j:04d}.png").convert("RGB")
                            if ak == "jpeg15":
                                im = jpeg_compress(im, 15)
                            elif ak == "crop75":
                                im = center_or_random_crop(im, 0.75, seed=202612 + sub_idx[j])
                            elif ak == "crop50":
                                im = center_or_random_crop(im, 0.50, seed=202612 + sub_idx[j])
                            elif ak == "crop30":
                                im = center_or_random_crop(im, 0.30, seed=202612 + sub_idx[j])
                            imgs_b.append(im)
                    chunks.append(adapter.invert_image_batch(imgs_b, sub_prompts[s:e], steps=15).to(torch.bfloat16))
                torch.save(torch.cat(chunks, dim=0), lf)
                print(f"[1B] Inverted prc / {ak} in {time.time()-t0:.1f}s", flush=True)

        # 3. Full Test=1,000 external text baseline generation (KGW-LTW, Unigram-Orig, SynthID-Text)
        if need_txt_ext_gen:
            vocab = adapter.vocab_size
            t_prompts = [it["text_prompt"] for it in test_items]
            if "kgw_ltw" not in ext_txt:
                t0 = time.time()
                km_txt = DualLayerKeyManager(master_key=b"cm-ltw-v4-master-key")
                inj_kgw = TextWatermarkInjector(km_txt, gamma=0.25, delta=4.5)
                kgw_list = []
                for s in range(0, n, args.text_bs):
                    e = min(n, s + args.text_bs)
                    res = adapter.generate_text_batch_with_stats(t_prompts[s:e], [220] * (e - s), mode="ltw_entropy", text_injector=inj_kgw, ltw_entropy_thresh=0.1232)
                    for txt, ids, _, _ in res:
                        kgw_list.append({"txt": txt, "ids": [int(x) for x in ids]})
                ext_txt["kgw_ltw"] = kgw_list
                _dump_json(ext_txt_path, ext_txt)
                print(f"[1C] Generated kgw_ltw Test=1000 in {time.time()-t0:.1f}s", flush=True)

            if "unigram_orig" not in ext_txt:
                t0 = time.time()
                uni_mask_gpu = build_global_unigram_mask(vocab, gamma=0.5, seed=202406).to(device)
                dummy_num = torch.zeros(vocab, dtype=torch.bool, device=device)
                uni_list = []
                for s in range(0, n, args.text_bs):
                    e = min(n, s + args.text_bs)
                    res = generate_freq_unigram_batch(adapter, t_prompts[s:e], max_new_tokens=220, mask_gpu=uni_mask_gpu, num_mask_gpu=dummy_num, delta=4.5, skip_numeric=False)
                    for txt, ids, _ in res:
                        uni_list.append({"txt": txt, "ids": [int(x) for x in ids]})
                ext_txt["unigram_orig"] = uni_list
                _dump_json(ext_txt_path, ext_txt)
                print(f"[1C] Generated unigram_orig Test=1000 in {time.time()-t0:.1f}s", flush=True)

            if "synthid_text" not in ext_txt:
                t0 = time.time()
                syn_list = []
                for s in range(0, n, 64):
                    e = min(n, s + 64)
                    res = generate_synthid_batch(adapter, t_prompts[s:e], max_new_tokens=220, num_layers=30)
                    for txt, ids in res:
                        syn_list.append({"txt": txt, "ids": [int(x) for x in ids]})
                ext_txt["synthid_text"] = syn_list
                _dump_json(ext_txt_path, ext_txt)
                print(f"[1C] Generated synthid_text Test=1000 in {time.time()-t0:.1f}s", flush=True)

        # 4. Adaptive Visual Attacks (N=200: vae_2x, combo, pgd_vae)
        if need_adap_img:
            km_vis = DualLayerKeyManager(master_key=b"cm-ltw-v4-master-key", lsh_bits=64)
            c_bind = max(1, min(16 - 1, int(round(16 * 0.375))))
            c_base = 16 - c_bind
            g_b = torch.Generator(device="cpu").manual_seed(km_vis.get_vis_base_seed(0) & ((1 << 63) - 1))
            pat_base = torch.randn((1, c_base, h_lat, w_lat), generator=g_b, dtype=torch.float32)

            for s_name in adap_systems:
                src_d = t_dir / "images" / s_name
                for ak in adap_attacks:
                    ad = m1_dir / "adaptive" / "images" / ak / s_name
                    ad.mkdir(parents=True, exist_ok=True)
                    if len(list(ad.glob("*.png"))) == n_sub:
                        continue
                    t0 = time.time()
                    if ak == "combo":
                        for j, gi in enumerate(sub_idx):
                            _combo_distort(Image.open(src_d / f"{gi:04d}.png").convert("RGB")).save(ad / f"{j:04d}.png")
                    elif ak == "vae_2x":
                        with torch.inference_mode():
                            for s in range(0, n_sub, 4):
                                e = min(n_sub, s + 4)
                                ims = [Image.open(src_d / f"{sub_idx[j]:04d}.png").convert("RGB") for j in range(s, e)]
                                arr = np.stack([(np.asarray(im, dtype=np.float32) / 127.5) - 1.0 for im in ims], axis=0)
                                t_img = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device=adapter.device, dtype=adapter.dtype)
                                for _ in range(2):
                                    z_l = adapter.vae.sample(t_img.unsqueeze(2)).squeeze(2)
                                    t_img = adapter.vae.batch_decode(z_l.unsqueeze(2)).squeeze(2).to(adapter.dtype)
                                t_img = t_img.float().clamp(-1.0, 1.0).cpu()
                                for k in range(t_img.shape[0]):
                                    im_o = ((t_img[k].permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
                                    Image.fromarray(im_o).save(ad / f"{s + k:04d}.png")
                    elif ak == "pgd_vae":
                        for s in range(0, n_sub, 6):
                            e = min(n_sub, s + 6)
                            ims = [Image.open(src_d / f"{sub_idx[j]:04d}.png").convert("RGB") for j in range(s, e)]
                            out_p = _pgd_vae_attack_batch(adapter, ims, pat_base, c_base=c_base, eps_px=4.0 / 255.0, steps=10)
                            for k, im_o in enumerate(out_p):
                                im_o.save(ad / f"{s + k:04d}.png")
                    print(f"[1D] Generated adaptive {ak} / {s_name} in {time.time()-t0:.1f}s", flush=True)

        if need_adap_inv:
            for ak in adap_attacks:
                for s_name in adap_systems:
                    lf = m1_dir / "adaptive" / "latents" / f"{s_name}__{ak}.pt"
                    if lf.exists():
                        continue
                    t0 = time.time()
                    ad = m1_dir / "adaptive" / "images" / ak / s_name
                    chunks = []
                    for s in range(0, n_sub, args.bs_inv):
                        e = min(n_sub, s + args.bs_inv)
                        imgs_b = [Image.open(ad / f"{j:04d}.png").convert("RGB") for j in range(s, e)]
                        chunks.append(adapter.invert_image_batch(imgs_b, sub_prompts[s:e], steps=15).to(torch.bfloat16))
                    torch.save(torch.cat(chunks, dim=0), lf)
                    print(f"[1D] Inverted {ak} / {s_name} in {time.time()-t0:.1f}s", flush=True)

        del adapter.model, adapter.vae
        del adapter
        gc.collect()
        torch.cuda.empty_cache()

    # ==================================================================
    # Part 1A & 1B & 1D Scoring (Fair Sync + PRC + Adaptive Visual)
    # ==================================================================
    print("[Scoring] Evaluating Fair Sync + PRC + Adaptive Visual ...", flush=True)
    ext_sota_attacks = ("clean", "jpeg15", "crop75", "crop50", "crop30")
    lat_nw_clean = torch.load(t_dir / "latents/no_wm__clean.pt", map_location="cpu", weights_only=True)
    lat_nw_j15 = torch.load(nowm_j15_path, map_location="cpu", weights_only=True)
    lat_nw_crop50 = torch.load(t_dir / "latents/no_wm__crop50.pt", map_location="cpu", weights_only=True)

    # Exact Test=1,000 no_wm JPEG15 FPR for CM-LTW
    km = DualLayerKeyManager(master_key=b"cm-ltw-v4-master-key", lsh_bits=64)
    det_base = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    zt_nowm = np.array([x["zt"] for x in txt_test["no_wm"]], dtype=np.float32)
    zt_rew1 = np.array([x["zt_rew1"] for x in txt_test["funi_d45"]], dtype=np.float32)

    nw_j15_zv = _batched_early_exit_sync_vis_scores(lat_nw_j15, km, is_crop=False)
    nw_j15_vis_fpr = float(np.mean([z > tau for z in nw_j15_zv]))
    nw_j15_jnt_fpr = float(np.mean([det_base.score(float(zt_nowm[i]), float(nw_j15_zv[i]), 0.0).is_watermarked for i in range(n)]))

    fair_sync_out = {}
    for s_name, sc_nosync, sc_sync in [
        ("tree_ring", score_tree_ring_z, score_tree_ring_sync_z),
        ("gaussian_shading", score_gaussian_shading_z, score_gaussian_shading_sync_z),
    ]:
        lc_nw = lat_nw_clean.cuda()
        l5_nw = lat_nw_crop50.cuda()
        lj_nw = lat_nw_j15.cuda()
        d = {
            "null_fpr_clean_nosync": round(float(np.mean([sc_nosync(lc_nw[i : i + 1]) > tau for i in range(n)])), 4),
            "null_fpr_clean_sync": round(float(np.mean([sc_sync(lc_nw[i : i + 1]) > tau for i in range(n)])), 4),
            "null_fpr_jpeg15_nosync": round(float(np.mean([sc_nosync(lj_nw[i : i + 1]) > tau for i in range(n)])), 4),
            "null_fpr_crop50_sync": round(float(np.mean([sc_sync(l5_nw[i : i + 1]) > tau for i in range(n)])), 4),
            "attacks": {},
        }
        for ak in ext_sota_attacks:
            lg = torch.load(ext_dir / "latents" / f"{s_name}__{ak}.pt", map_location="cpu", weights_only=True).cuda()
            z_ns = [sc_nosync(lg[i : i + 1]) for i in range(n)]
            z_sy = [sc_sync(lg[i : i + 1]) for i in range(n)]
            h_ns = np.asarray([1.0 if z > tau else 0.0 for z in z_ns], dtype=np.float64)
            h_sy = np.asarray([1.0 if z > tau else 0.0 for z in z_sy], dtype=np.float64)
            d["attacks"][ak] = {
                "nosync_tpr": round(float(h_ns.mean()), 4),
                "nosync_ci95": _bootstrap_ci(h_ns),
                "sync_tpr": round(float(h_sy.mean()), 4),
                "sync_ci95": _bootstrap_ci(h_sy),
                "sync_mean_z": round(float(np.mean(z_sy)), 3),
            }
            del lg
        del lc_nw, l5_nw, lj_nw
        torch.cuda.empty_cache()
        fair_sync_out[s_name] = d

    # Fidelity & Robustness for PRC (N=200) and Adaptive Attacks (N=200)
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval()
    nowm_sub_imgs = [Image.open(t_dir / "images/no_wm" / f"{gi:04d}.png").convert("RGB") for gi in sub_idx]
    cfg_sens_sub = torch.load(t_dir / "cfg_sens_test1000.pt", map_location="cpu", weights_only=True)[sub_idx_t]
    clip_eval = CLIPScoreEvaluator()
    clip_eval.load()
    nowm_sub_embs = clip_eval.get_image_embeddings(nowm_sub_imgs, batch_size=32)

    prc_imgs = [Image.open(prc_img_dir / f"{j:04d}.png").convert("RGB") for j in range(n_sub)]
    prc_lp = np.asarray(compute_lpips_batch(lpips_fn, prc_imgs, nowm_sub_imgs, device=device, batch_size=32), dtype=np.float64)
    prc_fg = np.asarray([compute_spatial_fidelity(prc_imgs[j], nowm_sub_imgs[j], cfg_sens_sub[j : j + 1])["fg_ssim"] for j in range(n_sub)], dtype=np.float64)
    prc_embs = clip_eval.get_image_embeddings(prc_imgs, batch_size=32)
    prc_cs = np.asarray(clip_eval.score_batch(prc_imgs, sub_prompts, batch_size=32), dtype=np.float64)
    prc_cfid = float(compute_clip_fid(prc_embs, nowm_sub_embs))
    clip_eval.unload()
    del clip_eval

    prc_out = {
        "fidelity": {
            "lpips": round(float(prc_lp.mean()), 4),
            "lpips_ci95": _bootstrap_ci(prc_lp),
            "fg_ssim": round(float(prc_fg.mean()), 4),
            "fg_ssim_ci95": _bootstrap_ci(prc_fg),
            "clip_score": round(float(prc_cs.mean()), 4),
            "clip_fid": round(prc_cfid, 4),
        },
        "null_fpr_clean": round(float(np.mean([score_prc_watermark_z(lat_nw_clean[gi : gi + 1].cuda()) > tau for gi in sub_idx])), 4),
        "null_fpr_jpeg15": round(float(np.mean([score_prc_watermark_z(lat_nw_j15[gi : gi + 1].cuda()) > tau for gi in sub_idx])), 4),
        "null_fpr_crop50": round(float(np.mean([score_prc_watermark_z(lat_nw_crop50[gi : gi + 1].cuda()) > tau for gi in sub_idx])), 4),
        "attacks": {},
    }
    for ak, _ in prc_atks:
        lg = torch.load(m1_dir / "prc" / "latents" / f"prc__{ak}.pt", map_location="cpu", weights_only=True).cuda()
        zs = [score_prc_watermark_z(lg[j : j + 1]) for j in range(n_sub)]
        hits = np.asarray([1.0 if z > tau else 0.0 for z in zs], dtype=np.float64)
        prc_out["attacks"][ak] = {
            "mean_z": round(float(np.mean(zs)), 3),
            "vis_only_tpr": round(float(hits.mean()), 4),
            "vis_only_ci95": _bootstrap_ci(hits),
        }
        del lg
    torch.cuda.empty_cache()

    # Adaptive visual scoring
    adap_vis_out = {}
    for ak in adap_attacks:
        adap_vis_out[ak] = {}
        for s_name in adap_systems:
            ad = m1_dir / "adaptive" / "images" / ak / s_name
            aims = [Image.open(ad / f"{j:04d}.png").convert("RGB") for j in range(n_sub)]
            orig_sys_imgs = [Image.open(t_dir / "images" / s_name / f"{gi:04d}.png").convert("RGB") for gi in sub_idx]
            lp_vs_nowm = float(np.mean(compute_lpips_batch(lpips_fn, aims, nowm_sub_imgs, device=device, batch_size=32)))
            lp_delta = float(np.mean(compute_lpips_batch(lpips_fn, aims, orig_sys_imgs, device=device, batch_size=32)))
            lg = torch.load(m1_dir / "adaptive" / "latents" / f"{s_name}__{ak}.pt", map_location="cpu", weights_only=True)
            zvs = _batched_early_exit_sync_vis_scores(lg, km, is_crop=False)
            vhits = np.asarray([1.0 if z > tau else 0.0 for z in zvs], dtype=np.float64)
            jhits = np.asarray([
                1.0 if det_base.score(float(zt_nowm[gi]) if s_name == "no_wm" else float(zt_rew1[gi]), float(zv), 0.0).is_watermarked else 0.0
                for gi, zv in zip(sub_idx, zvs)
            ], dtype=np.float64)
            adap_vis_out[ak][s_name] = {
                "lpips_vs_nowm": round(lp_vs_nowm, 4),
                "lpips_attack_delta": round(lp_delta, 4),
                "mean_zv": round(float(np.mean(zvs)), 3),
                "vis_only_tpr": round(float(vhits.mean()), 4),
                "vis_only_ci95": _bootstrap_ci(vhits),
                "joint_rew1_tpr": round(float(jhits.mean()), 4),
                "joint_rew1_ci95": _bootstrap_ci(jhits),
            }

    del lpips_fn
    gc.collect()
    torch.cuda.empty_cache()

    # ==================================================================
    # Part 1C: Full Test=1,000 Text Baselines + SmolLM2-1.7B + E3 SmolLM2
    # ==================================================================
    print("[1C] Paraphrasing & scoring Test=1,000 text external baselines ...", flush=True)
    # Get Show-o2 tokenizer cheaply (load LLM tokenizer only without heavy weights)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(_resolve_hf_snapshot("Qwen/Qwen2.5-1.5B-Instruct"), local_files_only=True)
    vocab_size = 151669
    # Match exact Show-o2 extended vocab length if needed
    calib = _load_json(v4 / "funi_calib_val500.json")
    vocab_size = int(calib["vocab_size"])
    frz = _load_json(p2 / "funi_frozen_v4.json")
    funi_mask = torch.zeros(vocab_size, dtype=torch.bool)
    funi_mask[torch.tensor(frz["funi_green_indices"], dtype=torch.long)] = True
    uni_mask = build_global_unigram_mask(vocab_size, gamma=0.5, seed=202406)
    km_txt = DualLayerKeyManager(master_key=b"cm-ltw-v4-master-key")
    from cmltw.detection import compute_text_z_score

    # Step 1C.1: Qwen2.5-3B paraphrases + PPL on all 5 Test=1,000 systems
    qwen_ppl_path = m1_dir / "text_1000_qwen_done.json"
    if not qwen_ppl_path.exists():
        para_q = QwenParaphraser()
        para_q.load()
        q_ppls = {}
        for sys_k, src_list in [
            ("no_wm", txt_test["no_wm"]),
            ("funi_d45", txt_test["funi_d45"]),
            ("kgw_ltw", ext_txt["kgw_ltw"]),
            ("unigram_orig", ext_txt["unigram_orig"]),
            ("synthid_text", ext_txt["synthid_text"]),
        ]:
            q_ppls[sys_k] = round(compute_qwen_ppl(para_q, [x["txt"] for x in src_list], batch_size=16), 3)
            if sys_k in ("kgw_ltw", "unigram_orig", "synthid_text") and "rew1_qwen" not in src_list[0]:
                r1s = para_q.paraphrase_batch([x["txt"] for x in src_list], batch_size=32, max_new_tokens=240)
                for rec, r1 in zip(src_list, r1s):
                    rec["rew1_qwen"] = r1
        _dump_json(ext_txt_path, ext_txt)
        _dump_json(qwen_ppl_path, {"qwen3b_ppl": q_ppls})
        para_q.unload()
        del para_q
        gc.collect()
        torch.cuda.empty_cache()
    q_ppls = _load_json(qwen_ppl_path)["qwen3b_ppl"]

    # Step 1C.2: 2nd Independent LLM Family (SmolLM2-1.7B-Instruct) Paraphrases on Test=1,000
    smol_path = m1_dir / "text_1000_smollm2.json"
    smol_res = _load_json(smol_path) if smol_path.exists() else {}
    needed_smol = [
        (sys_k, src_list)
        for sys_k, src_list in [
            ("no_wm", txt_test["no_wm"]),
            ("funi_d45", txt_test["funi_d45"]),
            ("kgw_ltw", ext_txt["kgw_ltw"]),
            ("unigram_orig", ext_txt["unigram_orig"]),
            ("synthid_text", ext_txt["synthid_text"]),
        ]
        if sys_k not in smol_res
    ]
    if needed_smol:
        print(f"[1C] Loading HuggingFaceTB/SmolLM2-1.7B-Instruct for {len(needed_smol)} systems ...", flush=True)
        para_s = QwenParaphraser(model_path="HuggingFaceTB/SmolLM2-1.7B-Instruct", local_files_only=False)
        para_s.load()
        for sys_k, src_list in needed_smol:
            t0 = time.time()
            smol_res[sys_k] = para_s.paraphrase_batch([x["txt"] for x in src_list], batch_size=16, max_new_tokens=200)
            _dump_json(smol_path, smol_res)
            print(f"  [SmolLM2 Rew1] {sys_k:14s} (N=1000) in {time.time()-t0:.1f}s", flush=True)
        para_s.unload()
        del para_s
        gc.collect()
        torch.cuda.empty_cache()

    # CLIP-Text semantic similarity & numeric Jaccard on Test=1,000 texts
    clip_m_name = _resolve_hf_snapshot("openai/clip-vit-base-patch32")
    clip_tok = CLIPProcessor.from_pretrained(clip_m_name, local_files_only=True)
    clip_mod = CLIPModel.from_pretrained(clip_m_name, local_files_only=True).to(device).eval()

    @torch.inference_mode()
    def _clip_txt_embs(strs: list[str]) -> torch.Tensor:
        out = []
        for s in range(0, len(strs), 64):
            inp = clip_tok(text=strs[s : s + 64], return_tensors="pt", padding=True, truncation=True, max_length=77).to(device)
            feat = clip_mod.get_text_features(**inp)
            out.append(F.normalize(feat.float(), dim=-1).cpu())
        return torch.cat(out, dim=0)

    nowm_txt_list = [x["txt"] for x in txt_test["no_wm"]]
    nowm_txt_emb = _clip_txt_embs(nowm_txt_list)
    txt_bench = {}
    for sys_k, src_list in [
        ("no_wm", txt_test["no_wm"]),
        ("kgw_ltw", ext_txt["kgw_ltw"]),
        ("unigram_orig", ext_txt["unigram_orig"]),
        ("synthid_text", ext_txt["synthid_text"]),
        ("funi_d45", txt_test["funi_d45"]),
    ]:
        orig_t = [x["txt"] for x in src_list]
        orig_ids = [x["ids"] for x in src_list]
        q_rew = [x.get("rew1_txt" if sys_k in ("no_wm", "funi_d45") else "rew1_qwen", "") for x in src_list]
        s_rew = smol_res[sys_k]

        sys_emb = _clip_txt_embs(orig_t)
        clip_sim = float((sys_emb * nowm_txt_emb).sum(dim=-1).mean().item())
        cqa_jacc = float(np.mean([numeric_jaccard(orig_t[i], nowm_txt_list[i]) for i in range(500, 1000)]))

        def _score_ids(id_seq: list[int]) -> float:
            if sys_k in ("no_wm", "funi_d45"):
                return score_unigram(id_seq, funi_mask)
            if sys_k == "unigram_orig":
                return score_global_unigram(id_seq, uni_mask)
            if sys_k == "kgw_ltw":
                return compute_text_z_score(id_seq, km_txt, vocab_size, gamma=0.25)
            return score_synthid_text(id_seq)

        z_c = [_score_ids(ids) for ids in orig_ids]
        z_t50 = [_score_ids(ids[: max(4, len(ids) // 2)]) for ids in orig_ids]
        z_q = [_score_ids(tok.encode(t, add_special_tokens=False)) for t in q_rew]
        z_sm = [_score_ids(tok.encode(t, add_special_tokens=False)) for t in s_rew]
        txt_bench[sys_k] = {
            "mean_len_tokens": round(float(np.mean([len(ids) for ids in orig_ids])), 2),
            "clip_text_sim": round(clip_sim, 4),
            "qwen3b_ppl": q_ppls[sys_k],
            "chartqa_num_jaccard": round(cqa_jacc, 4),
            "clean_tpr": round(float(np.mean([z > tau for z in z_c])), 4),
            "trunc50_tpr": round(float(np.mean([z > tau for z in z_t50])), 4),
            "qwen3b_rew1_tpr": round(float(np.mean([z > tau for z in z_q])), 4),
            "smollm2_rew1_tpr": round(float(np.mean([z > tau for z in z_sm])), 4),
        }
    del clip_mod, clip_tok
    gc.collect()
    torch.cuda.empty_cache()

    # Step 1C.3 & 1D-binder: Extract Show-o2 hidden embeddings for SmolLM2 Rew1 & Factual Polarity Edits
    emb_dict = torch.load(p2 / "test1000_text_hidden.pt", map_location="cpu", weights_only=True)
    extra_emb_path = m1_dir / "text_hidden_smol_polarity.pt"
    funi_orig_strs = [x["txt"] for x in txt_test["funi_d45"]]
    funi_smol_strs = smol_res["funi_d45"]
    d_idx = [i for i, s in enumerate(funi_orig_strs) if re.search(r"[0-9]", s)][:200]
    pol_edit_strs = [_factual_polarity_edit(funi_orig_strs[i]) for i in d_idx]

    if not extra_emb_path.exists():
        adapter = ShowO2Adapter(num_inference_steps=20)
        adapter.load(eager_attention=False)
        e_smol = adapter.extract_text_hidden_embeddings(funi_smol_strs, batch_size=32, max_length=384)
        e_pol = adapter.extract_text_hidden_embeddings(pol_edit_strs, batch_size=32, max_length=384)
        torch.save({"smol_rew1": e_smol, "polarity_edit": e_pol}, extra_emb_path)
        del adapter.model, adapter.vae
        del adapter
        gc.collect()
        torch.cuda.empty_cache()
    extra_emb = torch.load(extra_emb_path, map_location="cpu", weights_only=True)

    b_ckpt = torch.load(v4 / "checkpoints/binder_v4_pure64.pt", map_location="cpu", weights_only=False)
    binder = ContrastiveBitBinder(input_dim=3072, hidden_dim=1024, out_bits=64)
    binder.load_state_dict(b_ckpt["state_dict"])
    binder.eval()

    sig_lookup: dict[str, int] = {}
    for s_list, vecs in [
        (funi_orig_strs, emb_dict["test_orig"]),
        ([x["rew1_txt"] for x in txt_test["funi_d45"]], emb_dict["test_rew1"]),
        (funi_smol_strs, extra_emb["smol_rew1"]),
        (pol_edit_strs, extra_emb["polarity_edit"]),
    ]:
        for st, ev in zip(s_list, vecs):
            if st not in sig_lookup:
                sig_lookup[st] = binder.encode_sig_int(ev, text=None, hybrid_lex_bits=0)

    km_e3 = DualLayerKeyManager(master_key=b"cm-ltw-v4-master-key", lsh_bits=64, direct_bit_encoder=lambda s: sig_lookup[s])
    det_frozen = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak", rho_spliced_thresh=tau_sp, rho_intact_thresh=tau_in)
    zt_orig = np.array([x["zt_orig"] for x in txt_test["funi_d45"]], dtype=np.float32)
    zt_smol = np.array([score_unigram(tok.encode(s, add_special_tokens=False), funi_mask) for s in funi_smol_strs], dtype=np.float32)

    test_orig_np = emb_dict["test_orig"].numpy()
    sim_mat = test_orig_np @ test_orig_np.T
    hard_idx = np.zeros(n, dtype=np.int64)
    for i in range(n):
        row = sim_mat[i].copy()
        for j in range(n):
            if j == i or domains[j] != domains[i]:
                row[j] = -1e9
        hard_idx[i] = int(np.argmax(row))
    rng_sw = np.random.default_rng(202612)
    rand_idx = np.array([int(rng_sw.choice([j for j in range(n) if j != i])) for i in range(n)], dtype=np.int64)

    lat_robust_cl = torch.load(t_dir / "latents/v4_robust__clean.pt", map_location="cpu", weights_only=True)
    lat_robust_j5 = torch.load(t_dir / "latents/v4_robust__jpeg50.pt", map_location="cpu", weights_only=True)

    def _sc_e3(lat_t: torch.Tensor, txts: list[str], zts: np.ndarray, idxs=None):
        u_idx = list(range(len(txts))) if idxs is None else idxs
        rhos, spl, intact = [], [], []
        for k_pos, img_i in enumerate(u_idx):
            txt_s = txts[k_pos] if idxs is not None else txts[img_i]
            zv, zb = compute_visual_fm_z_scores(lat_t[img_i : img_i + 1].float(), txt_s, km_e3, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True)
            r = det_frozen.score(float(zts[img_i]), float(zv), float(zb))
            rhos.append(r.rho_bind)
            spl.append(1.0 if r.integrity_state == "spliced" else 0.0)
            intact.append(1.0 if r.integrity_state == "intact" else 0.0)
        return np.asarray(rhos, dtype=np.float32), round(float(np.mean(spl)), 4), round(float(np.mean(intact)), 4)

    smol_e3_out = {}
    for atk_lbl, lt in [("clean", lat_robust_cl), ("jpeg50", lat_robust_j5)]:
        r_sm, spl_sm, int_sm = _sc_e3(lt, funi_smol_strs, zt_smol)
        r_rd, spl_rd, _ = _sc_e3(lt, [funi_orig_strs[i] for i in rand_idx], zt_orig[rand_idx])
        r_hd, spl_hd, _ = _sc_e3(lt, [funi_orig_strs[i] for i in hard_idx], zt_orig[hard_idx])
        auc_sr, tpr1_sr, _ = compute_auroc_and_tpr_at_fpr(-r_rd, -r_sm, target_fpr=0.01)
        auc_sh, tpr1_sh, _ = compute_auroc_and_tpr_at_fpr(-r_hd, -r_sm, target_fpr=0.01)
        smol_e3_out[atk_lbl] = {
            "smol_false_splice": spl_sm,
            "smol_intact_rate": int_sm,
            "smol_vs_rand_auroc": round(float(auc_sr), 4),
            "smol_vs_rand_tpr1": round(float(tpr1_sr), 4),
            "smol_vs_hard_auroc": round(float(auc_sh), 4),
            "smol_vs_hard_tpr1": round(float(tpr1_sh), 4),
        }

    # Factual polarity edit (N=200)
    r_o_sub, _, int_o_sub = _sc_e3(lat_robust_cl, [funi_orig_strs[i] for i in d_idx], zt_orig, idxs=d_idx)
    r_p_sub, spl_p_sub, int_p_sub = _sc_e3(lat_robust_cl, pol_edit_strs, zt_orig, idxs=d_idx)
    auc_pol, tpr1_pol, _ = compute_auroc_and_tpr_at_fpr(-r_p_sub, -r_o_sub, target_fpr=0.01)

    # Vectorized exact keyless forgery test on Test=1,000 (999 foreign candidates per image in < 0.1s)
    c_bind = 6
    c_base = 10
    _, _, h_l, w_l = lat_robust_cl.shape
    n_elem = c_bind * h_l * w_l
    g_car = torch.Generator(device="cpu").manual_seed(km_e3.get_vis_bitwise_carrier_seed() & ((1 << 63) - 1))
    g_perm = torch.Generator(device="cpu").manual_seed(km_e3.get_vis_bitwise_perm_seed() & ((1 << 63) - 1))
    base_pat = torch.randn((n_elem,), generator=g_car, dtype=torch.float32)
    perm_f = torch.randperm(n_elem, generator=g_perm)
    bit_assign = torch.arange(n_elem, dtype=torch.long) % 64
    g_base_pat = torch.Generator(device="cpu").manual_seed(km_e3.get_vis_base_seed(0) & ((1 << 63) - 1))
    pat_b = torch.randn((c_base * h_l * w_l,), generator=g_base_pat, dtype=torch.float32)

    xb_all = lat_robust_cl[:, :c_base].float().reshape(n, -1)
    xb_all = (xb_all - xb_all.mean(dim=1, keepdim=True)) / (xb_all.std(dim=1, keepdim=True) + 1e-8)
    zv_all = (xb_all @ pat_b) / math.sqrt(float(c_base * h_l * w_l))

    xd_all = lat_robust_cl[:, c_base:].float().reshape(n, -1)
    xd_all = (xd_all - xd_all.mean(dim=1, keepdim=True)) / (xd_all.std(dim=1, keepdim=True) + 1e-8)
    prod_perm = xd_all[:, perm_f] * base_pat[perm_f].unsqueeze(0)  # [N, n_elem]
    blk_corr = torch.zeros((n, 64), dtype=torch.float32)
    blk_corr.index_add_(1, bit_assign, prod_perm)
    blk_corr /= math.sqrt(float(n_elem))

    sig_mat = torch.tensor(
        [[1.0 if ((sig_lookup[s] >> b) & 1) else -1.0 for b in range(64)] for s in funi_orig_strs],
        dtype=torch.float32,
    )  # [N, 64]
    zb_mat = blk_corr @ sig_mat.T  # [N_img, N_txt]
    rho_mat = (zb_mat / math.sqrt(float(c_bind))) / torch.clamp(zv_all.unsqueeze(1) / math.sqrt(float(c_base)), min=1e-3)
    rho_mat.fill_diagonal_(-1e9)

    # Evaluate both random-100 foreign pool and full-999 foreign pool
    rng_f = np.random.default_rng(777)
    max_rho_100 = []
    for i in range(n):
        cands = rng_f.choice([j for j in range(n) if j != i], size=100, replace=False)
        max_rho_100.append(float(rho_mat[i, cands].max().item()))
    max_rho_100_arr = np.asarray(max_rho_100, dtype=np.float32)
    max_rho_999_arr = rho_mat.max(dim=1).values.numpy()

    adap_binder_out = {
        "factual_polarity_edit_n200": {
            "n": len(d_idx),
            "auroc_rho": round(float(auc_pol), 4),
            "tpr_at_1pct_far": round(float(tpr1_pol), 4),
            "spliced_rate": spl_p_sub,
            "intact_leak_rate": int_p_sub,
        },
        "keyless_forgery_100cands_n1000": {
            "n_images": n,
            "cands_per_image": 100,
            "mean_max_rho": round(float(max_rho_100_arr.mean()), 4),
            "pass_tau_intact_0.50_rate": round(float((max_rho_100_arr > tau_in).mean()), 4),
            "pass_tau_spliced_0.273_rate": round(float((max_rho_100_arr >= tau_sp).mean()), 4),
        },
        "keyless_forgery_999cands_n1000": {
            "n_images": n,
            "cands_per_image": 999,
            "mean_max_rho": round(float(max_rho_999_arr.mean()), 4),
            "pass_tau_intact_0.50_rate": round(float((max_rho_999_arr > tau_in).mean()), 4),
            "pass_tau_spliced_0.273_rate": round(float((max_rho_999_arr >= tau_sp).mean()), 4),
        },
    }

    summary = {
        "no_wm_test1000_jpeg15": {
            "vis_only_fpr": round(nw_j15_vis_fpr, 4),
            "joint_rew1_fpr": round(nw_j15_jnt_fpr, 4),
        },
        "fair_crop_sync_external_sota_1000": fair_sync_out,
        "prc_2025_baseline_200": prc_out,
        "test1000_text_external_and_smollm2": txt_bench,
        "e3_smollm2_paraphrase_1000": smol_e3_out,
        "adaptive_visual_attacks_200": adap_vis_out,
        "adaptive_binder_attacks": adap_binder_out,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    _dump_json(m1_dir / "icml_m1_summary.json", summary)
    _dump_json(Path("docs/results/icml_m1_summary.json"), summary)
    print(f"[ICML M1 DONE] in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
