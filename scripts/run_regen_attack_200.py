"""Flow-Matching Regeneration Attack evaluation on saved N=200 images from outputs/unified_v3_200.

Tests two generative regeneration strengths (SDEdit/FlowEdit style):
  - regen_t75: z_t = 0.75 * z_1 + 0.25 * eps, then ODE denoise from t=0.75 -> 1.0 (with CFG=3.0)
  - regen_t50: z_t = 0.50 * z_1 + 0.50 * eps, then ODE denoise from t=0.50 -> 1.0 (with CFG=3.0)
Also records post-regeneration LPIPS vs original no_wm image and joint detection under rew1/rew2/clean text.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import CalibratedMaxStoufferDetector, compute_visual_fm_z_scores
from cmltw.watermark import DualLayerKeyManager
from run_stage_d1_large200 import compute_lpips_batch
from run_unified_v3_200 import TEXT_ATTACKS, build_leakfree_suite

SYSTEMS = [
    ("no_wm", "no_wm"),
    ("baseline_kgw_fixed", "kgw_ltw"),
    ("funi_plus_fixed", "funi_d45"),
    ("funi_plus_adap_l1f70", "funi_d45"),
]


@torch.inference_mode()
def regenerate_image_batch(
    adapter: ShowO2Adapter,
    images: list[Image.Image],
    prompts: list[str],
    t_start: float = 0.75,
    guidance_scale: float = 3.0,
    num_steps: int = 20,
    seed: int = 999,
) -> list[Image.Image]:
    b = len(images)
    img_tensors = []
    for image in images:
        resized = image.convert("RGB").resize((adapter.resolution, adapter.resolution), resample=Image.BICUBIC)
        arr = (np.asarray(resized, dtype=np.float32) / 255.0) * 2.0 - 1.0
        img_tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
    batch_img = torch.stack(img_tensors, dim=0).to(device=adapter.device, dtype=adapter.dtype)
    z_1 = adapter.vae.sample(batch_img.unsqueeze(2)).squeeze(2).float()

    g = torch.Generator(device="cpu").manual_seed(seed)
    eps = torch.randn(z_1.shape, generator=g, dtype=torch.float32).to(adapter.device)
    z_cur = (float(t_start) * z_1 + (1.0 - float(t_start)) * eps).to(adapter.dtype)

    text_tokens, mod_pos, block_mask, seq_len = adapter._prepare_t2i_inputs(prompts, guidance_scale)
    t_grid = adapter._build_time_grid(num_steps, time_shifting_factor=3.0)
    # Integrate over sub-intervals where t >= t_start
    for s in range(len(t_grid) - 1):
        t_a = float(t_grid[s].item())
        t_b = float(t_grid[s + 1].item())
        if t_b <= t_start:
            continue
        t_cur = max(t_a, t_start)
        dt = t_b - t_cur
        z_in = torch.cat([z_cur, z_cur], dim=0) if guidance_scale > 0 else z_cur
        t_vec = torch.full((z_in.shape[0],), t_cur, device=adapter.device, dtype=adapter.dtype)
        _, v_out = adapter.model(
            text_tokens,
            image_latents=z_in,
            t=t_vec,
            attention_mask=block_mask,
            modality_positions=mod_pos,
            first_frame_as_cond=False,
            only_denoise_last_image=False,
            guidance_scale=guidance_scale,
            output_hidden_states=True,
            max_seq_len=seq_len,
        )
        if guidance_scale > 0:
            v_cond, v_uncond = torch.chunk(v_out, 2, dim=0)
            v_cfg = v_uncond + guidance_scale * (v_cond - v_uncond)
        else:
            v_cfg = v_out
        z_cur = (z_cur.float() + dt * v_cfg.float()).to(adapter.device, dtype=adapter.dtype)

    decoded = adapter.vae.batch_decode(z_cur.unsqueeze(2)).squeeze(2)
    imgs_np = torch.clamp((decoded.float() + 1.0) / 2.0 * 255.0, 0.0, 255.0)
    imgs_np = imgs_np.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
    return [Image.fromarray(imgs_np[i]) for i in range(b)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-dir", default="outputs/unified_v3_200")
    ap.add_argument("--regen-batch-size", type=int, default=6)
    ap.add_argument("--inv-batch-size", type=int, default=12)
    args = ap.parse_args()

    t_all = time.time()
    v3 = Path(args.v3_dir)
    suite = build_leakfree_suite(n_coco=100, n_chartqa=100)
    n = len(suite)
    texts = json.loads((v3 / "texts.json").read_text(encoding="utf-8"))
    img_prompts = [it["image_prompt"] for it in suite]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)
    km = DualLayerKeyManager(master_key=b"cm-ltw-unified-v3-key")

    import lpips
    lp_fn = lpips.LPIPS(net="alex").to(device).eval()
    ref_imgs = [Image.open(v3 / "images" / "no_wm" / f"{it['sample_id']}.png").convert("RGB") for it in suite]

    regen_specs = [("regen_t75", 0.75), ("regen_t50", 0.50)]
    lpips_regen = {}

    for atk_name, t_start in regen_specs:
        lpips_regen[atk_name] = {}
        for sys_name, t_kind in SYSTEMS:
            cp = v3 / "zv" / f"{sys_name}__{atk_name}.json"
            if cp.exists():
                continue
            t0 = time.time()
            base_imgs = [Image.open(v3 / "images" / sys_name / f"{it['sample_id']}.png").convert("RGB") for it in suite]
            prec_texts = [x["txt"] for x in texts[t_kind]]
            regen_imgs = []
            for s in range(0, n, args.regen_batch_size):
                e = min(n, s + args.regen_batch_size)
                r_batch = regenerate_image_batch(
                    adapter, base_imgs[s:e], img_prompts[s:e], t_start=t_start, guidance_scale=3.0, seed=900 + s
                )
                regen_imgs.extend(r_batch)
                torch.cuda.empty_cache()

            recs = []
            for s in range(0, n, args.inv_batch_size):
                e = min(n, s + args.inv_batch_size)
                z0 = adapter.invert_image_batch(regen_imgs[s:e], img_prompts[s:e], steps=15)
                for j in range(e - s):
                    i = s + j
                    lat = z0[j : j + 1].to(device)
                    zv, zb = compute_visual_fm_z_scores(lat, prec_texts[i], km, orthogonal_channels=True, bind_channel_frac=0.375)
                    recs.append({"zv": float(zv), "zb": float(zb), "zv_equiv": float(zv)})
                torch.cuda.empty_cache()

            lv = compute_lpips_batch(lp_fn, regen_imgs, ref_imgs, device=device, batch_size=16)
            lpips_regen[atk_name][sys_name] = round(float(np.mean(lv)), 4)
            cp.write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")
            print(f"[Regen] {atk_name:10s} {sys_name:20s} done in {time.time()-t0:.0f}s | "
                  f"mean_zv={np.mean([r['zv'] for r in recs]):.2f} | lpips_vs_nowm={lpips_regen[atk_name][sys_name]:.4f}", flush=True)

    # Summarize
    det = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    th = det.threshold
    doms = np.array([it["domain"] for it in suite])
    masks = {"all": np.ones(n, bool), "coco_nat": doms == "coco_nat", "chartqa_sci": doms == "chartqa_sci"}
    out_sum = {"n": n, "threshold": round(th, 4), "lpips_vs_nowm": lpips_regen, "image_only": {}, "joint": {}}
    for atk_name, _ in regen_specs:
        out_sum["image_only"][atk_name] = {}
        out_sum["joint"][atk_name] = {}
        for sys_name, t_kind in SYSTEMS:
            zr = json.loads((v3 / "zv" / f"{sys_name}__{atk_name}.json").read_text(encoding="utf-8"))
            zv = np.array([r["zv_equiv"] for r in zr])
            zt = {ta: np.array([x["z_t"][ta] for x in texts[t_kind]]) for ta in TEXT_ATTACKS}
            out_sum["image_only"][atk_name][sys_name] = {dn: round(float((zv[mk] > th).mean()), 4) for dn, mk in masks.items()}
            out_sum["joint"][atk_name][sys_name] = {
                ta: {
                    dn: round(float((np.array([det.score(float(zt[ta][i]), float(zv[i]), 0.0).s_final for i in range(n)])[mk] > th).mean()), 4)
                    for dn, mk in masks.items()
                } for ta in TEXT_ATTACKS
            }
    out_sum["elapsed_s"] = round(time.time() - t_all, 1)
    (v3 / "regen_summary.json").write_text(json.dumps(out_sum, indent=2), encoding="utf-8")
    print("\n=== REGEN SUMMARY (joint rew1, all / coco / chart) ===")
    for atk_name, _ in regen_specs:
        print(f"-- {atk_name}")
        for sys_name, _ in SYSTEMS:
            print(f"  {sys_name:20s}: img_only={out_sum['image_only'][atk_name][sys_name]} | "
                  f"rew1={out_sum['joint'][atk_name][sys_name]['rew1']} | clean_txt={out_sum['joint'][atk_name][sys_name]['clean']}")
    print(f"[Regen] Done in {out_sum['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
