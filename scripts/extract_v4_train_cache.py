"""High-VRAM (>=20 GB target) resumable cache extraction for CM-LTW v4.

Extracts all strictly disjoint training & validation data from Train (1,600) + Val/Cal (500) = 2,100:
  Pass 1 (Show-o2):
    - Generate Val (500) `no_wm` texts -> calibrate `Freq-Unigram` (`funi_calib_val500.json`)
    - Generate Train+Val (2,100) `funi_d45` texts
    - Run 20-step clean Show-o2 Flow-Matching ODE on Train+Val (2,100) in shards of 100
      using auto-probed `batch_size` targeting 20.0-22.5 GB VRAM
    - Compute `ref_var_median` strictly from `val_cal` shards
  Pass 2 (Qwen2.5-3B):
    - Paraphrase Train+Val (2,100) `funi_d45` texts -> `rew1` with auto-probed batch size
  Pass 3 (Show-o2 frozen LLM hidden states, zero 77-token truncation):
    - Extract [N, 3072] layers (-6, -1) pooled embeddings for train/val orig, rew1, tokdrop, num_tampered, val no_wm
"""
import argparse
import gc
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cmltw.attacks import QwenParaphraser
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from eval_freq_unigram_long import build_freq_stratified_mask, build_numeric_token_mask
from run_unified_v3_200 import generate_freq_unigram_batch


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _tamper_digits(txt: str) -> str:
    return re.sub(r"[0-9]", lambda m: str((int(m.group(0)) + 3) % 10), txt)


def _word_drop_aug(txt: str, seed: int, drop_prob: float = 0.12) -> str:
    words = txt.split()
    if len(words) < 12:
        return txt
    rng = np.random.default_rng(seed)
    kept = [w for w in words if rng.random() >= drop_prob]
    return " ".join(kept) if len(kept) >= 6 else txt


def _probe_text_batch_size(adapter: ShowO2Adapter, sample_prompts: list[str], funi_mask_gpu, num_mask_gpu) -> tuple[int, float]:
    best_bs = 32
    best_gb = 0.0
    for bs in (32, 48, 64, 96, 128, 160):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            prompts = [sample_prompts[i % len(sample_prompts)] for i in range(bs)]
            _ = generate_freq_unigram_batch(
                adapter, prompts, max_new_tokens=32, mask_gpu=funi_mask_gpu, num_mask_gpu=num_mask_gpu, delta=4.5
            )
            torch.cuda.synchronize()
            res_gb = torch.cuda.max_memory_reserved() / 1e9
            print(f"  [Probe TextGen] bs={bs}: max_reserved={res_gb:.2f} GB", flush=True)
            if res_gb <= 22.6:
                best_bs, best_gb = bs, res_gb
            if res_gb >= 20.2:
                break
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"  [Probe TextGen] bs={bs}: OOM, stopping probe", flush=True)
                torch.cuda.empty_cache()
                break
            raise
    torch.cuda.empty_cache()
    return best_bs, best_gb


def _probe_t2i_batch_size(adapter: ShowO2Adapter, sample_prompts: list[str], target_low_gb: float = 20.0, target_high_gb: float = 22.9) -> tuple[int, float]:
    best_bs = 10
    best_gb = 0.0
    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    for bs in (10, 11):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            prompts = [sample_prompts[i % len(sample_prompts)] for i in range(bs)]
            with torch.inference_mode():
                text_tokens, mod_pos, block_mask, seq_len = adapter._prepare_t2i_inputs(prompts, guidance_scale=5.0)
                z_cur = torch.randn((bs, adapter.image_latent_dim, h_lat, w_lat), dtype=adapter.dtype, device=adapter.device)
                z_in = torch.cat([z_cur, z_cur], dim=0)
                t_vec = torch.full((z_in.shape[0],), 0.25, device=adapter.device, dtype=adapter.dtype)
                _, v_out = adapter.model(
                    text_tokens,
                    image_latents=z_in,
                    t=t_vec,
                    attention_mask=block_mask,
                    modality_positions=mod_pos,
                    first_frame_as_cond=False,
                    only_denoise_last_image=False,
                    guidance_scale=5.0,
                    output_hidden_states=True,
                    max_seq_len=seq_len,
                )
                del z_in, z_cur, v_out, text_tokens, mod_pos, block_mask
            torch.cuda.synchronize()
            res_gb = torch.cuda.max_memory_reserved() / 1e9
            alloc_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"  [Probe T2I] bs={bs}: max_alloc={alloc_gb:.2f} GB, max_reserved={res_gb:.2f} GB", flush=True)
            if res_gb <= target_high_gb:
                best_bs, best_gb = bs, res_gb
            if res_gb >= target_low_gb:
                break
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"  [Probe T2I] bs={bs}: OOM, stopping probe", flush=True)
                torch.cuda.empty_cache()
                break
            raise
    torch.cuda.empty_cache()
    return best_bs, best_gb


@torch.inference_mode()
def extract_fm_shard(
    adapter: ShowO2Adapter,
    items: list[dict],
    batch_size: int,
    seed_offset: int,
    mid_start_step: int = 4,
    guidance_scale: float = 5.0,
) -> dict[str, torch.Tensor]:
    """Run clean 20-step Show-o2 ODE and return mid-step + end-latent bfloat16 tensors."""
    n = len(items)
    h_lat = adapter.latent_h * adapter.patch_size
    w_lat = adapter.latent_w * adapter.patch_size
    t_grid = adapter._build_time_grid(adapter.num_inference_steps, time_shifting_factor=3.0)
    n_steps = len(t_grid) - 1
    mid_idx = min(mid_start_step, n_steps - 1)

    x1_hat_list, v_cfg_list, cfg_sens_list, tol_list, lvar_list, z_end_list, raw_var_list = (
        [], [], [], [], [], [], []
    )
    for start in range(0, n, batch_size):
        chunk = items[start : start + batch_size]
        b = len(chunk)
        prompts = [it["image_prompt"] for it in chunk]
        noises = []
        for j in range(b):
            g = torch.Generator(device="cpu").manual_seed(seed_offset + start + j)
            noises.append(torch.randn((1, adapter.image_latent_dim, h_lat, w_lat), generator=g, dtype=torch.float32))
        z_cur = torch.cat(noises, dim=0).to(device=adapter.device, dtype=adapter.dtype)
        text_tokens, mod_pos, block_mask, seq_len = adapter._prepare_t2i_inputs(prompts, guidance_scale=guidance_scale)

        x1_mid_b = v_mid_b = cfg_b = tol_b = lvar_b = rvar_b = None
        for s in range(n_steps):
            t_cur = float(t_grid[s].item())
            dt = float(t_grid[s + 1].item() - t_grid[s].item())
            z_in = torch.cat([z_cur, z_cur], dim=0)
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
            v_cond, v_uncond = torch.chunk(v_out, 2, dim=0)
            v_cfg = v_uncond + guidance_scale * (v_cond - v_uncond)

            if s == mid_idx:
                x1_hat_mid = z_cur.float() + (1.0 - t_cur) * v_cfg.float()
                m_pool = F.avg_pool2d(x1_hat_mid, kernel_size=3, stride=1, padding=1)
                sq_pool = F.avg_pool2d(x1_hat_mid ** 2, kernel_size=3, stride=1, padding=1)
                lvar = (sq_pool - m_pool ** 2).clamp_min(0.0).mean(dim=1, keepdim=True)
                rvar_b = lvar.mean(dim=(1, 2, 3)).cpu()
                lvar_b = torch.log1p(lvar).to(torch.bfloat16).cpu()
                _, tol_mid, cfg_mid = adapter._compute_cfg_content_gate(
                    z_cur, t_cur, v_cond, v_uncond, guidance_scale, selector=None
                )
                x1_mid_b = x1_hat_mid.to(torch.bfloat16).cpu()
                v_mid_b = v_cfg.to(torch.bfloat16).cpu()
                cfg_b = cfg_mid.to(torch.bfloat16).cpu()
                tol_b = tol_mid.to(torch.bfloat16).cpu()

            z_cur = (z_cur.float() + dt * v_cfg.float()).to(adapter.dtype)

        x1_hat_list.append(x1_mid_b)
        v_cfg_list.append(v_mid_b)
        cfg_sens_list.append(cfg_b)
        tol_list.append(tol_b)
        lvar_list.append(lvar_b)
        z_end_list.append(z_cur.to(torch.bfloat16).cpu())
        raw_var_list.append(rvar_b)

    return {
        "x1_hat_mid": torch.cat(x1_hat_list, dim=0),
        "v_cfg_mid": torch.cat(v_cfg_list, dim=0),
        "cfg_sens": torch.cat(cfg_sens_list, dim=0),
        "tol_prior": torch.cat(tol_list, dim=0),
        "local_var_map": torch.cat(lvar_list, dim=0),
        "z_clean_end": torch.cat(z_end_list, dim=0),
        "x1_raw_var": torch.cat(raw_var_list, dim=0),
    }


def _probe_qwen_paraphrase_bs(qp: QwenParaphraser, sample_texts: list[str]) -> tuple[int, float]:
    best_bs = 32
    best_gb = 0.0
    for bs in (32, 48, 64, 80, 96):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            _ = qp.paraphrase_batch([sample_texts[i % len(sample_texts)] for i in range(bs)], batch_size=bs, max_new_tokens=220)
            torch.cuda.synchronize()
            res_gb = torch.cuda.max_memory_reserved() / 1e9
            print(f"  [Probe QwenPara] bs={bs}: max_reserved={res_gb:.2f} GB", flush=True)
            if res_gb <= 22.6:
                best_bs, best_gb = bs, res_gb
            if res_gb >= 20.0:
                break
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"  [Probe QwenPara] bs={bs}: OOM, stopping probe", flush=True)
                torch.cuda.empty_cache()
                break
            raise
    torch.cuda.empty_cache()
    return best_bs, best_gb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-dir", default="outputs/v4_scale")
    ap.add_argument("--shard-size", type=int, default=100)
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    v4 = Path(args.v4_dir)
    cache_dir = v4 / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    splits_obj = _load_json(v4 / "splits.json")["splits"]
    train_items = splits_obj["train"]
    val_items = splits_obj["val_cal"]
    all_items = train_items + val_items  # 1,600 + 500 = 2,100
    n_train = len(train_items)
    n_val = len(val_items)
    n_all = len(all_items)

    stats: dict = {"counts": {"train": n_train, "val_cal": n_val, "total": n_all}, "vram": {}}

    texts_path = v4 / "train_val_texts.json"
    texts_partial_path = v4 / "texts_partial.json"
    calib_path = v4 / "funi_calib_val500.json"

    need_pass1_text = not (texts_partial_path.exists() and calib_path.exists() and texts_path.exists())
    shard_indices = list(range(0, n_all, args.shard_size))
    missing_shards = [s for s in shard_indices if not (cache_dir / f"shard_{s:04d}.pt").exists()]
    hidden_path = v4 / "text_hidden_train_val.pt"

    adapter = None
    if need_pass1_text or missing_shards:
        print("[Pass 1] Loading Show-o2-1.5B ...", flush=True)
        adapter = ShowO2Adapter(num_inference_steps=20)
        adapter.load(eager_attention=False)
        tok = adapter.tokenizer
        vocab_size = int(adapter.vocab_size)
        num_mask_gpu = build_numeric_token_mask(tok, vocab_size).to(adapter.device)

        # 1a. Calibrate Freq-Unigram strictly on val_cal (500) no_wm outputs
        if not calib_path.exists():
            print("[Pass 1a] Generating Val=500 no_wm texts for leak-free Freq-Unigram calibration ...", flush=True)
            val_nowm_prompts = [it["text_prompt"] for it in val_items]
            val_nowm_res = []
            for start in range(0, n_val, 64):
                chunk = val_nowm_prompts[start : start + 64]
                out_b = adapter.generate_text_batch_with_stats(
                    chunk, [it["max_new_tokens"] for it in val_items[start : start + 64]], mode="no_wm"
                )
                for txt, ids, _, _ in out_b:
                    val_nowm_res.append({"txt": txt, "ids": ids})
            funi_mask_cpu = build_freq_stratified_mask([x["ids"] for x in val_nowm_res], vocab_size, seed=20260415)
            _dump_json(
                calib_path,
                {
                    "vocab_size": vocab_size,
                    "seed": 20260415,
                    "val_nowm": val_nowm_res,
                    "funi_green_indices": torch.nonzero(funi_mask_cpu, as_tuple=False).squeeze(-1).tolist(),
                },
            )
            print(f"  Calibrated Freq-Unigram mask on {n_val} val_cal texts -> {calib_path}", flush=True)
        else:
            cal_obj = _load_json(calib_path)
            funi_mask_cpu = torch.zeros(vocab_size, dtype=torch.bool)
            funi_mask_cpu[torch.tensor(cal_obj["funi_green_indices"], dtype=torch.long)] = True

        funi_mask_gpu = funi_mask_cpu.to(adapter.device)

        # 1b. Generate Train+Val (2,100) funi_d45 texts
        if not texts_partial_path.exists():
            txt_bs, txt_vram = _probe_text_batch_size(
                adapter, [it["text_prompt"] for it in all_items[:16]], funi_mask_gpu, num_mask_gpu
            )
            stats["vram"]["text_gen_bs"] = txt_bs
            stats["vram"]["text_gen_reserved_gb"] = round(txt_vram, 3)

            torch.cuda.reset_peak_memory_stats()
            funi_records: list[dict] = []
            all_tprompts = [it["text_prompt"] for it in all_items]
            t0 = time.time()
            for start in range(0, n_all, txt_bs):
                chunk = all_tprompts[start : start + txt_bs]
                out_b = generate_freq_unigram_batch(
                    adapter, chunk, max_new_tokens=220, mask_gpu=funi_mask_gpu, num_mask_gpu=num_mask_gpu, delta=4.5, skip_numeric=True
                )
                for txt, ids, ratio in out_b:
                    funi_records.append({"txt": txt, "ids": ids, "wm_ratio": round(ratio, 4)})
                if len(funi_records) % (txt_bs * 4) == 0 or len(funi_records) == n_all:
                    print(f"  [Text funi_d45] {len(funi_records)}/{n_all} ({time.time()-t0:.1f}s)", flush=True)
            stats["vram"]["text_gen_actual_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 3)
            _dump_json(texts_partial_path, {"funi_d45": funi_records})

        # 1c. Extract Show-o2 FM mid-step + end-latent shards at >=20 GB VRAM
        if missing_shards:
            t2i_bs, t2i_vram = _probe_t2i_batch_size(adapter, [it["image_prompt"] for it in all_items[:16]])
            stats["vram"]["t2i_extract_bs"] = t2i_bs
            stats["vram"]["t2i_extract_probed_reserved_gb"] = round(t2i_vram, 3)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            for s in missing_shards:
                sub = all_items[s : s + args.shard_size]
                shard_data = extract_fm_shard(
                    adapter, sub, batch_size=t2i_bs, seed_offset=20260400 + s, mid_start_step=4, guidance_scale=5.0
                )
                shard_data["domains"] = [it["domain"] for it in sub]
                shard_data["split"] = ["train" if (s + j) < n_train else "val_cal" for j in range(len(sub))]
                torch.save(shard_data, cache_dir / f"shard_{s:04d}.pt")
                done_n = sum(1 for k in shard_indices if (cache_dir / f"shard_{k:04d}.pt").exists())
                res_now = torch.cuda.max_memory_reserved() / 1e9
                alloc_now = torch.cuda.max_memory_allocated() / 1e9
                print(
                    f"  [FM Shard {done_n}/{len(shard_indices)}] saved shard_{s:04d}.pt | "
                    f"peak_alloc={alloc_now:.2f}GB peak_res={res_now:.2f}GB | elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
            stats["vram"]["t2i_extract_actual_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
            stats["vram"]["t2i_extract_actual_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 3)

        # Compute leak-free ref_var_median strictly on val_cal shards
        val_vars = []
        for s in shard_indices:
            if s + args.shard_size <= n_train:
                continue
            sd = torch.load(cache_dir / f"shard_{s:04d}.pt", map_location="cpu", weights_only=True)
            for j, sp in enumerate(sd["split"]):
                if sp == "val_cal":
                    val_vars.append(float(sd["x1_raw_var"][j].item()))
        ref_var_median = float(np.median(val_vars))
        _dump_json(v4 / "val_ref_stats.json", {"val_ref_var_median": ref_var_median, "n_val": len(val_vars)})
        print(f"  Saved val_ref_var_median={ref_var_median:.6f} (n={len(val_vars)})", flush=True)

    # Pass 2: Paraphrase Train+Val funi_d45 texts with Qwen2.5-3B-Instruct
    if not texts_path.exists():
        if adapter is not None:
            del adapter.model, adapter.vae
            del adapter
            adapter = None
            gc.collect()
            torch.cuda.empty_cache()

        print("[Pass 2] Loading Qwen2.5-3B-Instruct for paraphrasing Train+Val (2,100) ...", flush=True)
        part = _load_json(texts_partial_path)
        funi_records = part["funi_d45"]
        qp = QwenParaphraser()
        qp.load()
        q_bs, q_vram = _probe_qwen_paraphrase_bs(qp, [r["txt"] for r in funi_records[:16]])
        stats["vram"]["qwen_para_bs"] = q_bs
        stats["vram"]["qwen_para_probed_reserved_gb"] = round(q_vram, 3)

        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        rew_texts = qp.paraphrase_batch([r["txt"] for r in funi_records], batch_size=q_bs, max_new_tokens=220)
        stats["vram"]["qwen_para_actual_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 3)
        print(f"  Paraphrased {len(rew_texts)} texts in {time.time()-t0:.1f}s", flush=True)
        qp.unload()
        del qp
        gc.collect()
        torch.cuda.empty_cache()

        cal_obj = _load_json(calib_path)
        val_nowm = cal_obj["val_nowm"]
        for i in range(n_all):
            funi_records[i]["rew1_txt"] = rew_texts[i]
        _dump_json(
            texts_path,
            {
                "train_funi": funi_records[:n_train],
                "val_funi": funi_records[n_train:],
                "val_nowm": val_nowm,
            },
        )
        print(f"  Saved complete {texts_path}", flush=True)

    # Pass 3: Extract frozen Show-o2 LLM full-length hidden embeddings ([N, 3072])
    if not hidden_path.exists():
        if adapter is None:
            print("[Pass 3] Reloading Show-o2-1.5B for full-context LLM hidden extraction ...", flush=True)
            adapter = ShowO2Adapter(num_inference_steps=20)
            adapter.load(eager_attention=False)
        tx = _load_json(texts_path)
        tr = tx["train_funi"]
        va = tx["val_funi"]
        va_nw = tx["val_nowm"]

        tr_orig = [x["txt"] for x in tr]
        tr_rew1 = [x["rew1_txt"] for x in tr]
        tr_drop = [_word_drop_aug(x, seed=10_000 + i, drop_prob=0.12) for i, x in enumerate(tr_orig)]
        tr_num = [_tamper_digits(x) for x in tr_orig]

        va_orig = [x["txt"] for x in va]
        va_rew1 = [x["rew1_txt"] for x in va]
        va_nowm = [x["txt"] for x in va_nw]
        va_num = [_tamper_digits(x) for x in va_orig]

        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        emb_dict = {
            "train_orig": adapter.extract_text_hidden_embeddings(tr_orig, batch_size=64, max_length=384),
            "train_rew1": adapter.extract_text_hidden_embeddings(tr_rew1, batch_size=64, max_length=384),
            "train_tokdrop": adapter.extract_text_hidden_embeddings(tr_drop, batch_size=64, max_length=384),
            "train_num_tampered": adapter.extract_text_hidden_embeddings(tr_num, batch_size=64, max_length=384),
            "val_orig": adapter.extract_text_hidden_embeddings(va_orig, batch_size=64, max_length=384),
            "val_rew1": adapter.extract_text_hidden_embeddings(va_rew1, batch_size=64, max_length=384),
            "val_nowm": adapter.extract_text_hidden_embeddings(va_nowm, batch_size=64, max_length=384),
            "val_num_tampered": adapter.extract_text_hidden_embeddings(va_num, batch_size=64, max_length=384),
        }
        stats["vram"]["hidden_extract_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 1e9, 3)
        torch.save(emb_dict, hidden_path)
        print(f"  Saved {hidden_path} in {time.time()-t0:.1f}s (peak_res={stats['vram']['hidden_extract_peak_reserved_gb']:.2f} GB)", flush=True)

    stats["elapsed_s"] = round(time.time() - t_all, 1)
    _dump_json(v4 / "extract_cache_stats.json", stats)
    print(f"[Milestone 2 Extract] ALL DONE in {stats['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
