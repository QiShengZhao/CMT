import argparse
import io
import json
from pathlib import Path
import re
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F

from cmltw.backbones.janus_adapter import JanusProAdapter
from cmltw.detection import compute_text_z_score
from cmltw.selector.network import CrossModalSelector
from cmltw.training.mgda import GradientNormalizedMGDA
from cmltw.types import TextStepSignals
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector
from cmltw.watermark.text_injector import _green_mask_from_seed


_NUM_TOK_RE = re.compile(r"\d")
_FLOAT_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?")


def _parse_float(s: str) -> Optional[float]:
    cleaned = s.strip().replace(",", "").replace("%", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def chartqa_relaxed_accuracy(pred_text: str, gt_val: float, tol: float = 0.05) -> float:
    matches = _FLOAT_RE.findall(pred_text)
    for m in matches:
        val = _parse_float(m)
        if val is None:
            continue
        if gt_val == 0.0:
            if abs(val) <= 1e-4:
                return 1.0
        else:
            if abs(val - gt_val) / abs(gt_val) <= tol:
                return 1.0
    return 0.0


def load_chartqa_numeric_subset(parquet_path: Path, n_train: int = 30, n_test: int = 50) -> Tuple[List[Dict], List[Dict]]:
    df = pd.read_parquet(parquet_path)
    items: List[Dict] = []
    for idx, row in df.iterrows():
        labels = row["label"]
        gt_str = str(labels[0]) if isinstance(labels, (list, np.ndarray)) and len(labels) > 0 else str(labels)
        gt_val = _parse_float(gt_str)
        if gt_val is None:
            continue
        img_field = row["image"]
        if isinstance(img_field, dict) and "bytes" in img_field:
            img = Image.open(io.BytesIO(img_field["bytes"])).convert("RGB")
        elif isinstance(img_field, (bytes, bytearray)):
            img = Image.open(io.BytesIO(img_field)).convert("RGB")
        else:
            continue
        items.append(
            {
                "id": f"cqa_{idx:04d}",
                "query": str(row["query"]),
                "gt_str": gt_str,
                "gt_val": gt_val,
                "image": img,
            }
        )
        if len(items) >= n_train + n_test:
            break
    return items[:n_train], items[n_train : n_train + n_test]


@torch.inference_mode()
def generate_chartqa_batch(
    adapter: JanusProAdapter,
    batch_items: List[Dict],
    key_manager: DualLayerKeyManager,
    max_new_tokens: int = 72,
    mode: str = "no_wm",
    text_injector: Optional[TextWatermarkInjector] = None,
    selector: Optional[CrossModalSelector] = None,
    a_min: float = 0.0,
    a_max: float = 1.0,
    zero_v2t_at_infer: bool = False,
    topk: int = 64,
    gamma: float = 0.25,
) -> List[Dict]:
    """True batched Image-to-Text decoding (B charts in parallel) to saturate GPU VRAM & compute."""
    b = len(batch_items)
    embed_list, mask_list, vis_mask_list, prev_toks = [], [], [], []

    for item in batch_items:
        prompt_text = (
            f"Question: {item['query']}\n"
            "Answer the question with the exact numerical value from the chart, "
            "followed by a concise 50-word explanation of the chart trend."
        )
        conv = [
            {"role": "User", "content": f"<image_placeholder>\n{prompt_text}", "images": [item["image"]]},
            {"role": "Assistant", "content": ""},
        ]
        prep = adapter.processor(conversations=conv, images=[item["image"]], force_batchify=True).to(adapter.device)
        emb = adapter.model.prepare_inputs_embeds(**prep).to(adapter.dtype)[0]  # [L_i, D]
        embed_list.append(emb)
        mask_list.append(torch.ones(emb.shape[0], dtype=torch.long, device=adapter.device))
        vis_mask_list.append(prep.images_seq_mask[0].bool())
        prev_toks.append(int(prep.input_ids[0, -1].item()))

    # Left-pad all prompt embeddings to max_len for batched KV-cache decoding
    max_len = max(e.shape[0] for e in embed_list)
    dim = embed_list[0].shape[1]
    inputs_embeds = torch.zeros((b, max_len, dim), dtype=adapter.dtype, device=adapter.device)
    attn_mask = torch.zeros((b, max_len), dtype=torch.long, device=adapter.device)
    vis_mask_padded = torch.zeros((b, max_len), dtype=torch.bool, device=adapter.device)

    for i in range(b):
        L = embed_list[i].shape[0]
        inputs_embeds[i, max_len - L :] = embed_list[i]
        attn_mask[i, max_len - L :] = 1
        vis_mask_padded[i, max_len - L :] = vis_mask_list[i]

    num_layers = len(adapter.model.language_model.model.layers)
    mid_start, mid_end = num_layers // 3, (2 * num_layers) // 3
    eos_id = adapter.tokenizer.eos_token_id
    log_v = float(np.log(adapter.vocab_size))
    need_attn = mode in ("cache", "cm_ltw")

    generated = [[] for _ in range(b)]
    ent_lists = [[] for _ in range(b)]
    v2t_lists = [[] for _ in range(b)]
    is_num_lists = [[] for _ in range(b)]
    p_t_lists = [[] for _ in range(b)]
    topk_probs_lists = [[] for _ in range(b)]
    topk_green_lists = [[] for _ in range(b)]

    finished = [False] * b
    r_text_sums = [0.0] * b
    past_kv = None

    for step in range(max_new_tokens):
        out = adapter.model.language_model.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attn_mask,
            use_cache=True,
            past_key_values=past_kv,
            output_attentions=need_attn,
        )
        past_kv = out.past_key_values
        logits = adapter.model.language_model.lm_head(out.last_hidden_state[:, -1, :]).float()  # [B, V]
        probs_raw = F.softmax(logits, dim=-1)
        norm_ents = -(probs_raw * torch.log(probs_raw.clamp_min(1e-12))).sum(dim=-1) / log_v  # [B]

        if need_attn:
            # Middle-layer attention directed from current token to each sample's 576 visual tokens
            mid_stack = torch.stack([a[:, :, -1, :max_len].float() for a in out.attentions[mid_start:mid_end]], dim=0)
            # mid_stack: [L_mid, B, H, max_len] -> mean over L_mid, H -> [B, max_len]
            attn_avg = mid_stack.mean(dim=(0, 2))
            a_t2v_vec = (attn_avg * vis_mask_padded.float()).sum(dim=-1).clamp(0.0, 1.0)  # [B]
        else:
            a_t2v_vec = torch.zeros(b, device=adapter.device)

        p_vals = [0.0] * b
        if mode == "static" and text_injector is not None:
            for i in range(b):
                if not finished[i]:
                    p_vals[i] = 1.0
                    logits[i : i + 1] = text_injector.apply_logit_bias(
                        logits[i : i + 1], prev_token_id=prev_toks[i], p_t=torch.tensor([[1.0]], device=adapter.device)
                    )
        elif mode in ("ltw_entropy_only", "cm_ltw") and text_injector is not None and selector is not None:
            a_norm_vec = (
                torch.zeros(b, device=adapter.device)
                if zero_v2t_at_infer
                else ((a_t2v_vec - a_min) / (a_max - a_min + 1e-6)).clamp(0.0, 1.0)
            )
            sig = TextStepSignals(
                entropy=norm_ents.unsqueeze(-1),
                v2t_attention=a_norm_vec.unsqueeze(-1),
                r_text=torch.tensor([[r_text_sums[i] / float(step + 1)] for i in range(b)], device=adapter.device),
                r_vis=torch.full((b, 1), 0.5, device=adapter.device),
                step_ratio=torch.full((b, 1), float(step) / float(max(1, max_new_tokens - 1)), device=adapter.device),
            )
            p_t_batch = selector.forward_text(sig)  # [B, 1]
            for i in range(b):
                if not finished[i]:
                    pv = float(p_t_batch[i, 0].item())
                    p_vals[i] = pv
                    r_text_sums[i] += pv
                    logits[i : i + 1] = text_injector.apply_logit_bias(
                        logits[i : i + 1], prev_token_id=prev_toks[i], p_t=p_t_batch[i : i + 1]
                    )

        probs = F.softmax(logits / 0.8, dim=-1)
        next_toks = torch.multinomial(probs, num_samples=1).squeeze(-1)  # [B]

        for i in range(b):
            if finished[i]:
                continue
            nt = int(next_toks[i].item())
            if nt == eos_id:
                finished[i] = True
                continue
            if mode == "cache":
                top_p, top_idx = torch.topk(probs_raw[i], k=topk, dim=-1)
                seed = key_manager.get_text_step_seed(prev_toks[i])
                gmask = _green_mask_from_seed(seed, adapter.vocab_size, gamma, logits.device)
                topk_probs_lists[i].append(top_p.cpu())
                topk_green_lists[i].append(gmask[top_idx].cpu())

            tok_str = adapter.tokenizer.decode([nt])
            generated[i].append(nt)
            ent_lists[i].append(float(norm_ents[i].item()))
            v2t_lists[i].append(float(a_t2v_vec[i].item()))
            is_num_lists[i].append(bool(_NUM_TOK_RE.search(tok_str)))
            p_t_lists[i].append(p_vals[i])
            prev_toks[i] = nt

        if all(finished):
            break

        inputs_embeds = adapter.model.language_model.get_input_embeddings()(next_toks.unsqueeze(-1)).to(adapter.dtype)
        attn_mask = torch.cat([attn_mask, torch.ones((b, 1), dtype=torch.long, device=adapter.device)], dim=1)

    return [
        {
            "text": adapter.tokenizer.decode(generated[i], skip_special_tokens=True),
            "token_ids": generated[i],
            "entropy": ent_lists[i],
            "v2t_attn": v2t_lists[i],
            "is_num": is_num_lists[i],
            "p_t": p_t_lists[i],
            "topk_probs": topk_probs_lists[i],
            "topk_is_green": topk_green_lists[i],
        }
        for i in range(b)
    ]


def train_budget_free_mgda(
    cache_runs: List[Dict],
    device: torch.device,
    use_v2t: bool = True,
    delta: float = 2.5,
    epochs: int = 200,
) -> Tuple[CrossModalSelector, float, float, Dict]:
    all_h = torch.tensor([h for r in cache_runs for h in r["entropy"]], device=device).unsqueeze(-1)
    all_a_raw = torch.tensor([a for r in cache_runs for a in r["v2t_attn"]], device=device).unsqueeze(-1)
    all_p = torch.stack([p for r in cache_runs for p in r["topk_probs"]], dim=0).to(device)
    all_g = torch.stack([g for r in cache_runs for g in r["topk_is_green"]], dim=0).to(device)
    all_n = torch.tensor([n for r in cache_runs for n in r["is_num"]], device=device, dtype=torch.bool)

    a_min, a_max = float(all_a_raw.min().item()), float(all_a_raw.max().item())
    a_norm = (all_a_raw - a_min) / (a_max - a_min + 1e-6)
    a_input = a_norm if use_v2t else torch.zeros_like(a_norm)
    n_tok = all_h.shape[0]

    selector = CrossModalSelector(use_gumbel_inference=False).to(device)
    params = [p for p in selector.text_head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    mgda = GradientNormalizedMGDA(grad_norm_mode="cosine", fw_steps=20, min_weight=0.10)

    probs = all_p.clamp_min(1e-8)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    log_probs = torch.log(probs)
    g_float = all_g.to(probs.dtype)

    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        sig = TextStepSignals(
            entropy=all_h,
            v2t_attention=a_input,
            r_text=torch.full((n_tok, 1), 0.5, device=device),
            r_vis=torch.full((n_tok, 1), 0.5, device=device),
            step_ratio=torch.linspace(0.0, 1.0, n_tok, device=device).unsqueeze(-1),
        )
        p_t = selector.forward_text(sig)
        bias = p_t * delta * g_float
        wm_log_probs = F.log_softmax(log_probs + bias, dim=-1)
        kl = (probs * (log_probs - wm_log_probs)).sum(dim=-1, keepdim=True)

        grounding_weight = (1.0 + 3.0 * a_input) if use_v2t else torch.ones_like(a_input)
        loss_fid = (
            grounding_weight * (kl / (all_h + 0.02))
            + 0.4 * (p_t ** 2) * grounding_weight * (1.0 - all_h)
        ).mean()

        wm_probs = torch.exp(wm_log_probs)
        green_prob = (wm_probs * g_float).sum(dim=-1)
        z_tilde = (green_prob.mean() - 0.25) * (64.0 ** 0.5) / ((0.25 * 0.75) ** 0.5)
        loss_det = -z_tilde

        alpha, flat_grad = mgda.step_weights_and_grads([loss_fid, loss_det], params)
        mgda.assign_flat_grad(params, flat_grad)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

    selector.eval()
    with torch.no_grad():
        sig = TextStepSignals(
            entropy=all_h,
            v2t_attention=a_input,
            r_text=torch.full((n_tok, 1), 0.5, device=device),
            r_vis=torch.full((n_tok, 1), 0.5, device=device),
            step_ratio=torch.linspace(0.0, 1.0, n_tok, device=device).unsqueeze(-1),
        )
        p_eval = selector.forward_text(sig).squeeze(-1)
        diag = {
            "mean_p_t": round(float(p_eval.mean().item()), 3),
            "p_t_numeric": round(float(p_eval[all_n].mean().item()), 3),
            "p_t_non_numeric": round(float(p_eval[~all_n].mean().item()), 3),
            "alpha_fid": round(float(alpha[0].item()), 3),
            "alpha_det": round(float(alpha[1].item()), 3),
        }
    return selector, a_min, a_max, diag


def main() -> None:
    parser = argparse.ArgumentParser(description="Batched Budget-Free ChartQA Verification on Janus-Pro-7B")
    parser.add_argument("--parquet", type=str, default="data/chartqa/test.parquet")
    parser.add_argument("--n-train", type=int, default=30)
    parser.add_argument("--n-test", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--out-dir", type=str, default="outputs/chartqa_7b_clean")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_items, test_items = load_chartqa_numeric_subset(Path(args.parquet), args.n_train, args.n_test)
    print(f"[Data] Loaded ChartQA numeric subset: train={len(train_items)}, test={len(test_items)}", flush=True)

    adapter = JanusProAdapter(model_path="deepseek-ai/Janus-Pro-7B")
    print("[Model] Loading Janus-Pro-7B (4-bit NF4, eager attention)...", flush=True)
    adapter.load(eager_attention=True, load_in_4bit=True)

    km = DualLayerKeyManager(master_key=b"cm-ltw-chartqa-7b-clean")
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=2.5)

    # 1. Batched cache extraction (B=10 charts at once)
    t0 = time.time()
    cache_runs = []
    for s in range(0, len(train_items), args.batch_size):
        chunk = train_items[s : s + args.batch_size]
        cache_runs.extend(generate_chartqa_batch(adapter, chunk, km, max_new_tokens=72, mode="cache"))
        torch.cuda.empty_cache()

    num_a, non_num_a, num_h, non_num_h = [], [], [], []
    for r in cache_runs:
        for hv, av, isn in zip(r["entropy"], r["v2t_attn"], r["is_num"]):
            (num_a if isn else non_num_a).append(av)
            (num_h if isn else non_num_h).append(hv)
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    print(
        f"[Cache] 30 train charts in {time.time() - t0:.1f}s (peak_vram={peak_gb:.2f}GB) | "
        f"Numeric (n={len(num_a)}): A_t2v={np.mean(num_a):.4f}, H_t={np.mean(num_h):.4f} | "
        f"Non-num (n={len(non_num_a)}): A_t2v={np.mean(non_num_a):.4f}, H_t={np.mean(non_num_h):.4f}",
        flush=True,
    )

    # 2. Pure budget-free MGDA training
    sel_ltw, a_min, a_max, diag_ltw = train_budget_free_mgda(cache_runs, adapter.device, use_v2t=False)
    sel_cm, _, _, diag_cm = train_budget_free_mgda(cache_runs, adapter.device, use_v2t=True)
    print(f"[Train:ltw_entropy_only] {diag_ltw}", flush=True)
    print(f"[Train:cm_ltw]           {diag_cm}", flush=True)

    # 3. Batched evaluation on 50 held-out ChartQA test charts
    eval_summary = {}
    for mode, sel, zero_v2t in [
        ("no_wm", None, True),
        ("static", None, True),
        ("ltw_entropy_only", sel_ltw, True),
        ("cm_ltw", sel_cm, False),
    ]:
        t_m = time.time()
        runs = []
        for s in range(0, len(test_items), args.batch_size):
            chunk = test_items[s : s + args.batch_size]
            runs.extend(
                generate_chartqa_batch(
                    adapter, chunk, km, max_new_tokens=72,
                    mode=mode,
                    text_injector=text_inj if mode != "no_wm" else None,
                    selector=sel,
                    a_min=a_min, a_max=a_max,
                    zero_v2t_at_infer=zero_v2t,
                )
            )
            torch.cuda.empty_cache()

        accs, zs, ps, p_nums, p_non_nums = [], [], [], [], []
        for item, r in zip(test_items, runs):
            accs.append(chartqa_relaxed_accuracy(r["text"], item["gt_val"]))
            zs.append(compute_text_z_score(r["token_ids"], km, adapter.vocab_size, gamma=0.25))
            ps.extend(r["p_t"])
            for pv, isn in zip(r["p_t"], r["is_num"]):
                (p_nums if isn else p_non_nums).append(pv)

        eval_summary[mode] = {
            "elapsed_s": round(time.time() - t_m, 1),
            "chartqa_relaxed_acc": round(float(np.mean(accs)), 4),
            "mean_z_text": round(float(np.mean(zs)), 3),
            "tpr_at_z271": round(float(np.mean([z > 2.712 for z in zs])), 4),
            "mean_p_t": round(float(np.mean(ps)), 3) if ps else 0.0,
            "p_t_numeric": round(float(np.mean(p_nums)), 3) if p_nums else 0.0,
            "p_t_non_numeric": round(float(np.mean(p_non_nums)), 3) if p_non_nums else 0.0,
        }
        print(f"[Eval:{mode}] {eval_summary[mode]}", flush=True)

    final = {
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "signal_check": {
            "numeric_mean_a_t2v": round(float(np.mean(num_a)), 4),
            "non_numeric_mean_a_t2v": round(float(np.mean(non_num_a)), 4),
            "numeric_mean_entropy": round(float(np.mean(num_h)), 4),
            "non_numeric_mean_entropy": round(float(np.mean(non_num_h)), 4),
        },
        "train_diag": {"ltw_entropy_only": diag_ltw, "cm_ltw": diag_cm},
        "test_50_chartqa": eval_summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("\n=== ChartQA 7B Budget-Free Summary ===", flush=True)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
