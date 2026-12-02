import json
from pathlib import Path
import re
import time
from typing import Dict, List, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

from cmltw.backbones.janus_adapter import JanusProAdapter
from cmltw.detection import compute_text_z_score
from cmltw.eval import numerical_factual_accuracy
from cmltw.selector.network import CrossModalSelector
from cmltw.types import TextStepSignals
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector
from cmltw.watermark.text_injector import _green_mask_from_seed


_NUM_TOK_RE = re.compile(r"\d")


def make_synthetic_chart(vals: Tuple[str, str, str], title: str) -> Image.Image:
    """Render a crisp 384x384 scientific bar chart with large readable numbers."""
    img = Image.new("RGB", (384, 384), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font_lg = ImageFont.truetype("arial.ttf", 22)
        font_md = ImageFont.truetype("arial.ttf", 18)
    except Exception:
        font_lg = ImageFont.load_default()
        font_md = font_lg

    draw.text((24, 16), title, fill=(10, 10, 10), font=font_lg)
    # Axes
    draw.line([(55, 65), (55, 310), (355, 310)], fill=(30, 30, 30), width=3)

    labels = ["Base", "LTW", "Ours"]
    colors = [(90, 140, 210), (230, 150, 70), (70, 175, 110)]
    nums = [float(v.replace("%", "")) for v in vals]
    max_v = max(100.0, max(nums) * 1.1)

    for idx, (lbl, val_str, num, col) in enumerate(zip(labels, vals, nums, colors)):
        x0 = 85 + idx * 92
        x1 = x0 + 56
        bar_h = int((num / max_v) * 210)
        y0 = 310 - bar_h
        draw.rectangle([x0, y0, x1, 310], fill=col, outline=(20, 20, 20), width=2)
        draw.text((x0 - 4, y0 - 26), f"{val_str}%", fill=(0, 0, 0), font=font_md)
        draw.text((x0 + 6, 322), lbl, fill=(20, 20, 20), font=font_md)

    return img


@torch.inference_mode()
def run_v2t_generation(
    adapter: JanusProAdapter,
    chart_img: Image.Image,
    prompt_text: str,
    key_manager: DualLayerKeyManager,
    max_new_tokens: int = 80,
    mode: str = "no_wm",
    text_injector: TextWatermarkInjector | None = None,
    selector: CrossModalSelector | None = None,
    entropy_thresh: float = 0.16,
    static_scale: float = 0.60,
    topk: int = 64,
    gamma: float = 0.25,
) -> Dict:
    """True Image-to-Text generation with real Vision-to-Text attention A_{t->v} over visual tokens."""
    conv = [
        {
            "role": "User",
            "content": f"<image_placeholder>\n{prompt_text}",
            "images": [chart_img],
        },
        {"role": "Assistant", "content": ""},
    ]
    prep = adapter.processor(
        conversations=conv, images=[chart_img], force_batchify=True
    ).to(adapter.device)

    # Locate exact visual token positions via images_seq_mask
    img_mask = prep.images_seq_mask[0].bool()  # [L_prompt]
    vis_indices = torch.where(img_mask)[0]
    inputs_embeds = adapter.model.prepare_inputs_embeds(**prep).to(adapter.dtype)

    generated: List[int] = []
    ent_list: List[float] = []
    v2t_list: List[float] = []
    is_num_list: List[bool] = []
    p_t_list: List[float] = []
    topk_probs_list: List[torch.Tensor] = []
    topk_green_list: List[torch.Tensor] = []

    past_kv = None
    eos_id = adapter.tokenizer.eos_token_id
    prev_tok = int(prep.input_ids[0, -1].item())
    log_v = float(np.log(adapter.vocab_size))
    r_text_sum = 0.0

    for step in range(max_new_tokens):
        out = adapter.model.language_model.model(
            inputs_embeds=inputs_embeds,
            use_cache=True,
            past_key_values=past_kv,
            output_attentions=True,
        )
        past_kv = out.past_key_values
        logits = adapter.model.language_model.lm_head(out.last_hidden_state[:, -1, :]).float()
        probs_raw = F.softmax(logits, dim=-1)
        norm_ent = float(-(probs_raw * torch.log(probs_raw.clamp_min(1e-12))).sum().item()) / log_v

        # True Vision-to-Text cross-modal attention across middle layers (layers 8..16)
        mid_vis = torch.stack(
            [a[0, :, -1, vis_indices].float().sum(dim=-1).mean() for a in out.attentions[8:16]],
            dim=0,
        )
        a_t2v = float(mid_vis.mean().clamp(0.0, 1.0).item())

        p_val = 0.0
        if mode == "static_iso" and text_injector is not None:
            p_val = static_scale
            logits = text_injector.apply_logit_bias(
                logits, prev_token_id=prev_tok, p_t=torch.tensor([[p_val]], device=adapter.device)
            )
        elif mode == "entropy_iso" and text_injector is not None:
            p_val = 1.0 if norm_ent >= entropy_thresh else 0.0
            if p_val > 0.0:
                logits = text_injector.apply_logit_bias(
                    logits, prev_token_id=prev_tok, p_t=torch.tensor([[p_val]], device=adapter.device)
                )
        elif mode == "cm_ltw_iso" and text_injector is not None and selector is not None:
            sig = TextStepSignals(
                entropy=torch.tensor([[norm_ent]], device=adapter.device, dtype=torch.float32),
                v2t_attention=torch.tensor([[a_t2v]], device=adapter.device, dtype=torch.float32),
                r_text=torch.tensor([[r_text_sum / float(step + 1)]], device=adapter.device, dtype=torch.float32),
                r_vis=torch.tensor([[0.5]], device=adapter.device, dtype=torch.float32),
                step_ratio=torch.tensor([[float(step) / float(max(1, max_new_tokens - 1))]], device=adapter.device, dtype=torch.float32),
            )
            p_t_tensor = selector.forward_text(sig)
            p_val = float(p_t_tensor.item())
            r_text_sum += p_val
            logits = text_injector.apply_logit_bias(logits, prev_token_id=prev_tok, p_t=p_t_tensor)

        scaled = logits / 0.8
        probs = F.softmax(scaled, dim=-1)
        next_tok = int(torch.multinomial(probs, num_samples=1).item())
        if next_tok == eos_id:
            break

        if mode == "cache":
            top_p, top_idx = torch.topk(probs_raw[0], k=topk, dim=-1)
            seed = key_manager.get_text_step_seed(prev_tok)
            gmask = _green_mask_from_seed(seed, adapter.vocab_size, gamma, logits.device)
            topk_probs_list.append(top_p.cpu())
            topk_green_list.append(gmask[top_idx].cpu())

        tok_str = adapter.tokenizer.decode([next_tok])
        generated.append(next_tok)
        ent_list.append(norm_ent)
        v2t_list.append(a_t2v)
        is_num_list.append(bool(_NUM_TOK_RE.search(tok_str)))
        p_t_list.append(p_val)

        prev_tok = next_tok
        inputs_embeds = adapter.model.language_model.get_input_embeddings()(
            torch.tensor([[next_tok]], dtype=torch.long, device=adapter.device)
        ).to(adapter.dtype)

    return {
        "text": adapter.tokenizer.decode(generated, skip_special_tokens=True),
        "token_ids": generated,
        "entropy": ent_list,
        "v2t_attn": v2t_list,
        "is_num": is_num_list,
        "p_t": p_t_list,
        "topk_probs": topk_probs_list,
        "topk_is_green": topk_green_list,
    }


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    out_dir = Path("outputs/verify_true_selectivity")
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter = JanusProAdapter(model_path="deepseek-ai/Janus-Pro-1B")
    print("[Verify] Loading Janus-Pro-1B (eager attention)...", flush=True)
    adapter.load(eager_attention=True)

    km = DualLayerKeyManager(master_key=b"cm-ltw-true-selectivity-test")
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=2.5)

    # Build 20 crisp charts with distinct numerical values
    chart_items = []
    for i in range(20):
        a = f"{61.2 + (i % 7) * 1.4:.1f}"
        b = f"{74.5 + (i % 5) * 1.8:.1f}"
        c = f"{86.3 + (i % 6) * 1.5:.1f}"
        img = make_synthetic_chart((a, b, c), f"Benchmark #{i + 1} Accuracy")
        chart_items.append({"id": f"chart_{i:02d}", "img": img, "refs": [a, b, c]})

    prompt = "Read the three exact percentage numbers for Base, LTW, and Ours from this bar chart, and write a concise 60-word technical report."

    # Step 1: Collect real Vision-to-Text attention & entropy on 20 chart-reading runs
    print("[Step 1] Measuring real Vision-to-Text attention A_{t->v} on 20 charts...", flush=True)
    t0 = time.time()
    cache_runs = []
    num_a, non_num_a = [], []
    num_h, non_num_h = [], []

    for item in chart_items:
        run = run_v2t_generation(adapter, item["img"], prompt, km, max_new_tokens=72, mode="cache")
        cache_runs.append(run)
        for h_val, a_val, is_n in zip(run["entropy"], run["v2t_attn"], run["is_num"]):
            if is_n:
                num_a.append(a_val)
                num_h.append(h_val)
            else:
                non_num_a.append(a_val)
                non_num_h.append(h_val)

    print(
        f"[Step 1 Result] ({time.time() - t0:.1f}s) "
        f"Numeric tokens (n={len(num_a)}): mean A_t2v={np.mean(num_a):.4f}, mean H_t={np.mean(num_h):.4f} | "
        f"Non-numeric (n={len(non_num_a)}): mean A_t2v={np.mean(non_num_a):.4f}, mean H_t={np.mean(non_num_h):.4f}",
        flush=True,
    )

    # Step 2: Train TextSelectorHead with STRICT budget constraint (mean p_t == 0.60)
    print("[Step 2] Training CrossModalSelector under strict 60% budget constraint...", flush=True)
    device = adapter.device
    selector = CrossModalSelector(use_gumbel_inference=False).to(device)
    opt = torch.optim.AdamW(selector.parameters(), lr=3e-3, weight_decay=1e-4)

    all_h = torch.tensor([h for r in cache_runs for h in r["entropy"]], device=device).unsqueeze(-1)
    all_a = torch.tensor([a for r in cache_runs for a in r["v2t_attn"]], device=device).unsqueeze(-1)
    all_p = torch.stack([p for r in cache_runs for p in r["topk_probs"]], dim=0).to(device)
    all_g = torch.stack([g for r in cache_runs for g in r["topk_is_green"]], dim=0).to(device)
    all_n = torch.tensor([n for r in cache_runs for n in r["is_num"]], device=device, dtype=torch.bool)
    n_tok = all_h.shape[0]

    # Normalize A_{t->v} across dataset so high visual-grounding tokens stand out clearly
    a_norm = (all_a - all_a.min()) / (all_a.max() - all_a.min() + 1e-6)

    for epoch in range(250):
        opt.zero_grad()
        sig = TextStepSignals(
            entropy=all_h,
            v2t_attention=a_norm,
            r_text=torch.full((n_tok, 1), 0.6, device=device),
            r_vis=torch.full((n_tok, 1), 0.5, device=device),
            step_ratio=torch.linspace(0.0, 1.0, n_tok, device=device).unsqueeze(-1),
        )
        p_t = selector.forward_text(sig)  # [N, 1]

        probs = all_p.clamp_min(1e-8)
        probs = probs / probs.sum(dim=-1, keepdim=True)
        log_probs = torch.log(probs)
        bias = p_t * 2.5 * all_g.to(probs.dtype)
        wm_log_probs = F.log_softmax(log_probs + bias, dim=-1)
        kl = (probs * (log_probs - wm_log_probs)).sum(dim=-1, keepdim=True)

        # Penalize drift heavily on high A_{t->v} and low-entropy tokens
        sensitivity = (1.0 + 6.0 * a_norm) * (1.0 + 3.0 * (1.0 - all_h))
        loss_fid = (sensitivity * kl).mean()

        # Maximize expected green gain while locking average budget strictly at 0.60
        wm_probs = torch.exp(wm_log_probs)
        green_gain = ((wm_probs * all_g.to(probs.dtype)).sum(dim=-1) - 0.25).mean()
        loss_budget = 25.0 * ((p_t.mean() - 0.60) ** 2)

        loss = 2.0 * loss_fid - 1.5 * green_gain + loss_budget
        loss.backward()
        opt.step()

    selector.eval()
    with torch.no_grad():
        sig = TextStepSignals(
            entropy=all_h,
            v2t_attention=a_norm,
            r_text=torch.full((n_tok, 1), 0.6, device=device),
            r_vis=torch.full((n_tok, 1), 0.5, device=device),
            step_ratio=torch.linspace(0.0, 1.0, n_tok, device=device).unsqueeze(-1),
        )
        p_eval = selector.forward_text(sig).squeeze(-1)
        p_num_mean = float(p_eval[all_n].mean().item())
        p_non_num_mean = float(p_eval[~all_n].mean().item())
        p_high_a_mean = float(p_eval[a_norm.squeeze(-1) > a_norm.quantile(0.75)].mean().item())
        p_low_a_mean = float(p_eval[a_norm.squeeze(-1) < a_norm.quantile(0.25)].mean().item())

    print(
        f"[Step 2 Gate Separation] mean(p_t)={float(p_eval.mean()):.3f} | "
        f"numeric p_t={p_num_mean:.3f} vs non-numeric p_t={p_non_num_mean:.3f} | "
        f"top-25% A_t2v p_t={p_high_a_mean:.3f} vs bottom-25% A_t2v p_t={p_low_a_mean:.3f}",
        flush=True,
    )

    # Calibrate pure-entropy threshold so it also hits ~60% watermark rate (fair Iso-Budget baseline!)
    ent_thresh_iso = float(np.quantile([h for r in cache_runs for h in r["entropy"]], 0.40))
    print(f"[Step 3] Fair Iso-Budget (60%) live generation test (entropy_thresh={ent_thresh_iso:.4f})...", flush=True)

    # Wrap selector with the same a_norm scaling for live inference
    a_min_val, a_max_val = float(all_a.min().item()), float(all_a.max().item())

    class _NormSelector(CrossModalSelector):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
        def forward_text(self, signals: TextStepSignals) -> torch.Tensor:
            an = ((signals.v2t_attention - a_min_val) / (a_max_val - a_min_val + 1e-6)).clamp(0.0, 1.0)
            s2 = TextStepSignals(signals.entropy, an, signals.r_text, signals.r_vis, signals.step_ratio)
            return self.inner.forward_text(s2)

    norm_sel = _NormSelector(selector).to(device).eval()

    results = {}
    for mode in ["no_wm", "static_iso", "entropy_iso", "cm_ltw_iso"]:
        accs, zs, ps, p_nums, p_non_nums = [], [], [], [], []
        for item in chart_items:
            r = run_v2t_generation(
                adapter, item["img"], prompt, km, max_new_tokens=72,
                mode=mode, text_injector=text_inj if mode != "no_wm" else None,
                selector=norm_sel if mode == "cm_ltw_iso" else None,
                entropy_thresh=ent_thresh_iso, static_scale=0.60,
            )
            accs.append(numerical_factual_accuracy(r["text"], item["refs"]))
            zs.append(compute_text_z_score(r["token_ids"], km, adapter.vocab_size, gamma=0.25))
            ps.extend(r["p_t"])
            for pv, isn in zip(r["p_t"], r["is_num"]):
                (p_nums if isn else p_non_nums).append(pv)
        results[mode] = {
            "chart_num_acc": round(float(np.mean(accs)), 4),
            "mean_z_text": round(float(np.mean(zs)), 3),
            "tpr_at_z271": round(float(np.mean([z > 2.712 for z in zs])), 4),
            "mean_p_t": round(float(np.mean(ps)), 3) if ps else 0.0,
            "mean_p_t_numeric": round(float(np.mean(p_nums)), 3) if p_nums else 0.0,
            "mean_p_t_non_numeric": round(float(np.mean(p_non_nums)), 3) if p_non_nums else 0.0,
        }

    summary = {
        "signal_check": {
            "numeric_count": len(num_a),
            "non_numeric_count": len(non_num_a),
            "numeric_mean_a_t2v": round(float(np.mean(num_a)), 4),
            "non_numeric_mean_a_t2v": round(float(np.mean(non_num_a)), 4),
            "numeric_mean_entropy": round(float(np.mean(num_h)), 4),
            "non_numeric_mean_entropy": round(float(np.mean(non_num_h)), 4),
        },
        "offline_gate_separation": {
            "overall_mean_p_t": round(float(p_eval.mean().item()), 3),
            "numeric_p_t": round(p_num_mean, 3),
            "non_numeric_p_t": round(p_non_num_mean, 3),
            "top25_a_t2v_p_t": round(p_high_a_mean, 3),
            "bottom25_a_t2v_p_t": round(p_low_a_mean, 3),
        },
        "live_iso_budget_eval": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== True Selectivity Verification Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
