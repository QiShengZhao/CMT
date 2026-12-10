"""Dual-Semantic SIR-style text watermark:
1. Context semantic encoder (frozen CLIP-Text) -> lightweight MLP f_ctx(e_ctx) in R^D trained so:
   - f_ctx(orig_ctx) and f_ctx(para_ctx) have high cosine similarity (semantic invariance)
   - batch mean is ~0 and unrelated pairs are orthogonal (zero-bias null distribution)
2. Token semantic embedding (Show-o2 input embeddings) -> centered & projected via W_tok (from k_text),
   then unigram-frequency-centered using held-out no_wm token frequencies so E_{w ~ P_nat}[score(ctx, w)] == 0.
3. Evaluates held-out no_wm FPR first, then runs N=24 generation + Qwen2.5-3B rew1/rew2 + NumAcc.
"""
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

from cmltw.attacks import QwenParaphraser
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import compute_text_z_score
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector
from run_chartqa_7b_clean import chartqa_relaxed_accuracy
from run_stage_d1_large200 import build_public_200_suite


class ContextInvariantMapper(nn.Module):
    def __init__(self, in_dim: int = 512, out_dim: int = 64, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


def _extract_prefixes(tok, text: str, win_tokens: int = 20, stride: int = 6) -> list[str]:
    ids = tok.encode(text, add_special_tokens=False)
    out = []
    for pos in range(4, len(ids), stride):
        sub = ids[max(0, pos - win_tokens) : pos]
        out.append(tok.decode(sub, skip_special_tokens=True))
    return out


@torch.inference_mode()
def encode_clip_batch(clip_m, clip_p, texts: list[str], device: torch.device, bs: int = 128) -> torch.Tensor:
    if not texts:
        return torch.zeros((0, 512), device=device)
    outs = []
    for s in range(0, len(texts), bs):
        inp = clip_p(text=texts[s : s + bs], padding=True, truncation=True, return_tensors="pt").to(device)
        e = clip_m.get_text_features(**inp).float()
        outs.append(F.normalize(e, dim=-1))
    return torch.cat(outs, dim=0)


def train_ctx_mapper(
    clip_m, clip_p, tok, heldout_texts: list[dict], device: torch.device, seed: int = 42, steps: int = 250
) -> tuple[ContextInvariantMapper, torch.Tensor]:
    # Collect (orig_prefix, rew1_prefix) pairs from held-out samples
    pairs_a, pairs_b = [], []
    for x in heldout_texts:
        a = _extract_prefixes(tok, x["txt"], stride=8)
        b = _extract_prefixes(tok, x["rew1_txt"], stride=8)
        # Align by relative position in text
        for i, pa in enumerate(a):
            j = min(len(b) - 1, int(round(i * max(1, len(b) - 1) / max(1, len(a) - 1)))) if b else -1
            if j >= 0:
                pairs_a.append(pa)
                pairs_b.append(b[j])
    ea = encode_clip_batch(clip_m, clip_p, pairs_a, device)
    eb = encode_clip_batch(clip_m, clip_p, pairs_b, device)
    mu = ea.mean(dim=0, keepdim=True)
    ea = F.normalize(ea - mu, dim=-1)
    eb = F.normalize(eb - mu, dim=-1)

    torch.manual_seed(seed)
    mapper = ContextInvariantMapper(in_dim=512, out_dim=64, hidden=256).to(device)
    opt = torch.optim.AdamW(mapper.parameters(), lr=2e-3, weight_decay=1e-4)
    n_p = ea.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, n_p, (min(128, n_p),), device=device)
        za = mapper(ea[idx])
        zb = mapper(eb[idx])
        # 1. Paraphrase invariance
        pos_loss = (1.0 - (za * zb).sum(dim=-1)).mean()
        # 2. Spread / orthogonality across unrelated contexts (so null correlation -> 0)
        sim_mat = za @ zb.T
        eye = torch.eye(za.shape[0], device=device)
        neg_loss = ((sim_mat * (1.0 - eye)) ** 2).mean()
        mean_loss = (za.mean(dim=0) ** 2).sum() + (zb.mean(dim=0) ** 2).sum()
        loss = pos_loss + 4.0 * neg_loss + 2.0 * mean_loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    mapper.eval()
    with torch.no_grad():
        za_all = mapper(ea)
        zb_all = mapper(eb)
        print(f"[SIR-Train] pairs={n_p} | pos_cos={(za_all*zb_all).sum(1).mean():.3f} | "
              f"rand_cos={(za_all*torch.roll(zb_all,1,0)).sum(1).mean():.3f}", flush=True)
    return mapper, mu


def build_token_proj_bank(
    embed_weight: torch.Tensor,
    heldout_ids: list[list[int]],
    km: DualLayerKeyManager,
    out_dim: int = 64,
    device: torch.device = torch.device("cuda"),
) -> torch.Tensor:
    """Project token embeddings into R^out_dim and subtract empirical natural-token mean so E[w]=0."""
    w = embed_weight.detach().float()
    w = F.normalize(w, dim=-1)
    g = torch.Generator(device="cpu").manual_seed(km.get_text_step_seed(7) & ((1 << 63) - 1))
    proj = torch.randn((w.shape[1], out_dim), generator=g, dtype=torch.float32).to(w.device) / math.sqrt(float(w.shape[1]))
    tok_vecs = (w @ proj).to(device)  # [V, D]
    # Empirical natural token frequency centering on held-out no_wm tokens
    flat_ids = torch.tensor([tid for seq in heldout_ids for tid in seq if 0 <= tid < tok_vecs.shape[0]], device=device, dtype=torch.long)
    emp_mean = tok_vecs[flat_ids].mean(dim=0, keepdim=True)
    tok_vecs = tok_vecs - emp_mean
    # Scale each token vector to unit norm? No, keep norm ~1 on average across natural tokens
    nat_norm = tok_vecs[flat_ids].norm(dim=-1).mean().clamp_min(1e-6)
    tok_vecs = tok_vecs / nat_norm
    return tok_vecs


@torch.inference_mode()
def score_sir_text(
    tok, clip_m, clip_p, mapper, mu_clip: torch.Tensor, tok_vecs: torch.Tensor,
    ids: list[int], win_tokens: int = 20, device: torch.device = torch.device("cuda"),
) -> float:
    if len(ids) < 6:
        return 0.0
    ctxs = [tok.decode(ids[max(0, pos - win_tokens) : pos], skip_special_tokens=True) for pos in range(4, len(ids))]
    e = encode_clip_batch(clip_m, clip_p, ctxs, device)
    e = F.normalize(e - mu_clip, dim=-1)
    z_ctx = mapper(e)  # [T, D]
    tgt = torch.tensor(ids[4:], device=device, dtype=torch.long).clamp(0, tok_vecs.shape[0] - 1)
    v_tok = tok_vecs[tgt]  # [T, D]
    # Per-step continuous score: z_ctx . v_tok, normalized by std on natural tokens (computed empirically per step via random perm or fixed sqrt(D))
    raw = (z_ctx * v_tok).sum(dim=-1) * math.sqrt(float(z_ctx.shape[1]))
    return float(raw.sum().item() / math.sqrt(float(len(ctxs))))


@torch.inference_mode()
def generate_sir(
    adapter: ShowO2Adapter, prompt: str, max_new_tokens: int,
    clip_m, clip_p, mapper, mu_clip: torch.Tensor, tok_vecs: torch.Tensor,
    delta: float = 3.5, ltw_thresh: float = 0.0, win_tokens: int = 20,
    temperature: float = 0.8, top_p: float = 0.95,
) -> tuple[str, list[int], float]:
    tok = adapter.tokenizer
    sys_ids = tok("system\nYou are a helpful assistant.<|im_end|>", add_special_tokens=False)["input_ids"]
    role_a = tok("\n<|im_start|>user\n", add_special_tokens=False)["input_ids"]
    role_b = tok("\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    inp_ids = [adapter.showo_token_ids["bos_id"]] + sys_ids + role_a + tok(prompt, add_special_tokens=False)["input_ids"] + role_b
    cur = torch.tensor([inp_ids], dtype=torch.long, device=adapter.device)
    past_kv = None
    gen, pts = [], []
    eos_id, tok_eos = adapter.showo_token_ids["eos_id"], tok.eos_token_id
    log_v = float(np.log(adapter.vocab_size))

    for step in range(max_new_tokens):
        out = adapter.model.showo(input_ids=cur, use_cache=True, past_key_values=past_kv, output_hidden_states=False)
        past_kv = out.past_key_values
        logits = out.logits[:, -1, :].float()
        probs_raw = torch.softmax(logits, dim=-1)
        ent = float(-(probs_raw * torch.log(probs_raw.clamp_min(1e-12))).sum().item()) / log_v

        p_step = 0.0
        if step >= 4 and ent >= ltw_thresh:
            p_step = 1.0
            ctx_str = tok.decode(gen[max(0, len(gen) - win_tokens) :], skip_special_tokens=True)
            e = encode_clip_batch(clip_m, clip_p, [ctx_str], adapter.device)
            e = F.normalize(e - mu_clip, dim=-1)
            z_ctx = mapper(e)[0]  # [D]
            # Bounded smooth bias in [-delta, +delta] via tanh of scaled inner product
            bias = delta * torch.tanh(tok_vecs @ z_ctx * math.sqrt(float(z_ctx.numel())) * 0.5)
            logits = logits + bias.unsqueeze(0)
        pts.append(p_step)

        scaled = logits / max(temperature, 1e-5)
        s_log, s_idx = torch.sort(scaled, descending=True)
        cp = torch.cumsum(torch.softmax(s_log, dim=-1), dim=-1)
        rm = cp > top_p
        rm[:, 1:] = rm[:, :-1].clone()
        rm[:, 0] = False
        s_log[rm] = float("-inf")
        nt = int(s_idx.gather(-1, torch.multinomial(torch.softmax(s_log, dim=-1), 1)).item())
        if nt == eos_id or nt == tok_eos:
            break
        gen.append(nt)
        cur = torch.tensor([[nt]], dtype=torch.long, device=adapter.device)
    return tok.decode(gen, skip_special_tokens=True), gen, float(np.mean(pts)) if pts else 0.0


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    base_dir = Path("outputs/attack_sweep")
    out = Path("outputs/sir_text_small24")
    out.mkdir(parents=True, exist_ok=True)

    suite_all = build_public_200_suite(coco_json=Path("data/coco/captions_500.json"), n_coco=100, n_chartqa=100)
    texts_all = json.loads((base_dir / "texts.json").read_text(encoding="utf-8"))
    idxs = list(range(0, 12)) + list(range(100, 112))
    idx_set = set(idxs)
    heldout = [texts_all["no_wm"][i] for i in range(len(suite_all)) if i not in idx_set]
    suite = [suite_all[i] for i in idxs]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)
    tok, vocab = adapter.tokenizer, adapter.vocab_size
    km = DualLayerKeyManager(master_key=b"cm-ltw-sir-text-key")

    clip_m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(device).eval()
    clip_p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)

    mapper, mu_clip = train_ctx_mapper(clip_m, clip_p, tok, heldout, device)
    emb_w = adapter.model.showo.get_input_embeddings().weight
    tok_vecs = build_token_proj_bank(emb_w, [x["txt_ids"] for x in heldout], km, out_dim=64, device=device)

    # 1. Held-out null FPR on 176 no_wm samples (clean & rew1)
    th = 2.7119
    zc_176 = [score_sir_text(tok, clip_m, clip_p, mapper, mu_clip, tok_vecs, x["txt_ids"], device=device) for x in heldout]
    zr_176 = [score_sir_text(tok, clip_m, clip_p, mapper, mu_clip, tok_vecs, tok.encode(x["rew1_txt"], add_special_tokens=False), device=device) for x in heldout]
    print(f"[SIR Null-176] clean mean={np.mean(zc_176):.3f} std={np.std(zc_176):.3f} fpr={np.mean(np.array(zc_176)>th):.4f} | "
          f"rew1 mean={np.mean(zr_176):.3f} std={np.std(zr_176):.3f} fpr={np.mean(np.array(zr_176)>th):.4f}", flush=True)

    # 2. Generate 24 samples: kgw_ltw, sir_d35_all, sir_d35_ltw, sir_d50_ltw
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=3.5)
    sys_data = {}
    kgw = []
    for it in suite:
        txt, ids, _, pt = adapter.generate_text_with_stats(
            prompt=it["text_prompt"], max_new_tokens=it["max_new_tokens"],
            mode="ltw_entropy", text_injector=text_inj, ltw_entropy_thresh=0.1245,
        )
        kgw.append({"txt": txt, "ids": ids, "pt": float(np.mean(pt)) if pt else 0.0, "gt_val": it["gt_val"], "domain": it["domain"]})
    sys_data["kgw_ltw"] = kgw

    for name, delta, ltw_t in [("sir_d35_all", 3.5, 0.0), ("sir_d35_ltw", 3.5, 0.1245), ("sir_d50_ltw", 5.0, 0.1245)]:
        t_s = time.time()
        lst = []
        for it in suite:
            txt, ids, pt = generate_sir(adapter, it["text_prompt"], it["max_new_tokens"], clip_m, clip_p, mapper, mu_clip, tok_vecs, delta=delta, ltw_thresh=ltw_t)
            lst.append({"txt": txt, "ids": ids, "pt": pt, "gt_val": it["gt_val"], "domain": it["domain"]})
        sys_data[name] = lst
        print(f"[Gen:{name}] 24 samples in {time.time()-t_s:.1f}s", flush=True)

    del adapter
    gc.collect()
    torch.cuda.empty_cache()

    para = QwenParaphraser()
    para.load()
    for name, lst in sys_data.items():
        r1 = para.paraphrase_batch([x["txt"] for x in lst], batch_size=16, max_new_tokens=110)
        r2 = para.paraphrase_batch(r1, batch_size=16, max_new_tokens=110)
        for x, a, b in zip(lst, r1, r2):
            x["rew1"], x["rew2"] = a, b
    para.unload()

    summary = {}
    for name, lst in sys_data.items():
        rows = []
        for x in lst:
            ids = x["ids"]
            r1_ids = tok.encode(x["rew1"], add_special_tokens=False)
            r2_ids = tok.encode(x["rew2"], add_special_tokens=False)
            t50_ids = ids[: max(4, len(ids) // 2)]
            if name == "kgw_ltw":
                zc = compute_text_z_score(ids, km, vocab, 0.25)
                z1 = compute_text_z_score(r1_ids, km, vocab, 0.25)
                z2 = compute_text_z_score(r2_ids, km, vocab, 0.25)
                zt = compute_text_z_score(t50_ids, km, vocab, 0.25)
            else:
                zc = score_sir_text(tok, clip_m, clip_p, mapper, mu_clip, tok_vecs, ids, device=device)
                z1 = score_sir_text(tok, clip_m, clip_p, mapper, mu_clip, tok_vecs, r1_ids, device=device)
                z2 = score_sir_text(tok, clip_m, clip_p, mapper, mu_clip, tok_vecs, r2_ids, device=device)
                zt = score_sir_text(tok, clip_m, clip_p, mapper, mu_clip, tok_vecs, t50_ids, device=device)
            acc = chartqa_relaxed_accuracy(x["txt"], x["gt_val"]) if x["gt_val"] is not None else None
            rows.append({"dom": x["domain"], "pt": x["pt"], "zc": zc, "z1": z1, "z2": z2, "zt": zt, "acc": acc})
        coco = [r for r in rows if r["dom"] == "coco_nat"]
        chrt = [r for r in rows if r["dom"] == "chartqa_sci"]
        summary[name] = {
            "num_acc": round(float(np.mean([r["acc"] for r in chrt])), 4),
            "pt": round(float(np.mean([r["pt"] for r in rows])), 3),
            "all": {k: round(float(np.mean([r[k] > th for r in rows])), 4) for k in ("zc", "z1", "z2", "zt")},
            "coco": {k: round(float(np.mean([r[k] > th for r in coco])), 4) for k in ("zc", "z1", "z2", "zt")},
            "chart": {k: round(float(np.mean([r[k] > th for r in chrt])), 4) for k in ("zc", "z1", "z2", "zt")},
            "mean_z": {k: round(float(np.mean([r[k] for r in rows])), 2) for k in ("zc", "z1", "z2", "zt")},
        }
        print(f"[SIR:{name:12s}] Acc={summary[name]['num_acc']:.3f} pt={summary[name]['pt']:.2f} | "
              f"ALL={summary[name]['all']} | COCO={summary[name]['coco']} | CHART={summary[name]['chart']}", flush=True)

    (out / "summary.json").write_text(json.dumps({"null_176": {"clean_fpr": float(np.mean(np.array(zc_176)>th)), "rew1_fpr": float(np.mean(np.array(zr_176)>th))}, "systems": summary}, indent=2), encoding="utf-8")
    print(f"[SIR24] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
