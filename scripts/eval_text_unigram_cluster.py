"""Fast N=24 validation of context-free Unigram (gamma=0.5) and embedding-cluster Unigram
vs KGW (context=1) under Qwen2.5-3B paraphrasing (rew1, rew2) and truncation (trunc50).
First verifies empirical FPR on 176 held-out no_wm samples.
"""
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from cmltw.attacks import QwenParaphraser
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import compute_text_z_score
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector
from cmltw.watermark.text_injector import _green_mask_from_seed
from run_chartqa_7b_clean import chartqa_relaxed_accuracy
from run_stage_d1_large200 import build_public_200_suite


def build_unigram_mask(km: DualLayerKeyManager, vocab_size: int, gamma: float, device: torch.device) -> torch.Tensor:
    seed = km.get_text_step_seed(0)
    return _green_mask_from_seed(seed, vocab_size, gamma, device)


def build_cluster_unigram_mask(
    embed_weight: torch.Tensor,
    km: DualLayerKeyManager,
    n_bits: int = 10,
) -> torch.Tensor:
    """Assign each token to an LSH semantic bucket of its normalized embedding, then hash bucket -> 50% green."""
    w = embed_weight.detach().float().cpu()
    w = w / (w.norm(dim=-1, keepdim=True) + 1e-8)
    seed = km.get_text_step_seed(1)
    g = torch.Generator(device="cpu").manual_seed(seed & ((1 << 63) - 1))
    proj = torch.randn((w.shape[1], n_bits), generator=g, dtype=torch.float32)
    bits = (w @ proj >= 0).to(torch.int64)
    pow2 = (1 << torch.arange(n_bits, dtype=torch.int64))
    bucket_id = (bits * pow2).sum(dim=-1)
    # Deterministic 50% green per bucket
    n_buckets = 1 << n_bits
    perm = torch.randperm(n_buckets, generator=g)
    green_buckets = torch.zeros(n_buckets, dtype=torch.bool)
    green_buckets[perm[: n_buckets // 2]] = True
    return green_buckets[bucket_id]


def score_unigram_mask(token_ids: list[int], mask_cpu: torch.Tensor, gamma: float) -> float:
    if len(token_ids) < 2:
        return 0.0
    hits = sum(1 for tid in token_ids if 0 <= tid < mask_cpu.numel() and bool(mask_cpu[tid].item()))
    n = len(token_ids)
    return (hits - gamma * n) / math.sqrt(n * gamma * (1.0 - gamma) + 1e-8)


@torch.inference_mode()
def generate_with_fixed_mask(
    adapter: ShowO2Adapter,
    prompt: str,
    max_new_tokens: int,
    mask_gpu: torch.Tensor,
    delta: float,
    ltw_thresh: float = 0.0,
    temperature: float = 0.8,
    top_p: float = 0.95,
) -> tuple[str, list[int], float]:
    sys_ids = adapter.tokenizer("system\nYou are a helpful assistant.<|im_end|>", add_special_tokens=False)["input_ids"]
    role_a = adapter.tokenizer("\n<|im_start|>user\n", add_special_tokens=False)["input_ids"]
    role_b = adapter.tokenizer("\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    inp_ids = (
        [adapter.showo_token_ids["bos_id"]]
        + sys_ids
        + role_a
        + adapter.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        + role_b
    )
    cur = torch.tensor([inp_ids], dtype=torch.long, device=adapter.device)
    past_kv = None
    gen, pts = [], []
    eos_id, tok_eos = adapter.showo_token_ids["eos_id"], adapter.tokenizer.eos_token_id
    log_v = float(np.log(adapter.vocab_size))
    bias = delta * mask_gpu.to(torch.float32).unsqueeze(0)

    for _ in range(max_new_tokens):
        out = adapter.model.showo(input_ids=cur, use_cache=True, past_key_values=past_kv, output_hidden_states=False)
        past_kv = out.past_key_values
        logits = out.logits[:, -1, :].float()
        probs_raw = torch.softmax(logits, dim=-1)
        ent = float(-(probs_raw * torch.log(probs_raw.clamp_min(1e-12))).sum().item()) / log_v
        if ent >= ltw_thresh:
            logits = logits + bias
            pts.append(1.0)
        else:
            pts.append(0.0)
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
    return adapter.tokenizer.decode(gen, skip_special_tokens=True), gen, float(np.mean(pts)) if pts else 0.0


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    base_dir = Path("outputs/attack_sweep")
    out = Path("outputs/text_unigram_small24")
    out.mkdir(parents=True, exist_ok=True)

    suite_all = build_public_200_suite(coco_json=Path("data/coco/captions_500.json"), n_coco=100, n_chartqa=100)
    texts_all = json.loads((base_dir / "texts.json").read_text(encoding="utf-8"))
    idxs = list(range(0, 12)) + list(range(100, 112))
    idx_set = set(idxs)
    suite = [suite_all[i] for i in idxs]

    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)
    km = DualLayerKeyManager(master_key=b"cm-ltw-unigram-test-key")
    vocab = adapter.vocab_size
    th = 2.7119

    # Build masks
    uni_mask_cpu = build_unigram_mask(km, vocab, 0.5, torch.device("cpu"))
    emb_w = adapter.model.showo.get_input_embeddings().weight
    clu_mask_cpu = build_cluster_unigram_mask(emb_w, km, n_bits=10)
    print(f"[Masks] uni_green_frac={uni_mask_cpu.float().mean():.3f}, clu_green_frac={clu_mask_cpu.float().mean():.3f}", flush=True)

    # 1. Held-out null FPR on 176 no_wm samples
    tok = adapter.tokenizer
    for name, m_cpu in [("unigram_g05", uni_mask_cpu), ("cluster_g05", clu_mask_cpu)]:
        zc_176 = [score_unigram_mask(texts_all["no_wm"][i]["txt_ids"], m_cpu, 0.5) for i in range(len(suite_all)) if i not in idx_set]
        zr_176 = [score_unigram_mask(tok.encode(texts_all["no_wm"][i]["rew1_txt"], add_special_tokens=False), m_cpu, 0.5)
                  for i in range(len(suite_all)) if i not in idx_set]
        print(f"[Null-176 {name:12s}] clean mean={np.mean(zc_176):.2f} fpr={np.mean(np.array(zc_176)>th):.4f} | "
              f"rew1 mean={np.mean(zr_176):.2f} fpr={np.mean(np.array(zr_176)>th):.4f}", flush=True)

    # 2. Generate 24 samples for: kgw_ltw, unigram_d35, unigram_d45, cluster_d45, unigram_d45_ltw
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=3.5)
    sys_data = {}

    kgw = []
    for it in suite:
        txt, ids, _, p_t = adapter.generate_text_with_stats(
            prompt=it["text_prompt"], max_new_tokens=it["max_new_tokens"],
            mode="ltw_entropy", text_injector=text_inj, ltw_entropy_thresh=0.1245,
        )
        kgw.append({"txt": txt, "ids": ids, "p_t": float(np.mean(p_t)) if p_t else 0.0, "gt_val": it["gt_val"], "domain": it["domain"]})
    sys_data["kgw_ltw"] = (kgw, None, 0.25)

    uni_gpu = uni_mask_cpu.to(adapter.device)
    clu_gpu = clu_mask_cpu.to(adapter.device)
    for name, m_gpu, m_cpu, delta, ltw_t in [
        ("uni_d35_all", uni_gpu, uni_mask_cpu, 3.5, 0.0),
        ("uni_d45_all", uni_gpu, uni_mask_cpu, 4.5, 0.0),
        ("uni_d45_ltw", uni_gpu, uni_mask_cpu, 4.5, 0.1245),
        ("clu_d45_ltw", clu_gpu, clu_mask_cpu, 4.5, 0.1245),
    ]:
        lst = []
        for it in suite:
            txt, ids, pt = generate_with_fixed_mask(adapter, it["text_prompt"], it["max_new_tokens"], m_gpu, delta, ltw_t)
            lst.append({"txt": txt, "ids": ids, "p_t": pt, "gt_val": it["gt_val"], "domain": it["domain"]})
        sys_data[name] = (lst, m_cpu, 0.5)

    del adapter
    gc.collect()
    torch.cuda.empty_cache()

    para = QwenParaphraser()
    para.load()
    for name, (lst, _, _) in sys_data.items():
        r1 = para.paraphrase_batch([x["txt"] for x in lst], batch_size=16, max_new_tokens=110)
        r2 = para.paraphrase_batch(r1, batch_size=16, max_new_tokens=110)
        for x, a, b in zip(lst, r1, r2):
            x["rew1"], x["rew2"] = a, b
    para.unload()

    summary = {}
    for name, (lst, m_cpu, gamma) in sys_data.items():
        rows = []
        for x in lst:
            ids = x["ids"]
            r1_ids = tok.encode(x["rew1"], add_special_tokens=False)
            r2_ids = tok.encode(x["rew2"], add_special_tokens=False)
            t50_ids = ids[: max(4, len(ids) // 2)]
            if m_cpu is None:
                zc = compute_text_z_score(ids, km, vocab, gamma)
                z1 = compute_text_z_score(r1_ids, km, vocab, gamma)
                z2 = compute_text_z_score(r2_ids, km, vocab, gamma)
                zt = compute_text_z_score(t50_ids, km, vocab, gamma)
            else:
                zc = score_unigram_mask(ids, m_cpu, gamma)
                z1 = score_unigram_mask(r1_ids, m_cpu, gamma)
                z2 = score_unigram_mask(r2_ids, m_cpu, gamma)
                zt = score_unigram_mask(t50_ids, m_cpu, gamma)
            acc = chartqa_relaxed_accuracy(x["txt"], x["gt_val"]) if x["gt_val"] is not None else None
            rows.append({"dom": x["domain"], "pt": x["p_t"], "zc": zc, "z1": z1, "z2": z2, "zt": zt, "acc": acc})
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
        print(f"[{name:12s}] Acc={summary[name]['num_acc']:.3f} pt={summary[name]['pt']:.2f} | "
              f"ALL={summary[name]['all']} | COCO={summary[name]['coco']} | CHART={summary[name]['chart']}", flush=True)

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Unigram24] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
