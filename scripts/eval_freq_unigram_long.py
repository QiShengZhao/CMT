"""Test frequency-stratified Unigram (gamma=0.5, context=0) + numeric-only gating on longer outputs (180 tokens).
Stratifies vocabulary by empirical token frequency in held-out no_wm texts (pairing adjacent-frequency
tokens 50/50 into green/red) to eliminate null-mean drift and keep empirical FPR <= 1%.
"""
import gc
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from cmltw.attacks import QwenParaphraser
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import compute_text_z_score
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector
from run_chartqa_7b_clean import chartqa_relaxed_accuracy
from run_stage_d1_large200 import build_public_200_suite

_DIGIT_RE = re.compile(r"[0-9]")


def build_freq_stratified_mask(
    heldout_ids: list[list[int]], vocab_size: int, seed: int
) -> torch.Tensor:
    counts = Counter(tid for seq in heldout_ids for tid in seq if 0 <= tid < vocab_size)
    # Sort seen tokens by descending frequency, then unseen tokens deterministically
    seen_sorted = [tid for tid, _ in counts.most_common()]
    seen_set = set(seen_sorted)
    unseen = [tid for tid in range(vocab_size) if tid not in seen_set]
    rng = np.random.default_rng(seed)
    rng.shuffle(unseen)
    ordered = seen_sorted + unseen

    mask = torch.zeros(vocab_size, dtype=torch.bool)
    # Pair adjacent tokens in frequency order: 1 green, 1 red at random
    for i in range(0, len(ordered) - 1, 2):
        if rng.random() < 0.5:
            mask[ordered[i]] = True
        else:
            mask[ordered[i + 1]] = True
    return mask


def build_numeric_token_mask(tok, vocab_size: int) -> torch.Tensor:
    """True for tokens containing digits (0-9) so numeric answers can be protected."""
    num_mask = torch.zeros(vocab_size, dtype=torch.bool)
    for tid in range(vocab_size):
        s = tok.decode([tid], skip_special_tokens=False)
        if _DIGIT_RE.search(s):
            num_mask[tid] = True
    return num_mask


def score_unigram(ids: list[int], mask_cpu: torch.Tensor, gamma: float = 0.5) -> float:
    if len(ids) < 2:
        return 0.0
    hits = sum(1 for tid in ids if 0 <= tid < mask_cpu.numel() and bool(mask_cpu[tid].item()))
    n = len(ids)
    return (hits - gamma * n) / math.sqrt(n * gamma * (1.0 - gamma) + 1e-8)


@torch.inference_mode()
def generate_freq_unigram(
    adapter: ShowO2Adapter, prompt: str, max_new_tokens: int,
    mask_gpu: torch.Tensor, num_mask_gpu: torch.Tensor, delta: float,
    skip_numeric: bool = True, temperature: float = 0.8, top_p: float = 0.95,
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
    bias = delta * mask_gpu.to(torch.float32).unsqueeze(0)

    for _ in range(max_new_tokens):
        out = adapter.model.showo(input_ids=cur, use_cache=True, past_key_values=past_kv, output_hidden_states=False)
        past_kv = out.past_key_values
        logits = out.logits[:, -1, :].float()
        # Check if model's top-1 prediction is a numeric token -> skip watermark bias on this step
        top1 = int(torch.argmax(logits, dim=-1).item())
        if skip_numeric and 0 <= top1 < num_mask_gpu.numel() and bool(num_mask_gpu[top1].item()):
            pts.append(0.0)
        else:
            logits = logits + bias
            pts.append(1.0)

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
    out = Path("outputs/freq_unigram_long24")
    out.mkdir(parents=True, exist_ok=True)

    suite_all = build_public_200_suite(coco_json=Path("data/coco/captions_500.json"), n_coco=100, n_chartqa=100)
    texts_all = json.loads((base_dir / "texts.json").read_text(encoding="utf-8"))
    idxs = list(range(0, 12)) + list(range(100, 112))
    idx_set = set(idxs)
    heldout = [texts_all["no_wm"][i] for i in range(len(suite_all)) if i not in idx_set]
    suite = []
    for i in idxs:
        it = dict(suite_all[i])
        it["max_new_tokens"] = 180
        if it["domain"] == "chartqa_sci":
            it["text_prompt"] = it["text_prompt"].replace("give a concise 25-word factual takeaway", "give a detailed 130-word analytical explanation")
        else:
            it["text_prompt"] = it["text_prompt"].replace("80-word", "140-word")
        suite.append(it)

    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)
    tok, vocab = adapter.tokenizer, adapter.vocab_size
    km = DualLayerKeyManager(master_key=b"cm-ltw-freq-unigram-key")
    th = 2.7119

    # Split heldout into 100 for frequency estimation and 76+100 for checking? Use first 88 to build mask, next 88 for strict out-of-sample FPR!
    mask_cpu = build_freq_stratified_mask([x["txt_ids"] for x in heldout[:88]], vocab, seed=12345)
    num_mask_cpu = build_numeric_token_mask(tok, vocab)
    zc_oos = [score_unigram(x["txt_ids"], mask_cpu) for x in heldout[88:]]
    zr_oos = [score_unigram(tok.encode(x["rew1_txt"], add_special_tokens=False), mask_cpu) for x in heldout[88:]]
    print(f"[FreqUni Null-OOS88] clean mean={np.mean(zc_oos):.3f} std={np.std(zc_oos):.3f} fpr={np.mean(np.array(zc_oos)>th):.4f} | "
          f"rew1 mean={np.mean(zr_oos):.3f} std={np.std(zr_oos):.3f} fpr={np.mean(np.array(zr_oos)>th):.4f}", flush=True)

    mask_gpu = mask_cpu.to(adapter.device)
    num_gpu = num_mask_cpu.to(adapter.device)
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=3.5)

    sys_data = {}
    # Baselines: no_wm (180 tok) & kgw_ltw (180 tok)
    for bname, mode in [("no_wm_180", "no_wm"), ("kgw_ltw_180", "ltw_entropy")]:
        lst = []
        for it in suite:
            txt, ids, _, pt = adapter.generate_text_with_stats(
                prompt=it["text_prompt"], max_new_tokens=180,
                mode=mode, text_injector=text_inj if mode != "no_wm" else None, ltw_entropy_thresh=0.1245,
            )
            lst.append({"txt": txt, "ids": ids, "pt": float(np.mean(pt)) if pt else 0.0, "gt_val": it["gt_val"], "domain": it["domain"]})
        sys_data[bname] = lst

    for name, delta in [("funi_d35", 3.5), ("funi_d40", 4.0), ("funi_d45", 4.5)]:
        lst = []
        for it in suite:
            txt, ids, pt = generate_freq_unigram(adapter, it["text_prompt"], 180, mask_gpu, num_gpu, delta=delta, skip_numeric=True)
            lst.append({"txt": txt, "ids": ids, "pt": pt, "gt_val": it["gt_val"], "domain": it["domain"]})
        sys_data[name] = lst

    del adapter
    gc.collect()
    torch.cuda.empty_cache()

    para = QwenParaphraser()
    para.load()
    for name, lst in sys_data.items():
        r1 = para.paraphrase_batch([x["txt"] for x in lst], batch_size=16, max_new_tokens=200)
        r2 = para.paraphrase_batch(r1, batch_size=16, max_new_tokens=200)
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
            if name == "kgw_ltw_180":
                zc, z1, z2, zt = [compute_text_z_score(s, km, vocab, 0.25) for s in (ids, r1_ids, r2_ids, t50_ids)]
            else:
                zc, z1, z2, zt = [score_unigram(s, mask_cpu) for s in (ids, r1_ids, r2_ids, t50_ids)]
            acc = chartqa_relaxed_accuracy(x["txt"], x["gt_val"]) if x["gt_val"] is not None else None
            rows.append({"dom": x["domain"], "len": len(ids), "pt": x["pt"], "zc": zc, "z1": z1, "z2": z2, "zt": zt, "acc": acc})
        coco = [r for r in rows if r["dom"] == "coco_nat"]
        chrt = [r for r in rows if r["dom"] == "chartqa_sci"]
        summary[name] = {
            "num_acc": round(float(np.mean([r["acc"] for r in chrt])), 4),
            "mean_len": round(float(np.mean([r["len"] for r in rows])), 1),
            "pt": round(float(np.mean([r["pt"] for r in rows])), 3),
            "all": {k: round(float(np.mean([r[k] > th for r in rows])), 4) for k in ("zc", "z1", "z2", "zt")},
            "coco": {k: round(float(np.mean([r[k] > th for r in coco])), 4) for k in ("zc", "z1", "z2", "zt")},
            "chart": {k: round(float(np.mean([r[k] > th for r in chrt])), 4) for k in ("zc", "z1", "z2", "zt")},
            "mean_z": {k: round(float(np.mean([r[k] for r in rows])), 2) for k in ("zc", "z1", "z2", "zt")},
        }
        print(f"[{name:12s}] len={summary[name]['mean_len']} Acc={summary[name]['num_acc']:.3f} pt={summary[name]['pt']:.2f} | "
              f"ALL={summary[name]['all']} | COCO={summary[name]['coco']} | CHART={summary[name]['chart']}", flush=True)

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[FreqUni24] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
