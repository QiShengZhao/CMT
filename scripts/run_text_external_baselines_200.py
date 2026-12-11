"""Evaluate external SOTA text watermarking baselines:
  - Unigram-Watermark (Zhao et al., ICLR 2024; global 50% green list, no freq strat, no numeric skip)
  - SynthID-Text (Dathathri et al., Nature 2024; non-distortionary 30-layer tournament)
against no_wm, kgw_ltw, and funi_d45 on the exact paired outputs/unified_v3_200 (N=200) suite.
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
from transformers import CLIPModel, CLIPProcessor

from cmltw.attacks import QwenParaphraser
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import CalibratedMaxStoufferDetector
from cmltw.watermark.text_external_baselines import (
    build_global_unigram_mask,
    score_global_unigram,
    score_synthid_text,
    synthid_tournament_sample,
)
from run_unified_v3_200 import TEXT_ATTACKS, build_leakfree_suite, generate_freq_unigram_batch


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


@torch.inference_mode()
def generate_synthid_batch(
    adapter: ShowO2Adapter,
    prompts: list[str],
    max_new_tokens: int = 220,
    temperature: float = 0.8,
    top_p: float = 0.95,
    num_layers: int = 30,
    context_window: int = 4,
) -> list[tuple[str, list[int]]]:
    """Left-padded batched KV-cache generation with SynthID-Text tournament sampling."""
    b = len(prompts)
    if b == 0:
        return []
    tok = adapter.tokenizer
    sys_ids = tok("system\nYou are a helpful assistant.<|im_end|>", add_special_tokens=False)["input_ids"]
    role_a = tok("\n<|im_start|>user\n", add_special_tokens=False)["input_ids"]
    role_b = tok("\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    seqs = [
        [adapter.showo_token_ids["bos_id"]] + sys_ids + role_a + tok(p, add_special_tokens=False)["input_ids"] + role_b
        for p in prompts
    ]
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
    full_hist: list[list[int]] = [list(s) for s in seqs]
    finished = [False] * b
    eos_id, tok_eos = adapter.showo_token_ids["eos_id"], tok.eos_token_id
    past_kv = None
    ones_col = torch.ones((b, 1), dtype=torch.bool, device=adapter.device)
    next_pos = torch.tensor(cur_pos, dtype=torch.long, device=adapter.device)

    for _ in range(max_new_tokens):
        if all(finished):
            break
        out = adapter.model.showo(
            input_ids=input_ids,
            attention_mask=attn_mask_4d,
            position_ids=position_ids,
            use_cache=True,
            past_key_values=past_kv,
            output_hidden_states=False,
        )
        past_kv = out.past_key_values
        logits = out.logits[:, -1, :].float()
        scaled = logits / max(temperature, 1e-5)
        s_log, s_idx = torch.sort(scaled, descending=True)
        cp = torch.cumsum(F.softmax(s_log, dim=-1), dim=-1)
        rm = cp > top_p
        rm[:, 1:] = rm[:, :-1].clone()
        rm[:, 0] = False
        s_log[rm] = float("-inf")
        s_probs = F.softmax(s_log, dim=-1)

        step_ids = []
        for i in range(b):
            if finished[i]:
                step_ids.append(int(pad_id))
                continue
            valid_c = ~rm[i]
            cands = s_idx[i][valid_c]
            probs_c = s_probs[i][valid_c]
            ctx = full_hist[i][-context_window:]
            nt = synthid_tournament_sample(probs_c, cands, ctx, num_layers=num_layers)
            if nt == eos_id or nt == tok_eos:
                finished[i] = True
                step_ids.append(int(pad_id))
            else:
                gen[i].append(int(nt))
                full_hist[i].append(int(nt))
                step_ids.append(int(nt))

        input_ids = torch.tensor(step_ids, dtype=torch.long, device=adapter.device).unsqueeze(1)
        position_ids = next_pos.unsqueeze(1)
        next_pos = next_pos + 1
        attn_mask_4d = torch.cat([attn_mask_4d[:, :, -1:, :], ones_col.unsqueeze(1).unsqueeze(1)], dim=-1)

    return [(tok.decode(g, skip_special_tokens=True).strip(), g) for g in gen]


@torch.inference_mode()
def compute_qwen_ppl(para: QwenParaphraser, texts: list[str], batch_size: int = 8) -> float:
    """Compute mean per-token perplexity under frozen Qwen2.5-3B-Instruct."""
    tok = para.tokenizer
    model = para.model
    device = next(model.parameters()).device
    nlls = []
    for s in range(0, len(texts), batch_size):
        chunk = [t if t.strip() else "Empty." for t in texts[s : s + batch_size]]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        out = model(**enc)
        logits = out.logits[:, :-1, :].float()
        labels = enc["input_ids"][:, 1:]
        mask = enc["attention_mask"][:, 1:].bool()
        loss_per_tok = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="none")
        loss_per_tok = loss_per_tok.view(labels.shape)
        for i in range(labels.size(0)):
            m = mask[i]
            if m.sum() > 0:
                nlls.append(float(loss_per_tok[i][m].mean().item()))
    return float(np.exp(np.mean(nlls)))


def numeric_jaccard(a: str, b: str) -> float:
    na = set(re.findall(r"\d+(?:\.\d+)?", a))
    nb = set(re.findall(r"\d+(?:\.\d+)?", b))
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    return float(len(na & nb) / len(na | nb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3-dir", default="outputs/unified_v3_200")
    ap.add_argument("--text-batch-size", type=int, default=16)
    ap.add_argument("--unigram-seed", type=int, default=202406)
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    v3 = Path(args.v3_dir)
    suite = build_leakfree_suite(n_coco=100, n_chartqa=100)
    n = len(suite)
    v3_texts = _load_json(v3 / "texts.json")
    ext_p = v3 / "text_external_baselines.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)
    tok, vocab = adapter.tokenizer, adapter.vocab_size
    uni_mask = build_global_unigram_mask(vocab, gamma=0.5, seed=args.unigram_seed)
    uni_mask_gpu = uni_mask.to(device)
    dummy_num_gpu = torch.zeros(vocab, dtype=torch.bool, device=device)

    if ext_p.exists():
        ext_texts = _load_json(ext_p)
    else:
        ext_texts = {}
        t0 = time.time()
        # 1. Generate Unigram-Watermark (delta=4.5, no freq strat, no numeric skip)
        uni_lst = []
        for s in range(0, n, args.text_batch_size):
            chunk = suite[s : s + args.text_batch_size]
            res = generate_freq_unigram_batch(
                adapter, [it["text_prompt"] for it in chunk], 220, uni_mask_gpu, dummy_num_gpu,
                delta=4.5, skip_numeric=False,
            )
            for off, (txt, ids, _) in enumerate(res):
                uni_lst.append({"idx": s + off, "txt": txt, "txt_ids": [int(x) for x in ids]})
        ext_texts["unigram_orig"] = uni_lst
        print(f"[TextExt] unigram_orig generated in {time.time()-t0:.1f}s", flush=True)

        # 2. Generate SynthID-Text (30-layer binary tournament)
        t1 = time.time()
        syn_lst = []
        for s in range(0, n, args.text_batch_size):
            chunk = suite[s : s + args.text_batch_size]
            res = generate_synthid_batch(adapter, [it["text_prompt"] for it in chunk], max_new_tokens=220, num_layers=30)
            for off, (txt, ids) in enumerate(res):
                syn_lst.append({"idx": s + off, "txt": txt, "txt_ids": [int(x) for x in ids]})
        ext_texts["synthid_text"] = syn_lst
        print(f"[TextExt] synthid_text generated in {time.time()-t1:.1f}s", flush=True)
        _dump_json(ext_p, ext_texts)

    # Offload Show-o2 and load Qwen2.5-3B-Instruct for paraphrasing + PPL
    adapter.model.to("cpu")
    del adapter
    gc.collect()
    torch.cuda.empty_cache()

    para = QwenParaphraser()
    para.load()

    need_para = any("rew1_txt" not in x for kind in ("unigram_orig", "synthid_text") for x in ext_texts[kind])
    if need_para:
        for kind in ("unigram_orig", "synthid_text"):
            lst = ext_texts[kind]
            r1 = para.paraphrase_batch([x["txt"] for x in lst], batch_size=16, max_new_tokens=240)
            r2 = para.paraphrase_batch(r1, batch_size=16, max_new_tokens=240)
            for x, a, b in zip(lst, r1, r2):
                ids = x["txt_ids"]
                r1_ids = tok.encode(a, add_special_tokens=False)
                r2_ids = tok.encode(b, add_special_tokens=False)
                t50_ids = ids[: max(4, len(ids) // 2)]
                if kind == "unigram_orig":
                    x["z_t"] = {k: score_global_unigram(s_ids, uni_mask) for k, s_ids in zip(TEXT_ATTACKS, (ids, r1_ids, r2_ids, t50_ids))}
                else:
                    x["z_t"] = {k: score_synthid_text(s_ids) for k, s_ids in zip(TEXT_ATTACKS, (ids, r1_ids, r2_ids, t50_ids))}
                x["rew1_txt"], x["rew2_txt"] = a, b
        _dump_json(ext_p, ext_texts)

    # Compute Qwen2.5-3B PPL across all 5 systems
    all_systems = {
        "no_wm": v3_texts["no_wm"],
        "kgw_ltw": v3_texts["kgw_ltw"],
        "unigram_orig": ext_texts["unigram_orig"],
        "synthid_text": ext_texts["synthid_text"],
        "funi_d45": v3_texts["funi_d45"],
    }
    ppl_by_sys = {k: round(compute_qwen_ppl(para, [x["txt"] for x in lst]), 3) for k, lst in all_systems.items()}
    para.unload()
    del para
    gc.collect()
    torch.cuda.empty_cache()

    # Compute CLIP-Text Sim vs no_wm
    clip_m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(device).eval()
    clip_p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)

    def _clip_txt_embs(lst):
        outs = []
        for s in range(0, len(lst), 64):
            inp = clip_p(text=lst[s : s + 64], padding=True, truncation=True, return_tensors="pt").to(device)
            with torch.no_grad():
                outs.append(F.normalize(clip_m.get_text_features(**inp).float(), dim=-1).cpu())
        return torch.cat(outs, 0)

    emb_nowm_t = _clip_txt_embs([x["txt"] for x in all_systems["no_wm"]])
    clip_sim_by_sys = {
        k: round(float((_clip_txt_embs([x["txt"] for x in lst]) * emb_nowm_t).sum(dim=-1).mean().item()), 4)
        for k, lst in all_systems.items()
    }
    del clip_m, clip_p
    torch.cuda.empty_cache()

    # Summarize TPR@1%FPR and ChartQA numeric preservation
    det = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    th = det.threshold
    doms = np.array([it["domain"] for it in suite])
    masks = {"all": np.ones(n, bool), "coco_nat": doms == "coco_nat", "chartqa_sci": doms == "chartqa_sci"}
    chart_idx = np.where(masks["chartqa_sci"])[0]
    nowm_txts = [x["txt"] for x in all_systems["no_wm"]]

    summary = {
        "n": n,
        "threshold": round(th, 4),
        "unigram_seed": args.unigram_seed,
        "clip_text_sim_vs_nowm": clip_sim_by_sys,
        "qwen3b_ppl": ppl_by_sys,
        "chartqa_num_jaccard_vs_nowm": {},
        "mean_len_tokens": {},
        "tpr": {},
        "mean_z": {},
        "elapsed_s": 0.0,
    }
    for k, lst in all_systems.items():
        summary["chartqa_num_jaccard_vs_nowm"][k] = round(
            float(np.mean([numeric_jaccard(lst[i]["txt"], nowm_txts[i]) for i in chart_idx])), 4
        )
        summary["mean_len_tokens"][k] = round(float(np.mean([len(x["txt_ids"]) for x in lst])), 1)
        summary["tpr"][k] = {
            ta: {dn: round(float((np.array([x["z_t"][ta] for x in lst])[mk] > th).mean()), 4) for dn, mk in masks.items()}
            for ta in TEXT_ATTACKS
        }
        summary["mean_z"][k] = {
            ta: round(float(np.mean([x["z_t"][ta] for x in lst])), 3) for ta in TEXT_ATTACKS
        }

    summary["elapsed_s"] = round(time.time() - t_all, 1)
    _dump_json(v3 / "text_external_baselines_summary.json", summary)
    print(f"[TextExt] ALL DONE in {summary['elapsed_s']}s", flush=True)
    for k in all_systems:
        t = summary["tpr"][k]
        print(
            f"  {k:14s} | CLIP={clip_sim_by_sys[k]:.4f} | PPL={ppl_by_sys[k]:.2f} | NumJac={summary['chartqa_num_jaccard_vs_nowm'][k]:.4f} | "
            f"clean={t['clean']['all']:.4f} rew1={t['rew1']['all']:.4f} rew2={t['rew2']['all']:.4f} trunc50={t['trunc50']['all']:.4f}"
        )


if __name__ == "__main__":
    main()
