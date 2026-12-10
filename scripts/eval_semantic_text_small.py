"""Small-sample (N=24: 12 COCO + 12 ChartQA) validation of sentence-level semantic watermarking
vs KGW token-level watermarking under Qwen2.5-3B paraphrasing (rew1, rew2) and truncation (trunc50).
Also checks null FPR on the 176 held-out no_wm samples from outputs/attack_sweep/texts.json.
"""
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
from cmltw.detection import CalibratedMaxStoufferDetector, compute_text_z_score
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector
from cmltw.watermark.text_semantic import (
    SemanticTextWatermarker,
    is_factual_numeric_sentence,
    split_sentences,
)
from run_chartqa_7b_clean import chartqa_relaxed_accuracy
from run_stage_d1_large200 import build_public_200_suite

SENT_END_RE = re.compile(r"[.!?](?:\s|$)|\n")


@torch.inference_mode()
def generate_sentence_semantic(
    adapter: ShowO2Adapter,
    prompt: str,
    max_new_tokens: int,
    sem_wm: SemanticTextWatermarker,
    k_cands: int = 16,
    selective_numeric_skip: bool = True,
    temperature: float = 0.85,
    top_p: float = 0.95,
) -> tuple[str, list[int], int, int]:
    """Generate text sentence-by-sentence using batched candidate semantic selection."""
    sys_ids = adapter.tokenizer("system\nYou are a helpful assistant.<|im_end|>", add_special_tokens=False)["input_ids"]
    role_a = adapter.tokenizer("\n<|im_start|>user\n", add_special_tokens=False)["input_ids"]
    role_b = adapter.tokenizer("\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    prefix_ids = (
        [adapter.showo_token_ids["bos_id"]]
        + sys_ids
        + role_a
        + adapter.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        + role_b
    )
    eos_id = adapter.showo_token_ids["eos_id"]
    tok_eos = adapter.tokenizer.eos_token_id
    generated: list[int] = []
    n_wm_sents = 0
    n_skip_sents = 0

    while len(generated) < max_new_tokens:
        rem = max_new_tokens - len(generated)
        sent_budget = min(36, rem)
        cur_prefix = prefix_ids + generated
        # Batched candidate rollout of size k_cands
        inp = torch.tensor(cur_prefix, dtype=torch.long, device=adapter.device).unsqueeze(0).expand(k_cands, -1)
        pos_ids = torch.arange(len(cur_prefix), device=adapter.device).unsqueeze(0).expand(k_cands, -1)
        cand_ids: list[list[int]] = [[] for _ in range(k_cands)]
        done = [False] * k_cands
        past_kv = None

        for step in range(sent_budget):
            if all(done):
                break
            out = adapter.model.showo(
                input_ids=inp,
                position_ids=pos_ids,
                use_cache=True,
                past_key_values=past_kv,
                output_hidden_states=False,
            )
            past_kv = out.past_key_values
            logits = out.logits[:, -1, :].float() / max(temperature, 1e-4)
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            rm = cum_probs > top_p
            rm[:, 1:] = rm[:, :-1].clone()
            rm[:, 0] = False
            sorted_logits[rm] = float("-inf")
            probs = F.softmax(sorted_logits, dim=-1)
            next_toks = sorted_idx.gather(-1, torch.multinomial(probs, num_samples=1)).squeeze(-1).tolist()

            for i, nt in enumerate(next_toks):
                if done[i]:
                    continue
                if nt == eos_id or nt == tok_eos:
                    done[i] = True
                    continue
                cand_ids[i].append(int(nt))
                if len(cand_ids[i]) >= 6:
                    txt_i = adapter.tokenizer.decode(cand_ids[i], skip_special_tokens=True)
                    if SENT_END_RE.search(txt_i):
                        done[i] = True

            inp = torch.tensor(next_toks, dtype=torch.long, device=adapter.device).unsqueeze(1)
            pos_ids = torch.full((k_cands, 1), len(cur_prefix) + step, dtype=torch.long, device=adapter.device)

        cand_texts = [adapter.tokenizer.decode(c, skip_special_tokens=True).strip() for c in cand_ids]
        non_empty = [i for i, t in enumerate(cand_texts) if len(t) > 0]
        if not non_empty:
            break

        # If selective_numeric_skip and first candidate is a numeric factual sentence, keep cand 0 unwatermarked
        if selective_numeric_skip and is_factual_numeric_sentence(cand_texts[non_empty[0]]):
            chosen_idx = non_empty[0]
            n_skip_sents += 1
        else:
            scores = sem_wm.encode_centered([cand_texts[i] for i in non_empty]) @ sem_wm.u0
            chosen_idx = non_empty[int(np.argmax(scores))]
            n_wm_sents += 1

        chosen_toks = cand_ids[chosen_idx]
        if not chosen_toks:
            break
        generated.extend(chosen_toks)
        # Stop if sentence ended with EOS (did not hit punctuation)
        if len(chosen_toks) < sent_budget and not SENT_END_RE.search(cand_texts[chosen_idx]):
            break

    return adapter.tokenizer.decode(generated, skip_special_tokens=True).strip(), generated, n_wm_sents, n_skip_sents


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    base_dir = Path("outputs/attack_sweep")
    out = Path("outputs/semantic_text_small24")
    out.mkdir(parents=True, exist_ok=True)

    suite_all = build_public_200_suite(coco_json=Path("data/coco/captions_500.json"), n_coco=100, n_chartqa=100)
    texts_all = json.loads((base_dir / "texts.json").read_text(encoding="utf-8"))

    # Use held-out 176 samples (not in idxs) to fit corpus mean mu cleanly (zero test leakage)
    idxs = list(range(0, 12)) + list(range(100, 112))
    idx_set = set(idxs)
    heldout_sents = [s for i, x in enumerate(texts_all["no_wm"]) if i not in idx_set for s in split_sentences(x["txt"])]

    km = DualLayerKeyManager(master_key=b"cm-ltw-semantic-text-key")
    sem_wm = SemanticTextWatermarker(km, device="cuda")
    sem_wm.fit_corpus_mean(heldout_sents)

    # 1. Held-out null FPR on 176 no_wm samples (clean & rew1)
    th = 2.7119
    heldout_z_clean = [sem_wm.score_text(texts_all["no_wm"][i]["txt"]) for i in range(len(suite_all)) if i not in idx_set]
    heldout_z_rew1 = [sem_wm.score_text(texts_all["no_wm"][i]["rew1_txt"]) for i in range(len(suite_all)) if i not in idx_set]
    print(f"[Null-176] clean mean={np.mean(heldout_z_clean):.3f} fpr={np.mean(np.array(heldout_z_clean)>th):.4f} | "
          f"rew1 mean={np.mean(heldout_z_rew1):.3f} fpr={np.mean(np.array(heldout_z_rew1)>th):.4f}", flush=True)

    # 2. Generate 24 samples under 3 text systems: kgw_ltw, sem_k16_all, sem_k16_selective
    suite = [suite_all[i] for i in idxs]
    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)
    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=3.5)

    systems_data = {}
    # Baseline 1: no_wm from texts_all
    systems_data["no_wm"] = [{"txt": texts_all["no_wm"][i]["txt"], "ids": texts_all["no_wm"][i]["txt_ids"],
                              "gt_val": suite_all[i]["gt_val"], "domain": suite_all[i]["domain"]} for i in idxs]

    # Baseline 2: KGW ltw_cal
    kgw_list = []
    for k_i, it in enumerate(suite):
        txt, ids, _, _ = adapter.generate_text_with_stats(
            prompt=it["text_prompt"], max_new_tokens=it["max_new_tokens"],
            mode="ltw_entropy", text_injector=text_inj, ltw_entropy_thresh=0.1245,
        )
        kgw_list.append({"txt": txt, "ids": ids, "gt_val": it["gt_val"], "domain": it["domain"]})
    systems_data["kgw_ltw"] = kgw_list

    # Semantic K=16 (all sentences) & Semantic K=16 (selective numeric skip)
    for sys_name, sel_skip in [("sem_k16_all", False), ("sem_k16_selective", True)]:
        t_s = time.time()
        lst = []
        for it in suite:
            txt, ids, n_wm, n_sk = generate_sentence_semantic(
                adapter, it["text_prompt"], it["max_new_tokens"], sem_wm,
                k_cands=16, selective_numeric_skip=sel_skip,
            )
            lst.append({"txt": txt, "ids": ids, "gt_val": it["gt_val"], "domain": it["domain"],
                        "n_wm_sents": n_wm, "n_skip_sents": n_sk})
        systems_data[sys_name] = lst
        print(f"[Gen:{sys_name}] 24 samples in {time.time()-t_s:.1f}s", flush=True)

    tok, vocab = adapter.tokenizer, adapter.vocab_size
    del adapter
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Paraphrase with Qwen2.5-3B (rew1, rew2)
    para = QwenParaphraser()
    para.load()
    for sys_name, lst in systems_data.items():
        r1 = para.paraphrase_batch([x["txt"] for x in lst], batch_size=16, max_new_tokens=110)
        r2 = para.paraphrase_batch(r1, batch_size=16, max_new_tokens=110)
        for x, a, b in zip(lst, r1, r2):
            x["rew1"], x["rew2"] = a, b
    para.unload()

    # 4. Score all systems
    summary = {}
    for sys_name, lst in systems_data.items():
        is_sem = sys_name.startswith("sem_")
        rows = []
        for x in lst:
            ids = x["ids"]
            t50 = tok.decode(ids[: max(4, len(ids) // 2)], skip_special_tokens=True)
            if is_sem:
                zc, z1, z2, zt = sem_wm.score_text(x["txt"]), sem_wm.score_text(x["rew1"]), sem_wm.score_text(x["rew2"]), sem_wm.score_text(t50)
            elif sys_name == "no_wm":
                zc, z1, z2, zt = sem_wm.score_text(x["txt"]), sem_wm.score_text(x["rew1"]), sem_wm.score_text(x["rew2"]), sem_wm.score_text(t50)
            else:
                zc = compute_text_z_score(ids, km, vocab, 0.25)
                z1 = compute_text_z_score(tok.encode(x["rew1"], add_special_tokens=False), km, vocab, 0.25)
                z2 = compute_text_z_score(tok.encode(x["rew2"], add_special_tokens=False), km, vocab, 0.25)
                zt = compute_text_z_score(ids[: max(4, len(ids) // 2)], km, vocab, 0.25)
            acc = chartqa_relaxed_accuracy(x["txt"], x["gt_val"]) if x["gt_val"] is not None else None
            rows.append({"dom": x["domain"], "zc": zc, "z1": z1, "z2": z2, "zt": zt, "acc": acc})

        coco = [r for r in rows if r["dom"] == "coco_nat"]
        chrt = [r for r in rows if r["dom"] == "chartqa_sci"]
        summary[sys_name] = {
            "num_acc": round(float(np.mean([r["acc"] for r in chrt])), 4),
            "all": {k: round(float(np.mean([r[k] > th for r in rows])), 4) for k in ("zc", "z1", "z2", "zt")},
            "coco": {k: round(float(np.mean([r[k] > th for r in coco])), 4) for k in ("zc", "z1", "z2", "zt")},
            "chart": {k: round(float(np.mean([r[k] > th for r in chrt])), 4) for k in ("zc", "z1", "z2", "zt")},
            "mean_z": {k: round(float(np.mean([r[k] for r in rows])), 2) for k in ("zc", "z1", "z2", "zt")},
        }
        print(f"[Result:{sys_name:18s}] NumAcc={summary[sys_name]['num_acc']:.3f} | "
              f"ALL(clean/rew1/rew2/t50)={summary[sys_name]['all']} | COCO={summary[sys_name]['coco']}", flush=True)

    (out / "summary.json").write_text(json.dumps({"null_176": {"clean_fpr": float(np.mean(np.array(heldout_z_clean)>th)), "rew1_fpr": float(np.mean(np.array(heldout_z_rew1)>th))}, "systems": summary}, indent=2), encoding="utf-8")
    print(f"[SemText24] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
