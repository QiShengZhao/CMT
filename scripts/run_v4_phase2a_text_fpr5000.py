"""Phase 2A: Leak-free Freq-Unigram seed calibration on Val=500, 5,000-text low-FPR
out-of-sample evaluation, and untouched Test=1,000 text + paraphrase + LLM hidden prep.
"""
import argparse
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
from eval_freq_unigram_long import build_freq_stratified_mask, build_numeric_token_mask, score_unigram
from run_unified_v3_200 import generate_freq_unigram_batch


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _tamper_digits(txt: str) -> str:
    return re.sub(r"[0-9]", lambda m: str((int(m.group(0)) + 3) % 10), txt)


def _build_vanilla_unigram_mask(vocab_size: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(vocab_size)
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    mask[torch.from_numpy(perm[: vocab_size // 2]).long()] = True
    return mask


def _batch_score_unigram(ids_list: list[list[int]], mask_cpu: torch.Tensor, max_len: int | None = None) -> np.ndarray:
    mask_np = mask_cpu.numpy()
    v_n = len(mask_np)
    zs = []
    for seq in ids_list:
        s = seq[:max_len] if max_len is not None else seq
        n = len(s)
        if n < 2:
            zs.append(0.0)
            continue
        arr = np.asarray(s, dtype=np.int64)
        valid = (arr >= 0) & (arr < v_n)
        hits = int(mask_np[arr[valid]].sum())
        zs.append((hits - 0.5 * n) / math.sqrt(0.25 * n + 1e-8))
    return np.asarray(zs, dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-dir", default="outputs/v4_scale")
    ap.add_argument("--text-bs", type=int, default=160)
    args = ap.parse_args()

    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    v4 = Path(args.v4_dir)
    p2 = v4 / "phase2"
    p2.mkdir(parents=True, exist_ok=True)

    splits = _load_json(v4 / "splits.json")["splits"]
    calib = _load_json(v4 / "funi_calib_val500.json")
    vocab_size = int(calib["vocab_size"])
    val_nowm_ids = [x["ids"] for x in calib["val_nowm"]]

    # Pre-order tokens once on Val=500 for fast 50-seed stratified sweeps
    counts = Counter(tid for seq in val_nowm_ids for tid in seq if 0 <= tid < vocab_size)
    seen_sorted = [tid for tid, _ in counts.most_common()]
    seen_set = set(seen_sorted)
    unseen = [tid for tid in range(vocab_size) if tid not in seen_set]

    def _fast_freq_mask(seed: int) -> torch.Tensor:
        rng = np.random.default_rng(seed)
        unseen_shuf = list(unseen)
        rng.shuffle(unseen_shuf)
        ordered = seen_sorted + unseen_shuf
        mask = torch.zeros(vocab_size, dtype=torch.bool)
        half_len = (len(ordered) // 2) * 2
        pairs = np.asarray(ordered[:half_len], dtype=np.int64).reshape(-1, 2)
        pick = rng.random(len(pairs)) < 0.5
        greens = np.where(pick, pairs[:, 0], pairs[:, 1])
        mask[torch.from_numpy(greens)] = True
        return mask

    # 1. Leak-free seed selection strictly on Val=500
    frozen_funi_path = p2 / "funi_frozen_v4.json"
    if frozen_funi_path.exists():
        frz = _load_json(frozen_funi_path)
        best_seed = int(frz["frozen_seed"])
        funi_mask_cpu = torch.zeros(vocab_size, dtype=torch.bool)
        funi_mask_cpu[torch.tensor(frz["funi_green_indices"], dtype=torch.long)] = True
        print(f"[Phase 2A-1] Loaded frozen Freq-Unigram seed={best_seed}", flush=True)
    else:
        print("[Phase 2A-1] Sweeping 50 seeds on Val=500 val_nowm ...", flush=True)
        cand_rows = []
        for s in range(20260400, 20260450):
            m = _fast_freq_mask(s)
            zs = _batch_score_unigram(val_nowm_ids, m)
            fpr_271 = float((zs > 2.7119).mean())
            fpr_233 = float((zs > 2.3263).mean())
            cand_rows.append((fpr_271, abs(float(zs.mean())), fpr_233, s, m))
        cand_rows.sort(key=lambda r: (r[0], r[1]))
        best_fpr271, best_abs_mu, best_fpr233, best_seed, funi_mask_cpu = cand_rows[0]
        frz = {
            "vocab_size": vocab_size,
            "frozen_seed": int(best_seed),
            "val500_fpr_27119": round(best_fpr271, 4),
            "val500_fpr_23263": round(best_fpr233, 4),
            "val500_abs_mean_z": round(best_abs_mu, 4),
            "val500_50seed_mean_fpr_27119": round(float(np.mean([r[0] for r in cand_rows])), 4),
            "funi_green_indices": torch.nonzero(funi_mask_cpu, as_tuple=False).squeeze(-1).tolist(),
        }
        _dump_json(frozen_funi_path, frz)
        print(
            f"  Frozen Val-selected seed={best_seed}: val500_fpr@2.7119={best_fpr271:.4f}, "
            f"50-seed Val mean={frz['val500_50seed_mean_fpr_27119']:.4f}",
            flush=True,
        )

    # Disjoint test=1,000 items (500 COCO + 500 ChartQA) & 5,000 fpr items
    fpr_items = splits["text_fpr_neg"]
    test_coco = [it for it in splits["test"] if it["domain"] == "coco_nat"][:500]
    test_cqa = [it for it in splits["test"] if it["domain"] == "chartqa_sci"][:500]
    test_items = test_coco + test_cqa
    assert len(test_items) == 1000 and len(fpr_items) == 5000

    used_keys = {it["raw_key"] for it in splits["train"] + splits["val_cal"] + fpr_items}
    assert not ({it["raw_key"] for it in test_items} & used_keys), "Leakage detected in test_items!"

    # 2 & 3a: Show-o2 text generation (5,000 null + 1,000 test no_wm + 1,000 test funi_d45)
    fpr_jsonl = p2 / "fpr5000_texts.jsonl"
    done_fpr = 0
    if fpr_jsonl.exists():
        done_fpr = sum(1 for ln in fpr_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip())
    test_texts_partial = p2 / "test1000_texts_partial.json"
    test_texts_path = p2 / "test1000_texts.json"
    test_hidden_path = p2 / "test1000_text_hidden.pt"

    adapter = None
    if done_fpr < 5000 or not test_texts_partial.exists():
        print("[Phase 2A-2] Loading Show-o2-1.5B for 5,000 null + 2,000 test texts ...", flush=True)
        adapter = ShowO2Adapter(num_inference_steps=20)
        adapter.load(eager_attention=False)
        num_mask_gpu = build_numeric_token_mask(adapter.tokenizer, vocab_size).to(adapter.device)
        funi_mask_gpu = funi_mask_cpu.to(adapter.device)

        if done_fpr < 5000:
            t0 = time.time()
            with fpr_jsonl.open("a", encoding="utf-8") as f:
                for start in range(done_fpr, 5000, 500):
                    end = min(5000, start + 500)
                    chunk_recs = []
                    for bs_start in range(start, end, args.text_bs):
                        sub = fpr_items[bs_start : min(end, bs_start + args.text_bs)]
                        out_b = adapter.generate_text_batch_with_stats(
                            [it["text_prompt"] for it in sub],
                            [it["max_new_tokens"] for it in sub],
                            mode="no_wm",
                        )
                        for j, (txt, ids, _, _) in enumerate(out_b):
                            chunk_recs.append({"idx": bs_start + j, "domain": sub[j]["domain"], "ids": ids, "len": len(ids)})
                    for r in chunk_recs:
                        f.write(json.dumps(r) + "\n")
                    f.flush()
                    print(f"  [FPR5000 gen] {end}/5000 ({time.time()-t0:.1f}s)", flush=True)

        if not test_texts_partial.exists():
            t0 = time.time()
            nowm_recs = []
            funi_recs = []
            for s in range(0, 1000, args.text_bs):
                sub = test_items[s : min(1000, s + args.text_bs)]
                out_nw = adapter.generate_text_batch_with_stats(
                    [it["text_prompt"] for it in sub],
                    [it["max_new_tokens"] for it in sub],
                    mode="no_wm",
                )
                for txt, ids, _, _ in out_nw:
                    nowm_recs.append({"txt": txt, "ids": ids})
                out_wm = generate_freq_unigram_batch(
                    adapter,
                    [it["text_prompt"] for it in sub],
                    max_new_tokens=220,
                    mask_gpu=funi_mask_gpu,
                    num_mask_gpu=num_mask_gpu,
                    delta=4.5,
                    skip_numeric=True,
                )
                for txt, ids, ratio in out_wm:
                    funi_recs.append({"txt": txt, "ids": ids, "wm_ratio": round(ratio, 4)})
                print(f"  [Test1000 text gen] {min(1000, s + args.text_bs)}/1000 ({time.time()-t0:.1f}s)", flush=True)
            _dump_json(test_texts_partial, {"no_wm": nowm_recs, "funi_d45": funi_recs})

    # Compute out-of-sample 5,000-text FPR report
    fpr5000_sum_path = p2 / "v4_fpr5000_summary.json"
    if not fpr5000_sum_path.exists():
        fpr_recs = [json.loads(ln) for ln in fpr_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()][:5000]
        fpr_ids = [r["ids"] for r in fpr_recs]
        zs_frz = _batch_score_unigram(fpr_ids, funi_mask_cpu)
        slice_stats = {}
        for l_cap in (64, 128, 192, None):
            lbl = "full" if l_cap is None else f"L{l_cap}"
            zl = _batch_score_unigram(fpr_ids, funi_mask_cpu, max_len=l_cap)
            slice_stats[lbl] = {
                "mean_z": round(float(zl.mean()), 4),
                "std_z": round(float(zl.std()), 4),
                "fpr_at_2.7119": round(float((zl > 2.7119).mean()), 5),
                "fpr_at_2.3263": round(float((zl > 2.3263).mean()), 5),
                "fpr_at_3.0902": round(float((zl > 3.0902).mean()), 5),
                "fpr_at_3.4808": round(float((zl > 3.4808).mean()), 5),
            }

        # 50 independent seeds stability comparison on N=5,000
        funi_50_271, funi_50_233 = [], []
        van_50_271, van_50_233 = [], []
        for s in range(20260500, 20260550):
            mf = _fast_freq_mask(s)
            zf = _batch_score_unigram(fpr_ids, mf)
            funi_50_271.append(float((zf > 2.7119).mean()))
            funi_50_233.append(float((zf > 2.3263).mean()))

            mv = _build_vanilla_unigram_mask(vocab_size, s)
            zv = _batch_score_unigram(fpr_ids, mv)
            van_50_271.append(float((zv > 2.7119).mean()))
            van_50_233.append(float((zv > 2.3263).mean()))

        fpr_summary = {
            "n_null": len(fpr_ids),
            "mean_tokens": round(float(np.mean([len(s) for s in fpr_ids])), 2),
            "frozen_seed": int(best_seed),
            "frozen_seed_eval": slice_stats,
            "seed50_sweep_on_5000": {
                "freq_unigram": {
                    "mean_fpr_2.7119": round(float(np.mean(funi_50_271)), 5),
                    "std_fpr_2.7119": round(float(np.std(funi_50_271)), 5),
                    "max_fpr_2.7119": round(float(np.max(funi_50_271)), 5),
                    "pct_seeds_le_1pct_at_2.7119": round(float(np.mean(np.array(funi_50_271) <= 0.01)), 4),
                    "mean_fpr_2.3263": round(float(np.mean(funi_50_233)), 5),
                    "max_fpr_2.3263": round(float(np.max(funi_50_233)), 5),
                },
                "vanilla_unigram": {
                    "mean_fpr_2.7119": round(float(np.mean(van_50_271)), 5),
                    "std_fpr_2.7119": round(float(np.std(van_50_271)), 5),
                    "max_fpr_2.7119": round(float(np.max(van_50_271)), 5),
                    "pct_seeds_le_1pct_at_2.7119": round(float(np.mean(np.array(van_50_271) <= 0.01)), 4),
                    "mean_fpr_2.3263": round(float(np.mean(van_50_233)), 5),
                    "max_fpr_2.3263": round(float(np.max(van_50_233)), 5),
                },
            },
        }
        _dump_json(fpr5000_sum_path, fpr_summary)
        _dump_json(Path("docs/results/v4_fpr5000_summary.json"), fpr_summary)
        print(
            f"[FPR5000] Frozen seed full FPR@2.7119={slice_stats['full']['fpr_at_2.7119']:.4f}, "
            f"@3.0902={slice_stats['full']['fpr_at_3.0902']:.4f} | "
            f"50-seed Freq-Unigram={fpr_summary['seed50_sweep_on_5000']['freq_unigram']['mean_fpr_2.7119']:.4f} "
            f"vs Vanilla={fpr_summary['seed50_sweep_on_5000']['vanilla_unigram']['mean_fpr_2.7119']:.4f}",
            flush=True,
        )

    # 3b. Paraphrase Test=1,000 funi_d45 via Qwen2.5-3B-Instruct
    if not test_texts_path.exists():
        if adapter is not None:
            del adapter.model, adapter.vae
            del adapter
            adapter = None
            gc.collect()
            torch.cuda.empty_cache()

        part = _load_json(test_texts_partial)
        qp = QwenParaphraser()
        qp.load()
        t0 = time.time()
        rew_txts = qp.paraphrase_batch([x["txt"] for x in part["funi_d45"]], batch_size=96, max_new_tokens=220)
        qp.unload()
        del qp
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  [Test1000 Qwen paraphrase] 1000 texts in {time.time()-t0:.1f}s", flush=True)

        for i in range(1000):
            part["funi_d45"][i]["rew1_txt"] = rew_txts[i]
        _dump_json(test_texts_path, part)

    # 3c. Extract Show-o2 full-length hidden embeddings & pre-tokenize rew1 ids for Test=1,000
    if not test_hidden_path.exists():
        if adapter is None:
            adapter = ShowO2Adapter(num_inference_steps=20)
            adapter.load(eager_attention=False)
        tx = _load_json(test_texts_path)
        tok = adapter.tokenizer
        for rec in tx["funi_d45"]:
            rec["rew1_ids"] = tok(rec["rew1_txt"], add_special_tokens=False)["input_ids"]
            rec["zt_orig"] = round(score_unigram(rec["ids"], funi_mask_cpu, gamma=0.5), 4)
            rec["zt_rew1"] = round(score_unigram(rec["rew1_ids"], funi_mask_cpu, gamma=0.5), 4)
        for rec in tx["no_wm"]:
            rec["zt"] = round(score_unigram(rec["ids"], funi_mask_cpu, gamma=0.5), 4)
        _dump_json(test_texts_path, tx)

        orig_s = [x["txt"] for x in tx["funi_d45"]]
        rew1_s = [x["rew1_txt"] for x in tx["funi_d45"]]
        nowm_s = [x["txt"] for x in tx["no_wm"]]
        num_s = [_tamper_digits(s) for s in orig_s]

        emb_out = {
            "test_orig": adapter.extract_text_hidden_embeddings(orig_s, batch_size=64, max_length=384),
            "test_rew1": adapter.extract_text_hidden_embeddings(rew1_s, batch_size=64, max_length=384),
            "test_nowm": adapter.extract_text_hidden_embeddings(nowm_s, batch_size=64, max_length=384),
            "test_num_tampered": adapter.extract_text_hidden_embeddings(num_s, batch_size=64, max_length=384),
        }
        torch.save(emb_out, test_hidden_path)
        print(f"  Saved {test_hidden_path}", flush=True)

    print(f"[Phase 2A ALL DONE] in {round(time.time() - t_all, 1)}s", flush=True)


if __name__ == "__main__":
    main()
