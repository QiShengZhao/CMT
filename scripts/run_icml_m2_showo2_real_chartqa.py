"""ICML M2: Real Multimodal ChartQA VQA Accuracy on Show-o2-1.5B (N=500 real chart PNGs).

Evaluates 5 arms on identical frozen Show-o2 vision embeddings (N=500 real ChartQA charts
drawn prioritizing the held-out `test` split with zero train/val leakage):
  1. no_wm
  2. kgw_d45 (skip_numeric=False)
  3. unigram_d45 (seed=202406, skip_numeric=False)
  4. funi_d45_no_skip (ablation: frozen Freq-Unigram with skip_numeric=False)
  5. funi_d45_skip_num (Ours: frozen Freq-Unigram with skip_numeric=True)

Reports overall ChartQA accuracy (5% relaxed numeric or case-insensitive exact match),
pure-numeric ChartQA accuracy (with B=2000 95% CIs), clean text TPR @ tau=2.7119,
mean output tokens, and numeric-skip fraction.
"""
import argparse
import io
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch

from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.detection import compute_text_z_score
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector
from cmltw.watermark.text_external_baselines import build_global_unigram_mask, score_global_unigram
from eval_freq_unigram_long import build_numeric_token_mask, score_unigram
from run_chartqa_7b_clean import _parse_float, chartqa_relaxed_accuracy


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> list[float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def _extract_answer_span(pred_text: str) -> str:
    m = re.search(r"final\s*answer\s*[:\-]\s*(.+)", pred_text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        span = m.group(1).strip().splitlines()[0].strip()
        if span:
            return span
    first_ln = pred_text.strip().splitlines()[0].strip() if pred_text.strip() else ""
    return first_ln.split(". ")[0] if ". " in first_ln else first_ln


def _eval_chartqa_item(pred_text: str, gt_str: str, gt_val: float | None) -> float:
    span = _extract_answer_span(pred_text)
    if gt_val is not None:
        if chartqa_relaxed_accuracy(span, gt_val) > 0.5:
            return 1.0
        # Also allow full first line in case answer contains decimal with trailing period
        first_ln = pred_text.strip().splitlines()[0].strip() if pred_text.strip() else ""
        return float(chartqa_relaxed_accuracy(first_ln, gt_val))
    norm_pred = " ".join(re.sub(r"[^\w\s.%-]", " ", span.lower()).split())
    norm_gt = " ".join(re.sub(r"[^\w\s.%-]", " ", gt_str.lower()).split())
    if not norm_gt:
        return 0.0
    return 1.0 if (norm_gt == norm_pred or re.search(rf"\b{re.escape(norm_gt)}\b", norm_pred)) else 0.0


def load_heldout_chartqa_items(parquet_path: Path, splits_path: Path, n_eval: int = 500) -> list[dict]:
    splits = _load_json(splits_path)["splits"]
    banned = {it["raw_key"] for it in splits["train"] + splits["val_cal"] if it["domain"] == "chartqa_sci"}
    preferred = [it["raw_key"] for it in splits["test"] if it["domain"] == "chartqa_sci"]

    df = pd.read_parquet(parquet_path)
    by_q: dict[str, list[dict]] = {}
    for idx, row in df.iterrows():
        nq = " ".join(str(row["query"]).strip().split())
        if nq in banned:
            continue
        labels = row["label"]
        gt_str = str(labels[0]) if isinstance(labels, (list, np.ndarray)) and len(labels) > 0 else str(labels)
        gt_val = _parse_float(gt_str)
        img_field = row["image"]
        img_bytes = img_field["bytes"] if isinstance(img_field, dict) and "bytes" in img_field else img_field
        if not isinstance(img_bytes, (bytes, bytearray)):
            continue
        rec = {
            "id": f"cqa_{idx:04d}",
            "query": str(row["query"]).strip(),
            "norm_q": nq,
            "gt_str": gt_str,
            "gt_val": gt_val,
            "is_numeric": gt_val is not None,
            "img_bytes": img_bytes,
        }
        by_q.setdefault(nq, []).append(rec)

    selected: list[dict] = []
    seen_q: set[str] = set()
    # First prioritize numeric questions from held-out `test` split, then any remaining held-out items
    for want_num in (True, False):
        for nq in preferred:
            if len(selected) >= n_eval:
                break
            if nq in seen_q or nq not in by_q:
                continue
            cand = by_q[nq][0]
            if cand["is_numeric"] == want_num:
                seen_q.add(nq)
                selected.append(cand)
        if len(selected) >= n_eval:
            break

    if len(selected) < n_eval:
        for nq, lst in by_q.items():
            if len(selected) >= n_eval:
                break
            if nq in seen_q:
                continue
            seen_q.add(nq)
            selected.append(lst[0])

    for rec in selected:
        rec["image"] = Image.open(io.BytesIO(rec.pop("img_bytes"))).convert("RGB")
    return selected[:n_eval]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-dir", default="outputs/v4_scale")
    ap.add_argument("--parquet", default="data/chartqa/test.parquet")
    ap.add_argument("--n-eval", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--pilot-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    v4 = Path(args.v4_dir)
    p2 = v4 / "phase2"
    out_dir = v4 / "icml_m2"
    out_dir.mkdir(parents=True, exist_ok=True)

    n_target = 5 if args.pilot_only else args.n_eval
    items = load_heldout_chartqa_items(Path(args.parquet), v4 / "splits.json", n_eval=n_target)
    print(
        f"[ICML M2] Loaded {len(items)} real ChartQA images "
        f"(numeric={sum(x['is_numeric'] for x in items)})",
        flush=True,
    )

    prompts = [
        (
            f"Question: {it['query']}\n"
            "Answer with the exact value from the chart in the first line, "
            "then write a 75-word explanation of the chart trend."
        )
        for it in items
    ]
    images = [it["image"] for it in items]

    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)
    vocab_size = adapter.vocab_size
    device = adapter.device

    frz = _load_json(p2 / "funi_frozen_v4.json")
    funi_mask_cpu = torch.zeros(vocab_size, dtype=torch.bool)
    funi_mask_cpu[torch.tensor(frz["funi_green_indices"], dtype=torch.long)] = True
    funi_mask_gpu = funi_mask_cpu.to(device)

    uni_mask_cpu = build_global_unigram_mask(vocab_size, gamma=0.5, seed=202406)
    uni_mask_gpu = uni_mask_cpu.to(device)

    num_mask_gpu = build_numeric_token_mask(adapter.tokenizer, vocab_size).to(device)
    km = DualLayerKeyManager(master_key=b"cm-ltw-v4-master-key")
    inj_kgw = TextWatermarkInjector(km, gamma=0.25, delta=4.5)

    t_emb = time.time()
    img_embeds_cpu = adapter.encode_mmu_image_embeds(images, batch_size=16)
    print(f"[ICML M2] Encoded {len(images)} MMU image embeddings in {time.time()-t_emb:.1f}s", flush=True)

    arms = [
        ("no_wm", dict(mode="no_wm")),
        ("kgw_d45", dict(mode="kgw", text_injector=inj_kgw, delta=4.5)),
        ("unigram_d45", dict(mode="unigram", green_mask_gpu=uni_mask_gpu, delta=4.5, skip_numeric=False)),
        ("funi_d45_no_skip", dict(mode="funi", green_mask_gpu=funi_mask_gpu, num_mask_gpu=num_mask_gpu, delta=4.5, skip_numeric=False)),
        ("funi_d45_skip_num", dict(mode="funi", green_mask_gpu=funi_mask_gpu, num_mask_gpu=num_mask_gpu, delta=4.5, skip_numeric=True)),
    ]

    tau = 2.7119
    results = {}
    samples_log = {}
    for arm_name, kw in arms:
        ta = time.time()
        preds: list[tuple[str, list[int]]] = []
        for s in range(0, len(items), args.batch_size):
            e = min(len(items), s + args.batch_size)
            preds.extend(
                adapter.answer_chartqa_batch(
                    img_embeds_cpu[s:e],
                    prompts[s:e],
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=0.95,
                    **kw,
                )
            )
        accs = np.asarray([_eval_chartqa_item(txt, it["gt_str"], it["gt_val"]) for (txt, _), it in zip(preds, items)], dtype=np.float64)
        num_idx = [i for i, it in enumerate(items) if it["is_numeric"]]
        num_accs = accs[num_idx] if num_idx else accs

        zs = []
        for _, ids in preds:
            if arm_name == "kgw_d45":
                zs.append(compute_text_z_score(ids, km, vocab_size, gamma=0.25))
            elif arm_name == "unigram_d45":
                zs.append(score_global_unigram(ids, uni_mask_cpu))
            else:
                zs.append(score_unigram(ids, funi_mask_cpu))
        zs_arr = np.asarray(zs, dtype=np.float64)
        hits = (zs_arr > tau).astype(np.float64)
        lens = np.asarray([len(ids) for _, ids in preds], dtype=np.float64)

        results[arm_name] = {
            "n": len(items),
            "n_numeric": len(num_idx),
            "overall_acc": round(float(accs.mean()), 4),
            "overall_acc_ci95": _bootstrap_ci(accs),
            "numeric_acc": round(float(num_accs.mean()), 4),
            "numeric_acc_ci95": _bootstrap_ci(num_accs),
            "mean_z_text": round(float(zs_arr.mean()), 3),
            "clean_tpr_at_2.7119": round(float(hits.mean()), 4),
            "mean_tokens": round(float(lens.mean()), 2),
            "elapsed_s": round(time.time() - ta, 1),
        }
        samples_log[arm_name] = [
            {"id": it["id"], "query": it["query"], "gt": it["gt_str"], "pred": txt, "acc": float(accs[j]), "z": round(float(zs_arr[j]), 2)}
            for j, ((txt, _), it) in enumerate(zip(preds[:5], items[:5]))
        ]
        print(f"  [{arm_name:18s}] overall_acc={results[arm_name]['overall_acc']:.4f} numeric_acc={results[arm_name]['numeric_acc']:.4f} TPR={results[arm_name]['clean_tpr_at_2.7119']:.4f} ({results[arm_name]['elapsed_s']}s)", flush=True)

    if args.pilot_only:
        for k in ("no_wm", "funi_d45_skip_num"):
            print(f"\n--- Pilot {k} ---")
            for r in samples_log[k]:
                print(r)
        return

    summary = {
        "n_eval": len(items),
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "results": results,
        "pilot_samples": samples_log,
        "total_elapsed_s": round(time.time() - t0, 1),
    }
    _dump_json(out_dir / "icml_m2_showo2_chartqa_vqa_summary.json", summary)
    _dump_json(Path("docs/results/icml_m2_showo2_chartqa_vqa_summary.json"), summary)
    print(f"[ICML M2 DONE] in {summary['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
