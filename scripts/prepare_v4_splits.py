"""Prepare strictly disjoint large-scale v4 splits under outputs/v4_scale/splits.json.

Splits (zero overlap on raw COCO captions or ChartQA queries):
  - train        : 1,600 (800 COCO + 800 ChartQA)
  - val_cal      :   500 (250 COCO + 250 ChartQA)  -- Freq-Unigram calib + ref_var + rho_bind thresholds
  - test         : 1,200 (600 COCO + 600 ChartQA)  -- Untouched held-out formal benchmark
  - text_fpr_neg : 5,000 (4,500 COCO + 500 ChartQA) -- Low-FPR (1% and 0.1%) null evaluation
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _format_coco(idx: int, cap: str) -> dict:
    return {
        "sample_id": f"coco_{idx:05d}",
        "domain": "coco_nat",
        "raw_key": cap,
        "text_prompt": f"Write a vivid 170-word encyclopedia description of the scene: {cap}.",
        "image_prompt": cap,
        "max_new_tokens": 220,
    }


def _format_chartqa(idx: int, q: str) -> dict:
    return {
        "sample_id": f"cqa_{idx:04d}",
        "domain": "chartqa_sci",
        "raw_key": q,
        "text_prompt": (
            f"Chart analysis question: {q} Give a detailed 160-word analytical explanation "
            "of what the chart measures and how to interpret it."
        ),
        "image_prompt": f"A clean scientific chart on white background illustrating: {q}",
        "max_new_tokens": 220,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="outputs/v4_scale")
    ap.add_argument("--seed", type=int, default=20260415)
    ap.add_argument("--coco-parquet", default="data/coco/mscoco.parquet")
    ap.add_argument("--chartqa-parquet", default="data/chartqa/test.parquet")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate raw prompts deterministically
    coco_df = pd.read_parquet(args.coco_parquet, columns=["TEXT"])
    seen_coco: set[str] = set()
    coco_unique: list[str] = []
    for raw in coco_df["TEXT"].tolist():
        s = " ".join(str(raw).strip().split())
        if len(s) >= 15 and s not in seen_coco:
            seen_coco.add(s)
            coco_unique.append(s)
        if len(coco_unique) >= 20_000:
            break

    cqa_df = pd.read_parquet(args.chartqa_parquet, columns=["query"])
    seen_cqa: set[str] = set()
    cqa_unique: list[str] = []
    for raw in cqa_df["query"].tolist():
        s = " ".join(str(raw).strip().split())
        if len(s) >= 15 and s not in seen_cqa:
            seen_cqa.add(s)
            cqa_unique.append(s)

    rng = np.random.default_rng(args.seed)
    coco_perm = rng.permutation(len(coco_unique))
    cqa_perm = rng.permutation(len(cqa_unique))

    coco_shuf = [coco_unique[i] for i in coco_perm]
    cqa_shuf = [cqa_unique[i] for i in cqa_perm]

    # Required counts
    n_train_c, n_val_c, n_test_c, n_fpr_c = 800, 250, 600, 4500
    n_train_q, n_val_q, n_test_q, n_fpr_q = 800, 250, 600, 500
    assert len(coco_shuf) >= n_train_c + n_val_c + n_test_c + n_fpr_c
    assert len(cqa_shuf) >= n_train_q + n_val_q + n_test_q + n_fpr_q

    def _slice(arr: list[str], counts: tuple[int, ...]) -> list[list[str]]:
        out = []
        cur = 0
        for c in counts:
            out.append(arr[cur : cur + c])
            cur += c
        return out

    c_splits = _slice(coco_shuf, (n_train_c, n_val_c, n_test_c, n_fpr_c))
    q_splits = _slice(cqa_shuf, (n_train_q, n_val_q, n_test_q, n_fpr_q))

    names = ["train", "val_cal", "test", "text_fpr_neg"]
    splits: dict[str, list[dict]] = {}
    for s_idx, name in enumerate(names):
        items = [_format_coco(i, s) for i, s in enumerate(c_splits[s_idx])] + [
            _format_chartqa(i, s) for i, s in enumerate(q_splits[s_idx])
        ]
        splits[name] = items

    # Verify strict zero-overlap across all 4 splits
    for i in range(len(names)):
        keys_i = {it["raw_key"] for it in splits[names[i]]}
        for j in range(i + 1, len(names)):
            keys_j = {it["raw_key"] for it in splits[names[j]]}
            overlap = keys_i & keys_j
            assert not overlap, f"Overlap between {names[i]} and {names[j]}: {len(overlap)}"

    payload = {
        "seed": args.seed,
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": splits,
    }
    out_path = out_dir / "splits.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved strictly disjoint splits to {out_path}: {payload['counts']}", flush=True)


if __name__ == "__main__":
    main()
