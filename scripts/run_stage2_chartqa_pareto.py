import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch

from cmltw.backbones.janus_adapter import JanusProAdapter
from cmltw.detection import compute_text_z_score
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector

# Reuse clean batched ChartQA utilities
from run_chartqa_7b_clean import (
    chartqa_relaxed_accuracy,
    generate_chartqa_batch,
    load_chartqa_numeric_subset,
    train_budget_free_mgda,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="ChartQA-200 Budget-Free Pareto Sweep on Janus-Pro-7B (4-bit)")
    parser.add_argument("--parquet", type=str, default="data/chartqa/test.parquet")
    parser.add_argument("--n-train", type=int, default=60)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--deltas", type=float, nargs="+", default=[3.5, 4.5, 5.5])
    parser.add_argument("--out-dir", type=str, default="outputs/stage2_chartqa_pareto")
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_items, test_items = load_chartqa_numeric_subset(Path(args.parquet), args.n_train, args.n_test)
    print(f"[ChartQA-200] train={len(train_items)}, test={len(test_items)}, deltas={args.deltas}", flush=True)

    adapter = JanusProAdapter(model_path="deepseek-ai/Janus-Pro-7B")
    adapter.load(eager_attention=True, load_in_4bit=True)

    km = DualLayerKeyManager(master_key=b"cm-ltw-stage2-chartqa-200")

    # 1. Batched cache extraction on 60 training charts
    t0 = time.time()
    cache_runs = []
    for s in range(0, len(train_items), args.batch_size):
        chunk = train_items[s : s + args.batch_size]
        cache_runs.extend(generate_chartqa_batch(adapter, chunk, km, max_new_tokens=72, mode="cache"))
        torch.cuda.empty_cache()

    num_a, non_num_a = [], []
    for r in cache_runs:
        for av, isn in zip(r["v2t_attn"], r["is_num"]):
            (num_a if isn else non_num_a).append(av)
    print(
        f"[Cache] {len(train_items)} charts in {time.time() - t0:.1f}s | "
        f"Numeric A_t2v={np.mean(num_a):.4f} vs Non-num A_t2v={np.mean(non_num_a):.4f}",
        flush=True,
    )

    # 2. Evaluate no_wm once (oracle upper bound + H0 FPR check)
    t_no = time.time()
    no_runs = []
    for s in range(0, len(test_items), args.batch_size):
        no_runs.extend(generate_chartqa_batch(adapter, test_items[s : s + args.batch_size], km, max_new_tokens=72, mode="no_wm"))
        torch.cuda.empty_cache()
    no_accs = [chartqa_relaxed_accuracy(r["text"], it["gt_val"]) for it, r in zip(test_items, no_runs)]
    no_zs = [compute_text_z_score(r["token_ids"], km, adapter.vocab_size, gamma=0.25) for r in no_runs]
    summary = {
        "n_train": len(train_items),
        "n_test": len(test_items),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "no_wm": {
            "elapsed_s": round(time.time() - t_no, 1),
            "chartqa_relaxed_acc": round(float(np.mean(no_accs)), 4),
            "mean_z_text": round(float(np.mean(no_zs)), 3),
            "empirical_fpr_at_z271": round(float(np.mean([z > 2.712 for z in no_zs])), 4),
        },
        "pareto_sweep": {},
    }
    print(f"[Eval:no_wm] {summary['no_wm']}", flush=True)

    # 3. Sweep delta across static, ltw_entropy_only, and cm_ltw (pure budget-free MGDA)
    for delta in args.deltas:
        d_key = f"delta_{delta:.1f}"
        text_inj = TextWatermarkInjector(km, gamma=0.25, delta=delta)
        sel_ltw, a_min, a_max, diag_ltw = train_budget_free_mgda(cache_runs, adapter.device, use_v2t=False, delta=delta)
        sel_cm, _, _, diag_cm = train_budget_free_mgda(cache_runs, adapter.device, use_v2t=True, delta=delta)

        d_res = {"train_diag": {"ltw_entropy_only": diag_ltw, "cm_ltw": diag_cm}}
        for mode, sel, zero_v2t in [
            ("static", None, True),
            ("ltw_entropy_only", sel_ltw, True),
            ("cm_ltw", sel_cm, False),
        ]:
            t_m = time.time()
            runs = []
            for s in range(0, len(test_items), args.batch_size):
                runs.extend(
                    generate_chartqa_batch(
                        adapter, test_items[s : s + args.batch_size], km, max_new_tokens=72,
                        mode=mode, text_injector=text_inj, selector=sel,
                        a_min=a_min, a_max=a_max, zero_v2t_at_infer=zero_v2t,
                    )
                )
                torch.cuda.empty_cache()

            accs = [chartqa_relaxed_accuracy(r["text"], it["gt_val"]) for it, r in zip(test_items, runs)]
            zs = [compute_text_z_score(r["token_ids"], km, adapter.vocab_size, gamma=0.25) for r in runs]
            ps = [pv for r in runs for pv in r["p_t"]]
            p_nums = [pv for r in runs for pv, isn in zip(r["p_t"], r["is_num"]) if isn]
            p_non = [pv for r in runs for pv, isn in zip(r["p_t"], r["is_num"]) if not isn]

            d_res[mode] = {
                "elapsed_s": round(time.time() - t_m, 1),
                "chartqa_relaxed_acc": round(float(np.mean(accs)), 4),
                "mean_z_text": round(float(np.mean(zs)), 3),
                "tpr_at_z271": round(float(np.mean([z > 2.712 for z in zs])), 4),
                "mean_p_t": round(float(np.mean(ps)), 3) if ps else 0.0,
                "p_t_numeric": round(float(np.mean(p_nums)), 3) if p_nums else 0.0,
                "p_t_non_numeric": round(float(np.mean(p_non)), 3) if p_non else 0.0,
            }
            print(f"[Eval:{d_key}:{mode}] {d_res[mode]}", flush=True)

        summary["pareto_sweep"][d_key] = d_res
        # Incremental save after each delta
        (out_dir / "pareto_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Stage 2 ChartQA-200 Pareto Summary Saved ===", flush=True)


if __name__ == "__main__":
    main()
