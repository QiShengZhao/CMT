"""Refined frequency-stratified Unigram text watermark:
1. Uses 400 disjoint Show-o2 no_wm texts (indices 200..599 from stage_d2_large600/texts_no_wm.json)
   to stabilize token frequency pairing across the Show-o2 output distribution.
2. Verifies strict out-of-sample FPR on 176 held-out no_wm texts (clean & rew1) from attack_sweep.
3. Tests max_new_tokens=220 with delta=4.5 and 5.0 on N=24 (12 COCO + 12 ChartQA).
"""
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from cmltw.attacks import QwenParaphraser
from cmltw.backbones.showo2_adapter import ShowO2Adapter
from cmltw.watermark import DualLayerKeyManager
from eval_freq_unigram_long import (
    build_freq_stratified_mask,
    build_numeric_token_mask,
    generate_freq_unigram,
    score_unigram,
)
from run_chartqa_7b_clean import chartqa_relaxed_accuracy
from run_stage_d1_large200 import build_public_200_suite


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    base_dir = Path("outputs/attack_sweep")
    out = Path("outputs/freq_unigram_v2_24")
    out.mkdir(parents=True, exist_ok=True)

    suite_all = build_public_200_suite(coco_json=Path("data/coco/captions_500.json"), n_coco=100, n_chartqa=100)
    texts_all = json.loads((base_dir / "texts.json").read_text(encoding="utf-8"))
    d2_texts = json.loads(Path("outputs/stage_d2_large600/texts_no_wm.json").read_text(encoding="utf-8"))

    idxs = list(range(0, 12)) + list(range(100, 112))
    idx_set = set(idxs)
    heldout_176 = [texts_all["no_wm"][i] for i in range(len(suite_all)) if i not in idx_set]

    suite = []
    for i in idxs:
        it = dict(suite_all[i])
        it["max_new_tokens"] = 220
        if it["domain"] == "chartqa_sci":
            it["text_prompt"] = it["text_prompt"].replace(
                "give a concise 25-word factual takeaway", "give a detailed 160-word analytical explanation"
            )
        else:
            it["text_prompt"] = it["text_prompt"].replace("80-word", "170-word")
        suite.append(it)

    adapter = ShowO2Adapter(num_inference_steps=20)
    adapter.load(eager_attention=False)
    tok, vocab = adapter.tokenizer, adapter.vocab_size
    th = 2.7119

    # Disjoint corpus: stage_d2_large600 has 300 COCO + 300 ChartQA. Skip first 100 COCO and first 100 ChartQA
    # to avoid overlap with attack_sweep's 0..99 COCO and 0..99 ChartQA!
    disjoint_400 = d2_texts[100:300] + d2_texts[400:600]
    disjoint_ids = [tok.encode(x["txt"], add_special_tokens=False) for x in disjoint_400]
    mask_cpu = build_freq_stratified_mask(disjoint_ids, vocab, seed=202612)
    num_mask_cpu = build_numeric_token_mask(tok, vocab)

    zc_176 = [score_unigram(x["txt_ids"], mask_cpu) for x in heldout_176]
    zr_176 = [score_unigram(tok.encode(x["rew1_txt"], add_special_tokens=False), mask_cpu) for x in heldout_176]
    null_stats = {
        "clean_mean": round(float(np.mean(zc_176)), 3),
        "clean_std": round(float(np.std(zc_176)), 3),
        "clean_fpr": round(float(np.mean(np.array(zc_176) > th)), 4),
        "rew1_mean": round(float(np.mean(zr_176)), 3),
        "rew1_std": round(float(np.std(zr_176)), 3),
        "rew1_fpr": round(float(np.mean(np.array(zr_176) > th)), 4),
    }
    print(f"[Null-176 disjoint400] {null_stats}", flush=True)

    mask_gpu = mask_cpu.to(adapter.device)
    num_gpu = num_mask_cpu.to(adapter.device)
    sys_data = {}

    # no_wm baseline at 220 tokens
    no_wm_lst = []
    for it in suite:
        txt, ids, _, _ = adapter.generate_text_with_stats(prompt=it["text_prompt"], max_new_tokens=220, mode="no_wm")
        no_wm_lst.append({"txt": txt, "ids": ids, "pt": 0.0, "gt_val": it["gt_val"], "domain": it["domain"]})
    sys_data["no_wm_220"] = no_wm_lst

    for name, delta in [("funi_d45_220", 4.5), ("funi_d50_220", 5.0)]:
        lst = []
        for it in suite:
            txt, ids, pt = generate_freq_unigram(adapter, it["text_prompt"], 220, mask_gpu, num_gpu, delta=delta, skip_numeric=True)
            lst.append({"txt": txt, "ids": ids, "pt": pt, "gt_val": it["gt_val"], "domain": it["domain"]})
        sys_data[name] = lst

    del adapter
    gc.collect()
    torch.cuda.empty_cache()

    para = QwenParaphraser()
    para.load()
    for name, lst in sys_data.items():
        r1 = para.paraphrase_batch([x["txt"] for x in lst], batch_size=16, max_new_tokens=240)
        r2 = para.paraphrase_batch(r1, batch_size=16, max_new_tokens=240)
        for x, a, b in zip(lst, r1, r2):
            x["rew1"], x["rew2"] = a, b
    para.unload()

    summary = {"null_176": null_stats, "systems": {}}
    for name, lst in sys_data.items():
        rows = []
        for x in lst:
            ids = x["ids"]
            r1_ids = tok.encode(x["rew1"], add_special_tokens=False)
            r2_ids = tok.encode(x["rew2"], add_special_tokens=False)
            t50_ids = ids[: max(4, len(ids) // 2)]
            zc, z1, z2, zt = [score_unigram(s, mask_cpu) for s in (ids, r1_ids, r2_ids, t50_ids)]
            acc = chartqa_relaxed_accuracy(x["txt"], x["gt_val"]) if x["gt_val"] is not None else None
            rows.append({"dom": x["domain"], "len": len(ids), "len_r1": len(r1_ids), "pt": x["pt"], "zc": zc, "z1": z1, "z2": z2, "zt": zt, "acc": acc})
        coco = [r for r in rows if r["dom"] == "coco_nat"]
        chrt = [r for r in rows if r["dom"] == "chartqa_sci"]
        summary["systems"][name] = {
            "num_acc": round(float(np.mean([r["acc"] for r in chrt])), 4),
            "mean_len": round(float(np.mean([r["len"] for r in rows])), 1),
            "mean_len_r1": round(float(np.mean([r["len_r1"] for r in rows])), 1),
            "pt": round(float(np.mean([r["pt"] for r in rows])), 3),
            "all": {k: round(float(np.mean([r[k] > th for r in rows])), 4) for k in ("zc", "z1", "z2", "zt")},
            "coco": {k: round(float(np.mean([r[k] > th for r in coco])), 4) for k in ("zc", "z1", "z2", "zt")},
            "chart": {k: round(float(np.mean([r[k] > th for r in chrt])), 4) for k in ("zc", "z1", "z2", "zt")},
            "mean_z": {k: round(float(np.mean([r[k] for r in rows])), 2) for k in ("zc", "z1", "z2", "zt")},
        }
        print(f"[{name:12s}] len={summary['systems'][name]['mean_len']}->{summary['systems'][name]['mean_len_r1']} "
              f"Acc={summary['systems'][name]['num_acc']:.3f} | ALL={summary['systems'][name]['all']} | "
              f"COCO={summary['systems'][name]['coco']} | CHART={summary['systems'][name]['chart']}", flush=True)

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[FreqUniV2] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
