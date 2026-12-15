"""Stage A: Zero-image-generation N=600 diagnostics on outputs/unified_v3_600:
  1. E6a: Equal-length text comparison (L = 64, 128, 192 tokens)
  2. E6b: 50-seed FPR stability (unstratified Unigram vs Freq-Unigram on no_wm)
  3. E3a: Cross-modal binding & splicing deep diagnostics:
          - Decoupled z_bind AUROC, TPR@1%FPR, Precision/Recall/F1 on clean & jpeg50
          - BoW 3-gram SimHash vs CLIP-Text 512-d SimHash under rew1, rew2,
            hard same-topic mismatch, random mismatch, and numeric tampering
  4. E4a: Sync vs No-Sync image-only TPR under separately calibrated empirical 1% FPR
"""
import json
import re
import time
from pathlib import Path
import sys
_SHOWO2_DIR = str(Path(__file__).resolve().parents[1] / "third_party" / "Show-o" / "Show-o-main" / "show-o2")
if _SHOWO2_DIR not in sys.path:
    sys.path.insert(0, _SHOWO2_DIR)

import numpy as np
import torch
import torch.nn.functional as F
from models.misc import get_text_tokenizer
from transformers import CLIPModel, CLIPProcessor

import math
from cmltw.detection import CalibratedMaxStoufferDetector
from cmltw.eval import compute_auroc_and_tpr_at_fpr
from cmltw.watermark import DualLayerKeyManager
from cmltw.watermark.text_external_baselines import build_global_unigram_mask, score_global_unigram
from cmltw.watermark.text_injector import _green_mask_from_seed
from eval_freq_unigram_long import build_freq_stratified_mask, score_unigram


def kgw_prefix_z_scores(
    seqs: list[list[int]],
    lengths: tuple[int, ...],
    km: DualLayerKeyManager,
    vocab_size: int,
    gamma: float,
    mask_cache: dict[int, torch.Tensor],
) -> dict[int, np.ndarray]:
    """Exact bit-identical KGW Z-scores across multiple prefix lengths using prev_id mask caching."""
    max_L = max(lengths)
    cpu = torch.device("cpu")
    out = {L: np.zeros(len(seqs), dtype=np.float64) for L in lengths}
    for i, s in enumerate(seqs):
        s_max = s[:max_L]
        cum_g = [0]
        g = 0
        for idx in range(1, len(s_max)):
            prev_id = int(s_max[idx - 1])
            cur_id = int(s_max[idx])
            m = mask_cache.get(prev_id)
            if m is None:
                m = _green_mask_from_seed(km.get_text_step_seed(prev_id), vocab_size, gamma, cpu)
                mask_cache[prev_id] = m
            if 0 <= cur_id < vocab_size and bool(m[cur_id].item()):
                g += 1
            cum_g.append(g)
        for L in lengths:
            sub_len = min(len(s_max), L)
            if sub_len < 2:
                out[L][i] = 0.0
            else:
                total = sub_len - 1
                gc_val = cum_g[total]
                out[L][i] = (gc_val - gamma * total) / math.sqrt(total * gamma * (1.0 - gamma) + 1e-8)
    return out


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _dump_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _clip_simhash_sig(emb: np.ndarray, proj: np.ndarray) -> int:
    bits = ((emb @ proj) >= 0.0).astype(np.uint64)
    sig = 0
    for i, bit in enumerate(bits):
        if bit:
            sig |= 1 << i
    return sig


def _tamper_digits(txt: str) -> str:
    return re.sub(r"[0-9]", lambda m: str((int(m.group(0)) + 3) % 10), txt)


def _pr_f1(y_pos_scores: np.ndarray, y_neg_scores: np.ndarray, thresh: float) -> dict:
    """Higher score => positive (spliced)."""
    tp = int((y_pos_scores > thresh).sum())
    fn = int((y_pos_scores <= thresh).sum())
    fp = int((y_neg_scores > thresh).sum())
    tn = int((y_neg_scores <= thresh).sum())
    prec = float(tp / max(tp + fp, 1))
    rec = float(tp / max(tp + fn, 1))
    f1 = float(2.0 * prec * rec / max(prec + rec, 1e-12))
    far = float(fp / max(fp + tn, 1))
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "intact_false_alarm": round(far, 4),
    }


def main():
    t0 = time.time()
    v3_dir = Path("outputs/unified_v3_600")
    texts = _load_json(v3_dir / "texts.json")
    disjoint_ids = _load_json(v3_dir / "calib_400_texts.json")
    n = len(texts["no_wm"])
    assert n == 600, f"Expected 600 samples, got {n}"

    tok, _ = get_text_tokenizer("Qwen/Qwen2.5-1.5B-Instruct", add_showo_tokens=True, return_showo_token_ids=True, llm_name="qwen2_5")
    vocab = len(tok)
    km = DualLayerKeyManager(master_key=b"cm-ltw-unified-v3-key")
    mask_funi = build_freq_stratified_mask(disjoint_ids, vocab, seed=202612)
    assert abs(score_unigram(texts["funi_d45"][0]["txt_ids"], mask_funi) - texts["funi_d45"][0]["z_t"]["clean"]) < 1e-6
    det = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")
    th = det.threshold

    dom_masks = {
        "all": np.ones(n, dtype=bool),
        "coco_nat": np.arange(n) < 300,
        "chartqa_sci": np.arange(n) >= 300,
    }

    # Pre-encode rew1 and rew2 once across all 3 text kinds
    encoded = {}
    for kind in ("no_wm", "kgw_ltw", "funi_d45"):
        encoded[kind] = {
            "clean": [x["txt_ids"] for x in texts[kind]],
            "rew1": [tok.encode(x["rew1_txt"], add_special_tokens=False) for x in texts[kind]],
            "rew2": [tok.encode(x["rew2_txt"], add_special_tokens=False) for x in texts[kind]],
        }

    # =========================================================================
    # 1. E6a: Equal-length text comparison (L = 64, 128, 192)
    # =========================================================================
    t_e6a = time.time()
    lengths = (64, 128, 192)
    e6a = {str(L): {k: {} for k in ("no_wm", "kgw_ltw", "funi_d45")} for L in lengths}
    kgw_cache: dict[int, torch.Tensor] = {}
    for kind in ("no_wm", "kgw_ltw", "funi_d45"):
        for atk in ("clean", "rew1", "rew2"):
            all_seqs = encoded[kind][atk]
            if kind in ("no_wm", "kgw_ltw"):
                kgw_by_L = kgw_prefix_z_scores(all_seqs, lengths, km, vocab, 0.25, kgw_cache)
            for L in lengths:
                seqs = [s[:L] for s in all_seqs]
                mean_len = float(np.mean([len(s) for s in seqs]))
                if kind == "kgw_ltw":
                    zs = kgw_by_L[L]
                else:
                    zs = np.array([score_unigram(s, mask_funi) for s in seqs])
                rec = {
                    "mean_len": round(mean_len, 2),
                    "mean_z": round(float(zs.mean()), 3),
                    "tpr": {dn: round(float((zs[mk] > th).mean()), 4) for dn, mk in dom_masks.items()},
                }
                if kind == "no_wm":
                    zs_kgw = kgw_by_L[L]
                    rec["kgw_null_tpr"] = round(float((zs_kgw > th).mean()), 4)
                    rec["kgw_null_mean_z"] = round(float(zs_kgw.mean()), 3)
                e6a[str(L)][kind][atk] = rec
    kgw_cache.clear()
    print(f"[StageA] E6a done in {time.time()-t_e6a:.1f}s", flush=True)

    # =========================================================================
    # 2. E6b: 50-seed green-list FPR stability on N=600 no_wm
    # =========================================================================
    t_e6b = time.time()
    e6b = {"unigram_50seeds": {}, "freq_unigram_50seeds": {}}
    nowm_clean = encoded["no_wm"]["clean"]
    nowm_rew1 = encoded["no_wm"]["rew1"]

    for label, seed_base, builder in [
        ("unigram_50seeds", 202401, lambda sd: build_global_unigram_mask(vocab, gamma=0.5, seed=sd)),
        ("freq_unigram_50seeds", 202601, lambda sd: build_freq_stratified_mask(disjoint_ids, vocab, seed=sd)),
    ]:
        fprs_clean, fprs_rew1, means_clean, means_rew1 = [], [], [], []
        for off in range(50):
            m = builder(seed_base + off)
            zc = np.array([score_global_unigram(s, m) for s in nowm_clean])
            zr = np.array([score_global_unigram(s, m) for s in nowm_rew1])
            fprs_clean.append(float((zc > th).mean()))
            fprs_rew1.append(float((zr > th).mean()))
            means_clean.append(float(zc.mean()))
            means_rew1.append(float(zr.mean()))
        for split_name, arr_f, arr_m in [("clean", fprs_clean, means_clean), ("rew1", fprs_rew1, means_rew1)]:
            fa = np.asarray(arr_f, dtype=np.float64)
            ma = np.asarray(arr_m, dtype=np.float64)
            e6b[label][split_name] = {
                "mean_fpr": round(float(fa.mean()), 4),
                "std_fpr": round(float(fa.std()), 4),
                "median_fpr": round(float(np.median(fa)), 4),
                "min_fpr": round(float(fa.min()), 4),
                "max_fpr": round(float(fa.max()), 4),
                "p95_fpr": round(float(np.quantile(fa, 0.95)), 4),
                "frac_le_1pct": round(float((fa <= 0.01).mean()), 4),
                "null_mean_z_range": [round(float(ma.min()), 3), round(float(ma.max()), 3)],
            }
    print(f"[StageA] E6b done in {time.time()-t_e6b:.1f}s", flush=True)

    # =========================================================================
    # 3. E3a: Cross-modal binding & splicing deep diagnostics
    # =========================================================================
    t_e3a = time.time()
    e3a = {"decoupled_zb_eval": {}, "simhash_comparison": {}}

    for atk in ("clean", "jpeg50"):
        recs = _load_json(v3_dir / "zv" / f"funi_plus_adap_l1f70__{atk}.json")
        zb_intact = np.array([float(r["zb"]) for r in recs])
        zb_spliced = np.array([float(r["zb_spliced"]) for r in recs])
        # Higher (-zb) => spliced positive class
        auroc, tpr_1pct, tau_emp = compute_auroc_and_tpr_at_fpr(-zb_spliced, -zb_intact, target_fpr=0.01)
        e3a["decoupled_zb_eval"][atk] = {
            "zb_intact_mean": round(float(zb_intact.mean()), 3),
            "zb_spliced_mean": round(float(zb_spliced.mean()), 3),
            "auroc": round(auroc, 4),
            "tpr_at_1pct_far": round(tpr_1pct, 4),
            "emp_1pct_zb_thresh": round(float(-tau_emp), 3),
            "at_fixed_1.645": _pr_f1(-zb_spliced, -zb_intact, -1.645),
            "at_emp_1pct_thresh": _pr_f1(-zb_spliced, -zb_intact, tau_emp),
        }

    # SimHash comparison: BoW 3-gram vs CLIP-Text 512-d
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(device).eval()
    clip_p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)

    def _clip_embs(str_list: list[str]) -> np.ndarray:
        outs = []
        for s in range(0, len(str_list), 64):
            inp = clip_p(text=str_list[s : s + 64], padding=True, truncation=True, return_tensors="pt").to(device)
            with torch.no_grad():
                outs.append(F.normalize(clip_m.get_text_features(**inp).float(), dim=-1).cpu().numpy())
        return np.concatenate(outs, axis=0)

    txt_orig = [x["txt"] for x in texts["funi_d45"]]
    txt_rew1 = [x["rew1_txt"] for x in texts["funi_d45"]]
    txt_rew2 = [x["rew2_txt"] for x in texts["funi_d45"]]
    txt_num = [_tamper_digits(s) for s in txt_orig]
    has_digit = np.array([bool(re.search(r"[0-9]", s)) for s in txt_orig])

    emb_orig = _clip_embs(txt_orig)
    emb_rew1 = _clip_embs(txt_rew1)
    emb_rew2 = _clip_embs(txt_rew2)
    emb_num = _clip_embs(txt_num)
    del clip_m, clip_p
    torch.cuda.empty_cache()

    # Hard same-topic mismatch inside each domain (COCO [0:300], ChartQA [300:600])
    sim_mat = emb_orig @ emb_orig.T
    hard_idx = np.zeros(n, dtype=int)
    for i in range(n):
        lo, hi = (0, 300) if i < 300 else (300, 600)
        row = sim_mat[i, lo:hi].copy()
        row[i - lo] = -2.0
        hard_idx[i] = lo + int(np.argmax(row))
    hard_cos = [float(sim_mat[i, hard_idx[i]]) for i in range(n)]
    rand_idx = np.array([(i + 37) % n for i in range(n)])
    rand_cos = [float(sim_mat[i, rand_idx[i]]) for i in range(n)]

    rng_clip = np.random.default_rng(202699)
    clip_proj = rng_clip.standard_normal((emb_orig.shape[1], 32), dtype=np.float32)

    bow_sigs = {
        "orig": [km.compute_text_lsh(s) for s in txt_orig],
        "rew1": [km.compute_text_lsh(s) for s in txt_rew1],
        "rew2": [km.compute_text_lsh(s) for s in txt_rew2],
        "num": [km.compute_text_lsh(s) for s in txt_num],
    }
    clip_sigs = {
        "orig": [_clip_simhash_sig(emb_orig[i], clip_proj) for i in range(n)],
        "rew1": [_clip_simhash_sig(emb_rew1[i], clip_proj) for i in range(n)],
        "rew2": [_clip_simhash_sig(emb_rew2[i], clip_proj) for i in range(n)],
        "num": [_clip_simhash_sig(emb_num[i], clip_proj) for i in range(n)],
    }

    for enc_name, sigs in [("bow_3gram_simhash", bow_sigs), ("clip_text_simhash", clip_sigs)]:
        s_rew1 = np.array([km.lsh_hamming_similarity(sigs["orig"][i], sigs["rew1"][i]) for i in range(n)])
        s_rew2 = np.array([km.lsh_hamming_similarity(sigs["orig"][i], sigs["rew2"][i]) for i in range(n)])
        s_hard = np.array([km.lsh_hamming_similarity(sigs["orig"][i], sigs["orig"][hard_idx[i]]) for i in range(n)])
        s_rand = np.array([km.lsh_hamming_similarity(sigs["orig"][i], sigs["orig"][rand_idx[i]]) for i in range(n)])
        d_idx = np.where(has_digit)[0]
        s_num = np.array([km.lsh_hamming_similarity(sigs["orig"][i], sigs["num"][i]) for i in d_idx])

        auroc_rew1_vs_hard, tpr1_hard, _ = compute_auroc_and_tpr_at_fpr(s_rew1, s_hard, target_fpr=0.05)
        auroc_rew1_vs_rand, tpr1_rand, _ = compute_auroc_and_tpr_at_fpr(s_rew1, s_rand, target_fpr=0.05)
        auroc_orig_vs_hard, _, _ = compute_auroc_and_tpr_at_fpr(np.ones(n), s_hard, target_fpr=0.05)

        e3a["simhash_comparison"][enc_name] = {
            "mean_clip_cos_hard": round(float(np.mean(hard_cos)), 4),
            "mean_clip_cos_rand": round(float(np.mean(rand_cos)), 4),
            "rew1": {
                "exact_32bit_match": round(float((s_rew1 == 1.0).mean()), 4),
                "mean_hamming_sim": round(float(s_rew1.mean()), 4),
                "std_hamming_sim": round(float(s_rew1.std()), 4),
            },
            "rew2": {
                "exact_32bit_match": round(float((s_rew2 == 1.0).mean()), 4),
                "mean_hamming_sim": round(float(s_rew2.mean()), 4),
                "std_hamming_sim": round(float(s_rew2.std()), 4),
            },
            "hard_same_topic": {
                "exact_32bit_match": round(float((s_hard == 1.0).mean()), 4),
                "mean_hamming_sim": round(float(s_hard.mean()), 4),
                "std_hamming_sim": round(float(s_hard.std()), 4),
            },
            "rand_mismatch": {
                "exact_32bit_match": round(float((s_rand == 1.0).mean()), 4),
                "mean_hamming_sim": round(float(s_rand.mean()), 4),
                "std_hamming_sim": round(float(s_rand.std()), 4),
            },
            "num_tampered": {
                "n_with_digits": int(len(d_idx)),
                "exact_32bit_match": round(float((s_num == 1.0).mean()), 4),
                "mean_hamming_sim": round(float(s_num.mean()), 4),
            },
            "bit_auroc_rew1_vs_hard": round(auroc_rew1_vs_hard, 4),
            "bit_tpr5_rew1_vs_hard": round(tpr1_hard, 4),
            "bit_auroc_rew1_vs_rand": round(auroc_rew1_vs_rand, 4),
            "bit_tpr5_rew1_vs_rand": round(tpr1_rand, 4),
            "bit_auroc_orig_vs_hard": round(auroc_orig_vs_hard, 4),
        }
    print(f"[StageA] E3a done in {time.time()-t_e3a:.1f}s", flush=True)

    # =========================================================================
    # 4. E4a: Sync vs No-Sync under separately calibrated empirical 1% FPR
    # =========================================================================
    t_e4a = time.time()
    e4a = {}
    for atk in ("crop75", "crop50", "crop30", "crop50_jpeg50"):
        nowm_r = _load_json(v3_dir / "zv" / f"no_wm__{atk}.json")
        raw_nowm = np.array([float(r["zv"]) for r in nowm_r])
        syn_nowm = np.array([float(r["zv_equiv"]) for r in nowm_r])
        th_raw_emp = float(np.quantile(raw_nowm, 0.99))
        th_syn_emp = float(np.quantile(syn_nowm, 0.99))
        e4a[atk] = {
            "no_wm_fpr_at_2.7119": {
                "no_sync": round(float((raw_nowm > th).mean()), 4),
                "sync": round(float((syn_nowm > th).mean()), 4),
            },
            "emp_1pct_thresh": {
                "no_sync": round(th_raw_emp, 4),
                "sync": round(th_syn_emp, 4),
            },
            "systems": {},
        }
        for sys_name in ("funi_plus_fixed", "funi_plus_adap_l1f70"):
            sr = _load_json(v3_dir / "zv" / f"{sys_name}__{atk}.json")
            raw_s = np.array([float(r["zv"]) for r in sr])
            syn_s = np.array([float(r["zv_equiv"]) for r in sr])
            e4a[atk]["systems"][sys_name] = {
                "at_2.7119": {
                    "no_sync": round(float((raw_s > th).mean()), 4),
                    "sync": round(float((syn_s > th).mean()), 4),
                },
                "at_iso_emp_1pct": {
                    "no_sync": round(float((raw_s > th_raw_emp).mean()), 4),
                    "sync": round(float((syn_s > th_syn_emp).mean()), 4),
                },
            }
    print(f"[StageA] E4a done in {time.time()-t_e4a:.1f}s", flush=True)

    summary = {
        "n": n,
        "sidak_threshold": round(th, 4),
        "elapsed_s": round(time.time() - t0, 1),
        "e6a_equal_length": e6a,
        "e6b_50seed_fpr": e6b,
        "e3a_binding_diagnostics": e3a,
        "e4a_iso_fpr_sync": e4a,
    }
    _dump_json(v3_dir / "stage_a_diagnostics_summary.json", summary)
    _dump_json(Path("docs/results/stage_a_diagnostics_summary.json"), summary)
    print(f"[StageA] ALL DONE in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
