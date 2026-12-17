"""Train and validate v4 long-context ContrastiveBitBinder on frozen Show-o2 hidden states.

Trains two variants on Train=1,600 (mined same-domain hard negatives + paraphrased positives):
  - B1 (pure64): ContrastiveBitBinder -> 64 semantic bits
  - B2 (hybrid48_16): ContrastiveBitBinder -> 48 semantic bits + 16 deterministic numeric/entity SimHash bits
Evaluates both on disjoint Val=500 against 77-token CLIP-Text SimHash baseline across:
  orig_vs_rand, orig_vs_hard, rew1_vs_rand, rew1_vs_hard, and orig_vs_num_tampered.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

from cmltw.eval import compute_auroc_and_tpr_at_fpr
from cmltw.watermark.contrastive_binder import (
    ContrastiveBitBinder,
    lexical_numeric_simhash_bits,
)


def _load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _mine_same_domain_hard_neg(embs: np.ndarray, domains: list[str], top_k: int = 5) -> np.ndarray:
    """For each index i, return indices of top_k most similar same-domain items j != i."""
    n = embs.shape[0]
    sim = embs @ embs.T
    out = np.zeros((n, top_k), dtype=np.int64)
    for i in range(n):
        row = sim[i].copy()
        for j in range(n):
            if j == i or domains[j] != domains[i]:
                row[j] = -1e9
        out[i] = np.argsort(-row)[:top_k]
    return out


def _build_swap_indices(embs: np.ndarray, domains: list[str], seed: int = 100) -> tuple[np.ndarray, np.ndarray]:
    n = embs.shape[0]
    rng = np.random.default_rng(seed)
    rand_idx = np.zeros(n, dtype=np.int64)
    for i in range(n):
        cands = [j for j in range(n) if j != i]
        rand_idx[i] = int(rng.choice(cands))
    hard_idx = _mine_same_domain_hard_neg(embs, domains, top_k=1)[:, 0]
    return rand_idx, hard_idx


def _bit_cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(a, b, dim=-1)


def _train_variant(
    name: str,
    out_bits: int,
    tr_orig: torch.Tensor,
    tr_rew1: torch.Tensor,
    tr_drop: torch.Tensor,
    tr_num: torch.Tensor,
    tr_domains: list[str],
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 256,
    lr: float = 4e-4,
) -> tuple[ContrastiveBitBinder, list[dict]]:
    model = ContrastiveBitBinder(input_dim=int(tr_orig.shape[1]), hidden_dim=1024, out_bits=out_bits, dropout=0.1).to(device)
    print(f"\n[Binder {name}] params={model.count_parameters():,}, out_bits={out_bits}", flush=True)

    tr_orig_np = tr_orig.numpy()
    hard_pool = _mine_same_domain_hard_neg(tr_orig_np, tr_domains, top_k=5)

    x_orig = tr_orig.to(device)
    x_rew1 = tr_rew1.to(device)
    x_drop = tr_drop.to(device)
    x_num = tr_num.to(device)
    n = x_orig.shape[0]
    rng = np.random.default_rng(42)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    eye_b = torch.eye(out_bits, device=device)

    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        tau = 1.0 - 0.75 * (float(ep - 1) / float(max(1, epochs - 1)))
        perm = torch.randperm(n)
        losses = []
        for s in range(0, n, batch_size):
            idx_cpu = perm[s : s + batch_size].numpy()
            if len(idx_cpu) < 8:
                continue
            b_sz = len(idx_cpu)
            idx = torch.tensor(idx_cpu, dtype=torch.long, device=device)
            h_choices = [int(hard_pool[i, rng.integers(0, 5)]) for i in idx_cpu]
            r_choices = [int((i + rng.integers(1, n)) % n) for i in idx_cpu]
            idx_h = torch.tensor(h_choices, dtype=torch.long, device=device)
            idx_r = torch.tensor(r_choices, dtype=torch.long, device=device)

            _, b_o = model(x_orig[idx], tau=tau)
            _, b_p1 = model(x_rew1[idx], tau=tau)
            _, b_p2 = model(x_drop[idx], tau=tau)
            _, b_h = model(x_orig[idx_h], tau=tau)
            _, b_r = model(x_orig[idx_r], tau=tau)
            _, b_num = model(x_num[idx], tau=tau)

            loss_pos = 0.5 * (
                F.relu(0.88 - _bit_cos(b_o, b_p1)).mean() + F.relu(0.92 - _bit_cos(b_o, b_p2)).mean()
            )
            # Push both original and paraphrased pairs away from same-domain hard negatives
            loss_hard = 0.5 * (
                F.relu(_bit_cos(b_o, b_h) - 0.12).mean() + F.relu(_bit_cos(b_p1, b_h) - 0.15).mean()
            )
            loss_rand = _bit_cos(b_o, b_r).pow(2).mean()
            loss_num = 0.25 * F.relu(_bit_cos(b_o, b_num) - 0.40).mean()

            cov = (b_o.T @ b_o) / float(b_sz)
            loss_bal = b_o.mean(dim=0).pow(2).mean() + 0.5 * (cov - eye_b).pow(2).mean()

            loss = loss_pos + 1.4 * loss_hard + 0.5 * loss_rand + loss_num + 0.35 * loss_bal
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        if ep in (1, 20, 40, 60, epochs):
            hist.append({"epoch": ep, "loss": round(float(np.mean(losses)), 4), "tau": round(tau, 3)})
            print(f"  [Ep {ep:02d}/{epochs}] tau={tau:.2f} loss={hist[-1]['loss']:.4f}", flush=True)
    return model, hist


def _eval_bits_val500(
    bits_orig: np.ndarray,
    bits_rew1: np.ndarray,
    bits_num: np.ndarray,
    rand_idx: np.ndarray,
    hard_idx: np.ndarray,
) -> dict:
    # Normalized Hamming correlation in [-1, 1]: equivalent to expected rho_bind scale (2s - 1)
    c_orig = (bits_orig * bits_orig).mean(axis=1)
    c_rew1 = (bits_orig * bits_rew1).mean(axis=1)
    c_rand = (bits_orig * bits_orig[rand_idx]).mean(axis=1)
    c_hard = (bits_orig * bits_orig[hard_idx]).mean(axis=1)
    c_num = (bits_orig * bits_num).mean(axis=1)

    res = {
        "mean_corr": {
            "orig": round(float(c_orig.mean()), 4),
            "rew1": round(float(c_rew1.mean()), 4),
            "rand_swap": round(float(c_rand.mean()), 4),
            "hard_swap": round(float(c_hard.mean()), 4),
            "num_tampered": round(float(c_num.mean()), 4),
        }
    }
    pairs = [
        ("orig_vs_rand", c_orig, c_rand),
        ("orig_vs_hard", c_orig, c_hard),
        ("rew1_vs_rand", c_rew1, c_rand),
        ("rew1_vs_hard", c_rew1, c_hard),
        ("orig_vs_num_tampered", c_orig, c_num),
    ]
    for pname, neg_s, pos_s in pairs:
        # Anomaly/splice score is negative bit-correlation (-corr)
        auroc, tpr1, tau = compute_auroc_and_tpr_at_fpr(-pos_s, -neg_s, target_fpr=0.01)
        res[pname] = {
            "auroc": round(float(auroc), 4),
            "tpr_at_1pct_far": round(float(tpr1), 4),
            "tau_neg_corr": round(float(tau), 4),
        }
    return res


def _compute_clip77_val500_baseline(
    va_orig: list[str], va_rew1: list[str], va_num: list[str], device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clip_m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True).to(device).eval()
    clip_p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", local_files_only=True)

    def _enc(texts: list[str]) -> np.ndarray:
        outs = []
        for s in range(0, len(texts), 64):
            inp = clip_p(text=texts[s : s + 64], padding=True, truncation=True, return_tensors="pt").to(device)
            with torch.no_grad():
                v = F.normalize(clip_m.get_text_features(**inp).float(), dim=-1).cpu().numpy()
            outs.append(v)
        return np.concatenate(outs, axis=0)

    eo = _enc(va_orig)
    er = _enc(va_rew1)
    en = _enc(va_num)
    del clip_m, clip_p
    torch.cuda.empty_cache()

    mu = eo.mean(axis=0, keepdims=True)
    def _center_bits(e: np.ndarray) -> np.ndarray:
        c = e - mu
        c = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-8)
        rng = np.random.default_rng(123456)
        proj = rng.standard_normal((c.shape[1], 64), dtype=np.float32)
        return np.where((c @ proj) >= 0.0, 1.0, -1.0).astype(np.float32)

    return _center_bits(eo), _center_bits(er), _center_bits(en)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-dir", default="outputs/v4_scale")
    ap.add_argument("--epochs", type=int, default=80)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    v4 = Path(args.v4_dir)
    ckpt_dir = v4 / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    splits = _load_json(v4 / "splits.json")["splits"]
    tr_domains = [x["domain"] for x in splits["train"]]
    va_domains = [x["domain"] for x in splits["val_cal"]]

    tx = _load_json(v4 / "train_val_texts.json")
    va_orig_txt = [x["txt"] for x in tx["val_funi"]]
    va_rew1_txt = [x["rew1_txt"] for x in tx["val_funi"]]
    import re
    va_num_txt = [re.sub(r"[0-9]", lambda m: str((int(m.group(0)) + 3) % 10), s) for s in va_orig_txt]

    emb = torch.load(v4 / "text_hidden_train_val.pt", map_location="cpu", weights_only=True)
    rand_idx, hard_idx = _build_swap_indices(emb["val_orig"].numpy(), va_domains, seed=2026)

    # Variant B1: Pure 64-bit semantic contrastive binder
    m_pure64, hist_64 = _train_variant(
        "pure64",
        out_bits=64,
        tr_orig=emb["train_orig"],
        tr_rew1=emb["train_rew1"],
        tr_drop=emb["train_tokdrop"],
        tr_num=emb["train_num_tampered"],
        tr_domains=tr_domains,
        device=device,
        epochs=args.epochs,
    )
    torch.save({"state_dict": m_pure64.state_dict(), "out_bits": 64, "hybrid_lex_bits": 0}, ckpt_dir / "binder_v4_pure64.pt")

    # Variant B2: Hybrid 48-bit semantic + 16-bit lexical/numeric bits
    m_hyb48, hist_48 = _train_variant(
        "hybrid48_16",
        out_bits=48,
        tr_orig=emb["train_orig"],
        tr_rew1=emb["train_rew1"],
        tr_drop=emb["train_tokdrop"],
        tr_num=emb["train_num_tampered"],
        tr_domains=tr_domains,
        device=device,
        epochs=args.epochs,
    )
    torch.save({"state_dict": m_hyb48.state_dict(), "out_bits": 48, "hybrid_lex_bits": 16}, ckpt_dir / "binder_v4_hybrid48_16.pt")

    # Evaluate Val=500 across old 77-token CLIP vs Pure64 vs Hybrid48+16
    bo_64 = m_pure64.encode_bits_np(emb["val_orig"])
    br_64 = m_pure64.encode_bits_np(emb["val_rew1"])
    bn_64 = m_pure64.encode_bits_np(emb["val_num_tampered"])
    res_pure64 = _eval_bits_val500(bo_64, br_64, bn_64, rand_idx, hard_idx)

    lex_o = np.stack([lexical_numeric_simhash_bits(s, 16) for s in va_orig_txt], axis=0)
    lex_r = np.stack([lexical_numeric_simhash_bits(s, 16) for s in va_rew1_txt], axis=0)
    lex_n = np.stack([lexical_numeric_simhash_bits(s, 16) for s in va_num_txt], axis=0)
    bo_hyb = np.concatenate([m_hyb48.encode_bits_np(emb["val_orig"]), lex_o], axis=1)
    br_hyb = np.concatenate([m_hyb48.encode_bits_np(emb["val_rew1"]), lex_r], axis=1)
    bn_hyb = np.concatenate([m_hyb48.encode_bits_np(emb["val_num_tampered"]), lex_n], axis=1)
    res_hybrid = _eval_bits_val500(bo_hyb, br_hyb, bn_hyb, rand_idx, hard_idx)

    co, cr, cn = _compute_clip77_val500_baseline(va_orig_txt, va_rew1_txt, va_num_txt, device)
    res_clip77 = _eval_bits_val500(co, cr, cn, rand_idx, hard_idx)

    summary = {
        "val_n": len(va_orig_txt),
        "elapsed_s": round(time.time() - t0, 1),
        "val_results": {
            "old_clip77_simhash": res_clip77,
            "v4_pure64": res_pure64,
            "v4_hybrid48_16": res_hybrid,
        },
        "train_hist": {"pure64": hist_64, "hybrid48_16": hist_48},
    }
    (v4 / "binder_val500_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Val=500 Binder Pre-Evaluation (Bit-Correlation AUROC / TPR@1%FAR) ===", flush=True)
    for mname, r in summary["val_results"].items():
        print(
            f"  {mname:18s} | orig_vs_hard={r['orig_vs_hard']['auroc']:.4f} | "
            f"rew1_vs_rand={r['rew1_vs_rand']['auroc']:.4f} | "
            f"rew1_vs_hard={r['rew1_vs_hard']['auroc']:.4f} (TPR@1%={r['rew1_vs_hard']['tpr_at_1pct_far']:.3f}) | "
            f"num_tampered={r['orig_vs_num_tampered']['auroc']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
