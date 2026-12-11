"""External SOTA text watermarking baselines for N=200 comparison:
  1. Unigram-Watermark (Zhao et al., ICLR 2024): global random 50% green list
     without frequency stratification or numeric protection.
  2. SynthID-Text (Dathathri et al., Nature 2024): non-distortionary m-layer
     binary tournament sampling with sliding-window context hashing.
"""
import hashlib
import math
from typing import Sequence

import numpy as np
import torch


def build_global_unigram_mask(vocab_size: int, gamma: float = 0.5, seed: int = 202401) -> torch.Tensor:
    """Global fixed random green-list mask (Zhao et al., ICLR 2024)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(vocab_size, generator=gen)
    n_green = int(round(gamma * vocab_size))
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    mask[perm[:n_green]] = True
    return mask


def score_global_unigram(token_ids: Sequence[int], mask: torch.Tensor, gamma: float = 0.5) -> float:
    """Exact Unigram Z-score (null ~ N(0, 1))."""
    if len(token_ids) < 4:
        return 0.0
    ids = torch.as_tensor(token_ids, dtype=torch.long)
    valid = (ids >= 0) & (ids < mask.numel())
    ids = ids[valid]
    n = int(ids.numel())
    if n < 4:
        return 0.0
    g = float(mask[ids].sum().item())
    return float((g - gamma * n) / math.sqrt(gamma * (1.0 - gamma) * n))


def _hash_u64(ctx_tokens: Sequence[int], layer: int, secret_key: bytes) -> int:
    h = hashlib.blake2b(digest_size=8, key=secret_key)
    h.update(f"L{layer}:".encode("ascii"))
    for t in ctx_tokens:
        h.update(int(t).to_bytes(4, "little", signed=True))
    return int.from_bytes(h.digest(), "little")


def synthid_g_values(
    ctx_tokens: Sequence[int],
    cand_ids: Sequence[int],
    num_layers: int = 30,
    secret_key: bytes = b"synthid-text-2026",
) -> np.ndarray:
    """Compute binary g-values shape (num_layers, len(cand_ids)) in {0, 1}."""
    m = len(cand_ids)
    out = np.empty((num_layers, m), dtype=np.float32)
    c_arr = np.asarray(cand_ids, dtype=np.uint64)
    for l in range(num_layers):
        seed = _hash_u64(ctx_tokens, l, secret_key)
        # SplitMix64 vectorized over candidate token IDs
        z = (c_arr ^ np.uint64(seed)) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        out[l] = (z & np.uint64(1)).astype(np.float32)
    return out


def synthid_tournament_sample(
    probs: torch.Tensor,
    cand_ids: torch.Tensor,
    ctx_tokens: Sequence[int],
    num_layers: int = 30,
    secret_key: bytes = b"synthid-text-2026",
) -> int:
    """Exact non-distortionary 2-competitor tournament sampling over m layers."""
    p = probs.detach().to(torch.float64).cpu().numpy()
    p = np.clip(p, 0.0, None)
    p = p / max(float(p.sum()), 1e-12)
    cands = cand_ids.detach().cpu().tolist()
    if len(cands) <= 1:
        return int(cands[0])
    g = synthid_g_values(ctx_tokens, cands, num_layers=num_layers, secret_key=secret_key).astype(np.float64)
    for l in range(num_layers):
        gl = g[l]
        mu = float(np.dot(p, gl))
        p = np.clip(p * (1.0 - mu + gl), 0.0, None)
        s = float(p.sum())
        if s > 0:
            p /= s
        else:
            p = np.full_like(p, 1.0 / len(p))
    p = p / float(p.sum())
    idx = int(np.random.choice(len(cands), p=p))
    return int(cands[idx])


def score_synthid_text(
    token_ids: Sequence[int],
    context_window: int = 4,
    num_layers: int = 30,
    secret_key: bytes = b"synthid-text-2026",
) -> float:
    """Mean tournament score normalized to N(0, 1) under H0.

    Deduplicates repeated (context_ngram, token) pairs so repetitive loops
    cannot inflate FPR.
    """
    n = len(token_ids)
    if n <= context_window:
        return 0.0
    seen = set()
    total_g = 0.0
    count = 0
    for i in range(context_window, n):
        ctx = tuple(int(x) for x in token_ids[i - context_window : i])
        tok = int(token_ids[i])
        key = (ctx, tok)
        if key in seen:
            continue
        seen.add(key)
        g = synthid_g_values(ctx, [tok], num_layers=num_layers, secret_key=secret_key)
        total_g += float(g.sum())
        count += num_layers
    if count < num_layers * 4:
        return 0.0
    mean_g = total_g / count
    return float((mean_g - 0.5) / math.sqrt(0.25 / count))
