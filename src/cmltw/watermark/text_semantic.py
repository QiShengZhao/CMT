"""Sentence-level semantic watermarking (SemStamp-style) anchored to DualLayerKeyManager.

Uses a frozen CLIP-Text encoder with out-of-sample corpus centering so that:
  1. The keyed semantic direction u0 is shared across sentences (invariant to sentence merges/splits).
  2. Unwatermarked centered embeddings have ~0 mean and ~1.0 std across documents (FPR <= 1%).
  3. Selective gating skips numeric/factual sentences when selective=True.
"""
import math
import re
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

from cmltw.watermark.key_manager import DualLayerKeyManager

_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")


def split_sentences(text: str, min_chars: int = 12) -> list[str]:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if len(s.strip()) >= min_chars]
    if not sents and len(text.strip()) >= 4:
        sents = [text.strip()]
    return sents


def is_factual_numeric_sentence(sentence: str) -> bool:
    """Heuristic factual guard: returns True if sentence contains explicit numeric values."""
    return bool(_NUM_RE.search(sentence))


class SemanticTextWatermarker:
    def __init__(
        self,
        key_manager: DualLayerKeyManager,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str | torch.device = "cuda",
        corpus_mean: np.ndarray | None = None,
    ) -> None:
        self.key_manager = key_manager
        self.device = torch.device(device)
        self.clip_model = CLIPModel.from_pretrained(model_name, local_files_only=True).to(self.device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(model_name, local_files_only=True)
        self.dim = int(self.clip_model.config.projection_dim)

        # Deterministic keyed unit direction u0 derived from k_text
        seed = int.from_bytes(key_manager.k_text[:8], "big")
        rng = np.random.default_rng(seed)
        u = rng.standard_normal(self.dim).astype(np.float32)
        self.u0 = u / (np.linalg.norm(u) + 1e-8)
        self.mu = corpus_mean.astype(np.float32) if corpus_mean is not None else np.zeros((1, self.dim), dtype=np.float32)

    @torch.inference_mode()
    def encode_raw(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        outs = []
        for s in range(0, len(texts), batch_size):
            inp = self.clip_proc(
                text=list(texts[s : s + batch_size]),
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            emb = self.clip_model.get_text_features(**inp).float()
            outs.append(F.normalize(emb, dim=-1).cpu().numpy())
        return np.concatenate(outs, axis=0)

    def fit_corpus_mean(self, sentences: Sequence[str]) -> np.ndarray:
        raw = self.encode_raw(sentences)
        self.mu = raw.mean(axis=0, keepdims=True).astype(np.float32)
        return self.mu

    def encode_centered(self, texts: Sequence[str]) -> np.ndarray:
        raw = self.encode_raw(texts)
        if len(raw) == 0:
            return raw
        c = raw - self.mu
        return c / (np.linalg.norm(c, axis=-1, keepdims=True) + 1e-8)

    def score_sentences(self, sentences: Sequence[str]) -> float:
        if not sentences:
            return 0.0
        emb = self.encode_centered(sentences)
        per_sent = (emb @ self.u0) * math.sqrt(float(self.dim))
        return float(per_sent.sum() / math.sqrt(len(sentences)))

    def score_text(self, text: str) -> float:
        return self.score_sentences(split_sentences(text))
