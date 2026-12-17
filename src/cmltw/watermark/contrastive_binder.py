import hashlib
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


_LEX_TOKEN_RE = re.compile(r"\d+(?:[.,:/-]\d+)*%?|[A-Z][a-zA-Z0-9_-]{2,}|[a-zA-Z]{4,}")


def pack_bits_to_uint64(bits: np.ndarray | torch.Tensor) -> int:
    """Pack a 1D binary/bipolar array (length <= 64) into a Python unsigned int."""
    arr = bits.detach().cpu().numpy() if isinstance(bits, torch.Tensor) else np.asarray(bits)
    arr = arr.reshape(-1)
    sig = 0
    for j, val in enumerate(arr[:64]):
        if float(val) > 0.0:
            sig |= 1 << j
    return int(sig)


def lexical_numeric_simhash_bits(text: str, num_bits: int = 16) -> np.ndarray:
    """Deterministic weighted SimHash bits in {-1.0, +1.0} emphasizing digits/entities.

    Numeric strings and percentages receive higher weight (3.0) than regular content
    words (1.0), giving `num_tampered` sensitivity while staying fast and deterministic.
    """
    if num_bits <= 0:
        return np.zeros((0,), dtype=np.float32)
    acc = np.zeros((num_bits,), dtype=np.float32)
    tokens = _LEX_TOKEN_RE.findall(text or "")
    if not tokens:
        return np.ones((num_bits,), dtype=np.float32)
    for tok in tokens:
        has_digit = any(ch.isdigit() for ch in tok)
        weight = 3.0 if has_digit else 1.0
        norm_tok = tok if has_digit else tok.lower()
        digest = hashlib.blake2b(norm_tok.encode("utf-8"), digest_size=8).digest()
        h_int = int.from_bytes(digest, "big")
        for b in range(num_bits):
            acc[b] += weight if ((h_int >> (b % 64)) & 1) else -weight
    return np.where(acc >= 0.0, 1.0, -1.0).astype(np.float32)


class ResidualMLPBlock(nn.Module):
    """Bottleneck residual MLP block with LayerNorm and GELU."""

    def __init__(self, dim: int = 1024, mid_dim: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ContrastiveBitBinder(nn.Module):
    """Long-context contrastive 64-bit (or 48-bit hybrid) semantic binder (~4.7M params).

    Takes full-length L2-normalized Show-o2 hidden-state features (e.g., 3072-d concat
    of layers -6 and -1) without 77-token truncation and projects into balanced,
    decorrelated binary bits resilient to paraphrasing yet sensitive to same-topic swaps.
    """

    def __init__(
        self,
        input_dim: int = 3072,
        hidden_dim: int = 1024,
        out_bits: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_bits = int(out_bits)

        self.in_proj = nn.Sequential(
            nn.LayerNorm(self.input_dim),
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res_block = ResidualMLPBlock(self.hidden_dim, mid_dim=self.hidden_dim // 2, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.GELU(),
            nn.Linear(self.hidden_dim // 2, self.out_bits),
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x: torch.Tensor, tau: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits [B, out_bits], b_soft=tanh(logits/tau))."""
        h = self.in_proj(F.normalize(x.float(), dim=-1))
        h = self.res_block(h)
        logits = self.head(h)
        b_soft = torch.tanh(logits / max(float(tau), 1e-3))
        return logits, b_soft

    @torch.inference_mode()
    def encode_bits_np(self, emb: torch.Tensor) -> np.ndarray:
        """Encode [B, D] or [D] hidden embeddings into {-1.0, +1.0} binary bit array."""
        single = emb.ndim == 1
        inp = emb.unsqueeze(0) if single else emb
        dev = next(self.parameters()).device
        logits, _ = self.forward(inp.to(dev))
        bits = torch.where(logits >= 0.0, 1.0, -1.0).cpu().numpy().astype(np.float32)
        return bits[0] if single else bits

    @torch.inference_mode()
    def encode_sig_int(self, emb: torch.Tensor, text: str | None = None, hybrid_lex_bits: int = 0) -> int:
        """Encode single embedding (+ optional hybrid lexical tail bits) into 64-bit int."""
        sem_bits = self.encode_bits_np(emb)
        if hybrid_lex_bits > 0:
            lex_bits = lexical_numeric_simhash_bits(text or "", num_bits=hybrid_lex_bits)
            full_bits = np.concatenate([sem_bits[: 64 - hybrid_lex_bits], lex_bits], axis=0)
        else:
            full_bits = sem_bits
        return pack_bits_to_uint64(full_bits)
