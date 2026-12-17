import hashlib
import hmac
from typing import Callable, Optional
import numpy as np


class DualLayerKeyManager:
    """
    Dual-layer keying:
      1) Independent base keys (k_text, k_vis) derived via HMAC-SHA256 for single-end survival.
      2) Paraphrase-resilient SimHash (LSH) weak coupling across modalities for provenance binding.
    """

    def __init__(
        self,
        master_key: bytes,
        lsh_bits: int = 32,
        embed_dim: int = 384,
        text_encoder: Optional[Callable[[str], np.ndarray]] = None,
        direct_bit_encoder: Optional[Callable[[str], int]] = None,
    ) -> None:
        self.master_key = master_key
        self.lsh_bits = lsh_bits
        self.embed_dim = embed_dim
        self._text_encoder = text_encoder
        self._direct_bit_encoder = direct_bit_encoder

        self.k_text = self._derive_subkey(b"cm-ltw:base:text")
        self.k_vis = self._derive_subkey(b"cm-ltw:base:vis")
        self.k_bind = self._derive_subkey(b"cm-ltw:bind:lsh")

        # Deterministic random projection matrix for SimHash
        proj_seed = int.from_bytes(self._derive_subkey(b"cm-ltw:lsh:proj")[:8], "big")
        rng = np.random.default_rng(proj_seed)
        self._proj = rng.standard_normal((embed_dim, lsh_bits), dtype=np.float32)

    def _derive_subkey(self, label: bytes) -> bytes:
        return hmac.new(self.master_key, label, hashlib.sha256).digest()

    def _fallback_bow_embed(self, text: str) -> np.ndarray:
        """Lightweight deterministic char-trigram projection fallback when no neural encoder is set."""
        vec = np.zeros(self.embed_dim, dtype=np.float32)
        cleaned = " ".join(text.lower().split())
        if not cleaned:
            return vec
        tokens = cleaned.split(" ")
        for tok in tokens:
            grams = [tok] + [tok[i : i + 3] for i in range(max(1, len(tok) - 2))]
            for g in grams:
                digest = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "big") % self.embed_dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign
        norm = np.linalg.norm(vec)
        return vec / (norm + 1e-8)

    def compute_text_lsh(self, preceding_text: str) -> int:
        """Compute a b-bit SimHash integer signature from preceding context text."""
        if self._direct_bit_encoder is not None:
            return int(self._direct_bit_encoder(preceding_text))
        if self._text_encoder is not None:
            emb = np.asarray(self._text_encoder(preceding_text), dtype=np.float32)
        else:
            emb = self._fallback_bow_embed(preceding_text)
        if emb.shape[0] != self.embed_dim:
            raise ValueError(f"Expected embedding dim {self.embed_dim}, got {emb.shape[0]}")
        proj = emb @ self._proj
        bits = (proj >= 0.0).astype(np.uint64)
        sig = 0
        for i, bit in enumerate(bits):
            if bit:
                sig |= 1 << i
        return sig

    def compute_text_lsh_bits(self, preceding_text: str) -> np.ndarray:
        """Compute {-1, +1} float32 SimHash bit vector of shape (lsh_bits,) for preceding text."""
        sig = self.compute_text_lsh(preceding_text)
        return np.array(
            [1.0 if ((sig >> j) & 1) else -1.0 for j in range(self.lsh_bits)],
            dtype=np.float32,
        )

    @staticmethod
    def lsh_hamming_similarity(sig_a: int, sig_b: int, lsh_bits: int = 32) -> float:
        xor = sig_a ^ sig_b
        dist = xor.bit_count()
        return 1.0 - (dist / float(lsh_bits))

    def get_text_step_seed(self, prev_token_id: int) -> int:
        msg = prev_token_id.to_bytes(8, "big", signed=False)
        digest = hmac.new(self.k_text, msg, hashlib.sha256).digest()
        return int.from_bytes(digest[:8], "big")

    def get_vis_base_seed(self, cell_idx: int) -> int:
        msg = cell_idx.to_bytes(8, "big", signed=False)
        digest = hmac.new(self.k_vis, msg, hashlib.sha256).digest()
        return int.from_bytes(digest[:8], "big")

    def get_vis_binding_seed(self, lsh_sig: int, cell_idx: int) -> int:
        """Secondary weak-coupling seed modulated by preceding text LSH (never replaces k_vis)."""
        sig_u64 = lsh_sig & ((1 << 64) - 1)
        msg = sig_u64.to_bytes(8, "big", signed=False) + cell_idx.to_bytes(8, "big", signed=False)
        digest = hmac.new(self.k_bind, msg, hashlib.sha256).digest()
        return int.from_bytes(digest[:8], "big")

    def get_vis_bitwise_carrier_seed(self) -> int:
        """Deterministic base carrier seed for bit-wise orthogonal sub-block binding."""
        return int.from_bytes(self._derive_subkey(b"cm-ltw:bind:bitwise_carrier")[:8], "big")

    def get_vis_bitwise_perm_seed(self) -> int:
        """Deterministic permutation seed partitioning binding channels into LSH bit blocks."""
        return int.from_bytes(self._derive_subkey(b"cm-ltw:bind:bitwise_perm")[:8], "big")
