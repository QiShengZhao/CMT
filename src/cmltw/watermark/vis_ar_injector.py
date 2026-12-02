import torch

from cmltw.watermark.key_manager import DualLayerKeyManager
from cmltw.watermark.text_injector import _green_mask_from_seed


class VisualARInjector:
    """Track A (Discrete AR): selective green-list logit bias on visual codebook tokens."""

    def __init__(
        self,
        key_manager: DualLayerKeyManager,
        gamma: float = 0.25,
        delta: float = 2.0,
        coupling_ratio: float = 0.25,
    ) -> None:
        self.key_manager = key_manager
        self.gamma = gamma
        self.delta = delta
        self.coupling_ratio = coupling_ratio

    def apply_logit_bias(
        self,
        logits: torch.Tensor,
        cell_idx: int,
        p_v_cell: torch.Tensor,
        lsh_sig: int,
        prev_vis_token: int = 0,
        seed_mode: str = "positional",
    ) -> torch.Tensor:
        """
        Applies independent base-key bias (1 - coupling_ratio) + LSH-bound bias (coupling_ratio).
        seed_mode:
          - "positional": keyed by grid cell_idx (fast, sensitive to spatial crop)
          - "contextual": keyed by prev_vis_token (shift-invariant against spatial crop)
        """
        codebook_size = logits.shape[-1]
        key_id = prev_vis_token if seed_mode == "contextual" else cell_idx
        base_seed = self.key_manager.get_vis_base_seed(key_id)
        bind_seed = self.key_manager.get_vis_binding_seed(lsh_sig, key_id)

        base_mask = _green_mask_from_seed(base_seed, codebook_size, self.gamma, logits.device).to(logits.dtype)
        bind_mask = _green_mask_from_seed(bind_seed, codebook_size, self.gamma, logits.device).to(logits.dtype)

        combined_mask = (1.0 - self.coupling_ratio) * base_mask + self.coupling_ratio * bind_mask
        bias = p_v_cell.view(-1, 1) * self.delta * combined_mask.unsqueeze(0)
        return logits + bias
