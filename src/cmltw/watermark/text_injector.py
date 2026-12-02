import torch

from cmltw.watermark.key_manager import DualLayerKeyManager


def _green_mask_from_seed(seed: int, vocab_size: int, gamma: float, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed & ((1 << 63) - 1))
    perm = torch.randperm(vocab_size, generator=gen)
    green_len = int(gamma * vocab_size)
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    mask[perm[:green_len]] = True
    return mask.to(device=device)


class TextWatermarkInjector:
    """Selective green-list logit bias injector for the autoregressive text stream."""

    def __init__(
        self,
        key_manager: DualLayerKeyManager,
        gamma: float = 0.25,
        delta: float = 2.0,
    ) -> None:
        self.key_manager = key_manager
        self.gamma = gamma
        self.delta = delta

    def apply_logit_bias(
        self,
        logits: torch.Tensor,
        prev_token_id: int,
        p_t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            logits: [B, V] raw next-token logits.
            prev_token_id: Previous token id for context-keyed green list.
            p_t: [B, 1] or scalar gate intensity in [0, 1].
        """
        vocab_size = logits.shape[-1]
        seed = self.key_manager.get_text_step_seed(prev_token_id)
        green_mask = _green_mask_from_seed(seed, vocab_size, self.gamma, logits.device)
        bias = p_t.view(-1, 1) * self.delta * green_mask.to(logits.dtype).unsqueeze(0)
        return logits + bias
