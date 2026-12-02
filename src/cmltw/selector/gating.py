import torch
import torch.nn as nn


class StochasticGate(nn.Module):
    """Differentiable gating with inference-time Gumbel/temperature stochasticity."""

    def __init__(self, temperature: float = 0.7, use_gumbel_inference: bool = True) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.temperature = temperature
        self.use_gumbel_inference = use_gumbel_inference

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Raw selector logits of arbitrary shape.
        Returns:
            Gate probabilities p in (0, 1).
        """
        if self.training:
            return torch.sigmoid(logits / self.temperature)

        if self.use_gumbel_inference:
            u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
            logistic_noise = torch.log(u) - torch.log(1.0 - u)
            return torch.sigmoid((logits + 0.5 * logistic_noise) / self.temperature)

        return torch.sigmoid(logits / self.temperature)
