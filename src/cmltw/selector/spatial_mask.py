import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_gaussian_kernel2d(kernel_size: int, sigma: float) -> torch.Tensor:
    """Build a normalized 2D Gaussian smoothing kernel of shape [1, 1, K, K]."""
    if kernel_size % 2 == 0 or kernel_size < 1:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
    coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) / 2.0
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, kernel_size, kernel_size)


class SpatialMaskEstimator(nn.Module):
    """Causality-preserving spatial sensitivity estimator M_hat_v from prompt-to-grid attention."""

    def __init__(self, kernel_size: int = 5, sigma: float = 1.2, sharpness: float = 4.0) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.sharpness = sharpness
        self.register_buffer("gaussian_kernel", _make_gaussian_kernel2d(kernel_size, sigma))

    def forward(self, prompt_to_grid_attn: torch.Tensor) -> torch.Tensor:
        """
        Args:
            prompt_to_grid_attn: [B, 1, H, W] or [B, H, W] raw prompt-to-grid attention map.
        Returns:
            M_hat_v: [B, 1, H, W] smoothed sensitivity mask in [0, 1].
        """
        if prompt_to_grid_attn.dim() == 3:
            x = prompt_to_grid_attn.unsqueeze(1)
        elif prompt_to_grid_attn.dim() == 4:
            x = prompt_to_grid_attn
        else:
            raise ValueError(f"Expected 3D or 4D tensor, got shape {prompt_to_grid_attn.shape}")

        # Per-sample min-max normalization for scale-agnostic transfer (1B -> 7B)
        b = x.shape[0]
        flat = x.view(b, -1)
        min_v = flat.min(dim=1, keepdim=True).values.view(b, 1, 1, 1)
        max_v = flat.max(dim=1, keepdim=True).values.view(b, 1, 1, 1)
        x_norm = (x - min_v) / (max_v - min_v + 1e-6)

        kernel = self.gaussian_kernel.to(device=x.device, dtype=x.dtype)
        smoothed = F.conv2d(x_norm, kernel, padding=self.pad)

        # Softly attenuate only high-confidence sensitive foreground/text cells
        centered = smoothed - smoothed.mean(dim=(-2, -1), keepdim=True)
        return torch.sigmoid(self.sharpness * centered)
