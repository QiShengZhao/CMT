import torch
import torch.nn as nn

from cmltw.selector.gating import StochasticGate
from cmltw.selector.spatial_mask import SpatialMaskEstimator
from cmltw.types import TextStepSignals, VisualStepSignals


class TextSelectorHead(nn.Module):
    """Lightweight MLP head predicting per-token watermarking intensity p_t in (0, 1)."""

    def __init__(self, input_dim: int = 13, hidden_dim: int = 128) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, signals: TextStepSignals) -> torch.Tensor:
        base = torch.cat(
            [
                signals.entropy,
                signals.v2t_attention,
                signals.r_text,
                signals.r_vis,
                signals.step_ratio,
            ],
            dim=-1,
        )
        if signals.history_stats is not None:
            feats = torch.cat([base, signals.history_stats], dim=-1)
        else:
            pad_dim = self.input_dim - base.shape[-1]
            if pad_dim > 0:
                zeros = torch.zeros(base.shape[0], pad_dim, device=base.device, dtype=base.dtype)
                feats = torch.cat([base, zeros], dim=-1)
            else:
                feats = base[:, : self.input_dim]
        return self.net(feats)


class VisualSelectorHead(nn.Module):
    """Lightweight depthwise-separable Conv2d head predicting spatial intensity p_v in (0, 1)."""

    def __init__(self, channels: int = 32) -> None:
        super().__init__()
        # 4 input channels: tolerance_prior, spatial_mask, broadcast r_text, broadcast r_vis
        self.stem = nn.Sequential(
            nn.Conv2d(4, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, channels),
            nn.GELU(),
        )
        self.dw_block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(4, channels),
            nn.GELU(),
        )
        self.head = nn.Conv2d(channels, 1, kernel_size=1)

    def forward(self, signals: VisualStepSignals) -> torch.Tensor:
        b, _, h, w = signals.tolerance_prior.shape
        r_text_map = signals.r_text.view(b, 1, 1, 1).expand(b, 1, h, w)
        r_vis_map = signals.r_vis.view(b, 1, 1, 1).expand(b, 1, h, w)
        x = torch.cat(
            [signals.tolerance_prior, signals.spatial_mask, r_text_map, r_vis_map],
            dim=1,
        )
        feat = self.stem(x)
        feat = feat + self.dw_block(feat)
        return self.head(feat)


class CrossModalSelector(nn.Module):
    """Unified <1M parameter cross-modal sensitivity selector g_theta."""

    def __init__(
        self,
        text_input_dim: int = 13,
        text_hidden_dim: int = 128,
        vis_channels: int = 32,
        spatial_blur_kernel: int = 5,
        spatial_blur_sigma: float = 1.2,
        inference_temperature: float = 0.7,
        use_gumbel_inference: bool = True,
    ) -> None:
        super().__init__()
        self.mask_estimator = SpatialMaskEstimator(
            kernel_size=spatial_blur_kernel,
            sigma=spatial_blur_sigma,
        )
        self.text_head = TextSelectorHead(input_dim=text_input_dim, hidden_dim=text_hidden_dim)
        self.vis_head = VisualSelectorHead(channels=vis_channels)
        self.gate = StochasticGate(
            temperature=inference_temperature,
            use_gumbel_inference=use_gumbel_inference,
        )

    def forward_text(self, signals: TextStepSignals) -> torch.Tensor:
        logits = self.text_head(signals)
        return self.gate(logits)

    def forward_visual(
        self,
        tolerance_prior: torch.Tensor,
        prompt_to_grid_attn: torch.Tensor,
        r_text: torch.Tensor,
        r_vis: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (p_v [B, 1, H, W], M_hat_v [B, 1, H, W])."""
        spatial_mask = self.mask_estimator(prompt_to_grid_attn)
        vis_signals = VisualStepSignals(
            tolerance_prior=tolerance_prior,
            spatial_mask=spatial_mask,
            r_text=r_text,
            r_vis=r_vis,
        )
        logits = self.vis_head(vis_signals)
        return self.gate(logits), spatial_mask

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
