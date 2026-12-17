from dataclasses import dataclass, field
from typing import Any, Dict, Optional
import torch


@dataclass
class TextStepSignals:
    """Normalized step-level signals for text-stream watermarking selection."""

    entropy: torch.Tensor        # [B, 1] normalized Shannon entropy H_t in [0, 1]
    v2t_attention: torch.Tensor  # [B, 1] normalized vision-to-text attention A_{t->v}
    r_text: torch.Tensor         # [B, 1] running text watermark budget usage ratio
    r_vis: torch.Tensor          # [B, 1] running visual watermark budget usage ratio
    step_ratio: torch.Tensor     # [B, 1] normalized generation progress in [0, 1]
    history_stats: Optional[torch.Tensor] = None  # [B, 8] optional rolling window stats


@dataclass
class VisualStepSignals:
    """Normalized spatial signals for visual-stream watermarking selection."""

    tolerance_prior: torch.Tensor  # [B, 1, H, W] local tolerance (H_v or variance+HF energy)
    spatial_mask: torch.Tensor     # [B, 1, H, W] causality-preserving sensitivity M_hat_v in [0, 1]
    r_text: torch.Tensor           # [B, 1] running text budget usage ratio
    r_vis: torch.Tensor            # [B, 1] running visual budget usage ratio


@dataclass
class DetectionResult:
    """Calibrated Max-Stouffer joint detection and splice attribution result."""

    z_text: float
    z_vis: float
    z_bind: float
    z_joint: float
    s_final: float
    threshold: float
    is_watermarked: bool
    is_spliced: bool
    triggered_branch: str  # "text" | "vis" | "joint" | "none"
    integrity_state: str = "unattributed"  # "intact" | "uncertain" | "spliced" | "unattributed"
    rho_bind: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
