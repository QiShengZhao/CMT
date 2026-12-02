from abc import ABC, abstractmethod
from typing import Dict, List, Tuple
import torch

from cmltw.types import TextStepSignals


class UnifiedBackboneAdapter(ABC):
    """Architecture-agnostic adapter isolating discrete AR and AR+Flow Matching backbones."""

    @abstractmethod
    def load(self) -> None:
        """Load frozen model weights onto target device."""

    @abstractmethod
    def extract_text_signals(
        self,
        logits: torch.Tensor,
        cross_attentions: torch.Tensor | None,
        r_text: float,
        r_vis: float,
        step_ratio: float,
    ) -> TextStepSignals:
        """Convert raw backbone logits & attentions to normalized TextStepSignals."""

    @abstractmethod
    def extract_visual_priors(
        self,
        model_intermediates: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return normalized (tolerance_prior [B,1,H,W], prompt_to_grid_attn [B,1,H,W])."""

    @abstractmethod
    def generate_interleaved(
        self,
        prompts: List[str],
        max_new_tokens: int = 256,
    ) -> List[Dict]:
        """Run interleaved text-image generation."""
