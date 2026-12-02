from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
import torch
from torch.utils.data import Dataset


@dataclass
class CachedSample:
    """Offline cached features extracted from a frozen unified multimodal backbone."""

    sample_id: str
    backbone: str
    entropy: torch.Tensor              # [T]
    v2t_attn: torch.Tensor             # [T]
    topk_probs: torch.Tensor           # [T, K]
    topk_is_green: torch.Tensor        # [T, K] bool
    tolerance_prior: torch.Tensor      # [H, W]
    prompt2grid_attn: torch.Tensor     # [H, W]
    surrogate_snr: torch.Tensor        # [H, W]


class CachedFeatureDataset(Dataset):
    """Loads sharded .pt feature cache files for minute-scale selector training."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.samples: List[Dict[str, torch.Tensor]] = []
        shard_files = sorted(self.cache_dir.glob("shard_*.pt"))
        for shard in shard_files:
            loaded = torch.load(shard, map_location="cpu", weights_only=True)
            if isinstance(loaded, list):
                self.samples.extend(loaded)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]
