from pathlib import Path
import torch
from torch.utils.data import DataLoader

from cmltw.caching.schema import CachedFeatureDataset
from cmltw.selector import CrossModalSelector
from cmltw.training.trainer import SelectorTrainer


def test_offline_cache_training_loop(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Create synthetic cached shard matching schema
    b_samples, t_len, k_top, h, w = 8, 16, 32, 8, 8
    shard = []
    for _ in range(b_samples):
        probs = torch.softmax(torch.randn(t_len, k_top), dim=-1)
        shard.append(
            {
                "entropy": torch.rand(t_len),
                "v2t_attn": torch.rand(t_len),
                "topk_probs": probs,
                "topk_is_green": torch.rand(t_len, k_top) < 0.25,
                "tolerance_prior": torch.rand(1, h, w),
                "prompt2grid_attn": torch.rand(1, h, w),
                "surrogate_snr": torch.rand(1, h, w) * 0.5 + 0.2,
            }
        )
    torch.save(shard, cache_dir / "shard_000.pt")

    ds = CachedFeatureDataset(cache_dir)
    assert len(ds) == b_samples
    loader = DataLoader(ds, batch_size=4, shuffle=True)

    cfg = {
        "training": {
            "lr": 1e-3,
            "weight_decay": 1e-4,
            "grad_norm_mode": "cosine",
            "mgda_fw_steps": 10,
            "min_mgda_weight": 0.05,
            "beta_text_attn": 2.0,
            "beta_vis_mask": 2.0,
            "delta_text": 2.0,
            "delta_vis": 2.0,
            "soft_max_eta": 2.0,
            "asymmetric_mask_probs": {"clean": 0.34, "drop_text": 0.33, "degrade_vis": 0.33},
        }
    }
    selector = CrossModalSelector()
    trainer = SelectorTrainer(selector=selector, cfg=cfg, device=torch.device("cpu"))
    ckpt = tmp_path / "selector.pt"
    history = trainer.fit(loader, epochs=2, save_path=ckpt)

    assert len(history) == 2
    assert ckpt.exists()
    assert abs(history[-1]["alpha_text"] + history[-1]["alpha_vis"] + history[-1]["alpha_rob"] - 1.0) < 1e-4
