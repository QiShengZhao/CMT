import argparse
from pathlib import Path
import yaml
import torch
from torch.utils.data import DataLoader

from cmltw.caching.schema import CachedFeatureDataset
from cmltw.selector.network import CrossModalSelector
from cmltw.training.trainer import SelectorTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CM-LTW selector on offline cached features.")
    parser.add_argument("--config", type=str, default="configs/selector_mgda.yaml")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sel_cfg = cfg["selector"]
    selector = CrossModalSelector(
        text_input_dim=int(sel_cfg.get("text_input_dim", 13)),
        text_hidden_dim=int(sel_cfg.get("text_hidden_dim", 128)),
        vis_channels=int(sel_cfg.get("vis_channels", 32)),
        spatial_blur_kernel=int(sel_cfg.get("spatial_blur_kernel", 5)),
        spatial_blur_sigma=float(sel_cfg.get("spatial_blur_sigma", 1.2)),
        inference_temperature=float(sel_cfg.get("inference_temperature", 0.7)),
        use_gumbel_inference=bool(sel_cfg.get("use_gumbel_inference", True)),
    )
    print(f"CrossModalSelector params: {selector.count_parameters():,}")

    tr_cfg = cfg["training"]
    dataset = CachedFeatureDataset(tr_cfg["cache_dir"])
    if len(dataset) == 0:
        raise RuntimeError(f"No cached shards found in {tr_cfg['cache_dir']}. Run 01_extract_cache.py first.")

    loader = DataLoader(dataset, batch_size=int(tr_cfg["batch_size"]), shuffle=True)
    trainer = SelectorTrainer(selector=selector, cfg=cfg, device=device)

    ckpt_path = Path(tr_cfg["checkpoint_dir"]) / "selector.pt"
    history = trainer.fit(loader, epochs=int(tr_cfg["epochs"]), save_path=ckpt_path)
    print(f"Training complete. Saved checkpoint to {ckpt_path}. Final epoch: {history[-1]}")


if __name__ == "__main__":
    main()
