from pathlib import Path
from typing import Dict, List
import torch
from torch.utils.data import DataLoader

from cmltw.selector.network import CrossModalSelector
from cmltw.training.mgda import GradientNormalizedMGDA
from cmltw.training.surrogates import (
    compute_robust_detection_loss,
    compute_text_fidelity_loss,
    compute_visual_fidelity_loss,
    sample_asymmetric_mask,
)
from cmltw.types import TextStepSignals


class SelectorTrainer:
    """Trains CrossModalSelector (<1M params) on offline cached features via tri-objective MGDA."""

    def __init__(
        self,
        selector: CrossModalSelector,
        cfg: Dict,
        device: torch.device,
    ) -> None:
        self.selector = selector.to(device)
        self.cfg = cfg
        self.device = device
        tr_cfg = cfg["training"]

        self.optimizer = torch.optim.AdamW(
            self.selector.parameters(),
            lr=float(tr_cfg["lr"]),
            weight_decay=float(tr_cfg.get("weight_decay", 1e-4)),
        )
        self.mgda = GradientNormalizedMGDA(
            grad_norm_mode=tr_cfg.get("grad_norm_mode", "cosine"),
            fw_steps=int(tr_cfg.get("mgda_fw_steps", 20)),
            min_weight=float(tr_cfg.get("min_mgda_weight", 0.05)),
        )
        self.params = [p for p in self.selector.parameters() if p.requires_grad]

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        self.selector.train()
        self.optimizer.zero_grad(set_to_none=True)

        tr_cfg = self.cfg["training"]
        entropy = batch["entropy"].to(self.device)                 # [B, T]
        v2t_attn = batch["v2t_attn"].to(self.device)               # [B, T]
        topk_probs = batch["topk_probs"].to(self.device)           # [B, T, K]
        topk_is_green = batch["topk_is_green"].to(self.device)     # [B, T, K]
        tolerance_prior = batch["tolerance_prior"].to(self.device) # [B, 1, H, W]
        p2g_attn = batch["prompt2grid_attn"].to(self.device)       # [B, 1, H, W]
        surrogate_snr = batch["surrogate_snr"].to(self.device)     # [B, 1, H, W]

        b, t = entropy.shape
        _, _, h, w = tolerance_prior.shape

        step_ratio = torch.linspace(0.0, 1.0, t, device=self.device).unsqueeze(0).expand(b, t)
        r_text_seq = torch.full((b, t), 0.5, device=self.device)
        r_vis_seq = torch.full((b, t), 0.5, device=self.device)

        text_signals = TextStepSignals(
            entropy=entropy.reshape(b * t, 1),
            v2t_attention=v2t_attn.reshape(b * t, 1),
            r_text=r_text_seq.reshape(b * t, 1),
            r_vis=r_vis_seq.reshape(b * t, 1),
            step_ratio=step_ratio.reshape(b * t, 1),
        )
        p_t = self.selector.forward_text(text_signals).view(b, t)

        if "text_valid_mask" in batch:
            valid_mask = batch["text_valid_mask"].to(self.device).float().view(b, t)
        else:
            valid_mask = torch.ones((b, t), device=self.device, dtype=torch.float32)

        len_ratio = (
            batch["text_len_ratio"].to(self.device).float().view(b, 1)
            if "text_len_ratio" in batch
            else valid_mask.mean(dim=1, keepdim=True)
        )
        # Achieved per-sample text watermark budget incorporating actual length ratio
        r_text_img = (p_t * valid_mask).sum(dim=1, keepdim=True) / valid_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        r_text_img = (r_text_img * len_ratio).clamp(0.0, 1.0)
        r_vis_img = torch.full((b, 1), 0.5, device=self.device)
        p_v, m_hat_v = self.selector.forward_visual(
            tolerance_prior=tolerance_prior,
            prompt_to_grid_attn=p2g_attn,
            r_text=r_text_img,
            r_vis=r_vis_img,
        )

        loss_text = compute_text_fidelity_loss(
            topk_probs=topk_probs,
            topk_is_green=topk_is_green,
            v2t_attn=v2t_attn,
            p_t=p_t * valid_mask,
            delta_text=float(tr_cfg.get("delta_text", 2.0)),
            beta_text_attn=float(tr_cfg.get("beta_text_attn", 2.0)),
            entropy=entropy if "use_sharp_protect" not in tr_cfg or bool(tr_cfg.get("use_sharp_protect", True)) else None,
            sharp_protect_weight=float(tr_cfg.get("sharp_protect_weight", 1.5)),
        )
        loss_vis = compute_visual_fidelity_loss(
            spatial_mask=m_hat_v,
            p_v=p_v,
            delta_vis=float(tr_cfg.get("delta_vis", 2.0)),
            beta_vis_mask=float(tr_cfg.get("beta_vis_mask", 2.0)),
        )

        mask_probs = tr_cfg.get("asymmetric_mask_probs", {})
        probs_tuple = (
            float(mask_probs.get("clean", 0.34)),
            float(mask_probs.get("drop_text", 0.33)),
            float(mask_probs.get("degrade_vis", 0.33)),
        )
        text_atk, vis_atk = sample_asymmetric_mask(b, t, (h, w), self.device, probs=probs_tuple)
        text_atk = text_atk * valid_mask
        loss_rob, rob_stats = compute_robust_detection_loss(
            topk_probs=topk_probs,
            topk_is_green=topk_is_green,
            p_t=p_t,
            surrogate_snr=surrogate_snr,
            p_v=p_v,
            text_attack_mask=text_atk,
            vis_attack_mask=vis_atk,
            delta_text=float(tr_cfg.get("delta_text", 2.0)),
            soft_max_eta=float(tr_cfg.get("soft_max_eta", 2.0)),
            vis_target=float(tr_cfg.get("vis_target", 6.5)),
            joint_target=float(tr_cfg.get("joint_target", 5.5)),
            r_text_budget=r_text_img.squeeze(-1),
        )

        alpha, combined_grad = self.mgda.step_weights_and_grads(
            [loss_text, loss_vis, loss_rob], self.params
        )
        self.mgda.assign_flat_grad(self.params, combined_grad)
        torch.nn.utils.clip_grad_norm_(self.params, max_norm=1.0)
        self.optimizer.step()

        return {
            "loss_text": float(loss_text.item()),
            "loss_vis": float(loss_vis.item()),
            "loss_rob": float(loss_rob.item()),
            "alpha_text": float(alpha[0].item()),
            "alpha_vis": float(alpha[1].item()),
            "alpha_rob": float(alpha[2].item()),
            **rob_stats,
        }

    def fit(self, loader: DataLoader, epochs: int, save_path: str | Path) -> List[Dict[str, float]]:
        history: List[Dict[str, float]] = []
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, epochs + 1):
            agg: Dict[str, float] = {}
            steps = 0
            for batch in loader:
                metrics = self.train_step(batch)
                for k, v in metrics.items():
                    agg[k] = agg.get(k, 0.0) + v
                steps += 1
            epoch_metrics = {"epoch": float(epoch), **{k: v / max(1, steps) for k, v in agg.items()}}
            history.append(epoch_metrics)

        torch.save(self.selector.state_dict(), save_path)
        return history
