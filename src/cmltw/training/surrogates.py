from typing import Dict, Optional, Tuple
import torch
import torch.nn.functional as F


def compute_text_fidelity_loss(
    topk_probs: torch.Tensor,
    topk_is_green: torch.Tensor,
    v2t_attn: torch.Tensor,
    p_t: torch.Tensor,
    delta_text: float = 2.0,
    beta_text_attn: float = 2.0,
    entropy: Optional[torch.Tensor] = None,
    sharp_protect_weight: float = 1.5,
) -> torch.Tensor:
    """
    Differentiable KL divergence surrogate weighted by vision-to-text attention A_{t->v}.

    Args:
        topk_probs: [B, T, K] normalized top-K token probabilities.
        topk_is_green: [B, T, K] boolean mask indicating green-list tokens.
        v2t_attn: [B, T] normalized vision-to-text cross-modal attention.
        p_t: [B, T] continuous gating probabilities in (0, 1).
        entropy: optional [B, T] normalized token entropy; adds explicit protection on
            sharp factual/numeric tokens to avoid the KL paradox without budget locking.
    """
    probs = topk_probs.clamp_min(1e-8)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    log_probs = torch.log(probs)

    bias = p_t.unsqueeze(-1) * delta_text * topk_is_green.to(probs.dtype)
    wm_log_probs = F.log_softmax(log_probs + bias, dim=-1)

    kl_per_step = (probs * (log_probs - wm_log_probs)).sum(dim=-1)  # [B, T]
    weights = 1.0 + beta_text_attn * v2t_attn
    if entropy is not None:
        sharp_penalty = sharp_protect_weight * (p_t ** 2) * (1.0 - entropy).clamp_min(0.0)
        return (weights * (kl_per_step + sharp_penalty)).mean()
    return (weights * kl_per_step).mean()


def compute_visual_fidelity_loss(
    spatial_mask: torch.Tensor,
    p_v: torch.Tensor,
    delta_vis: float = 2.0,
    beta_vis_mask: float = 2.0,
) -> torch.Tensor:
    """
    Differentiable visual distortion surrogate weighted by spatial sensitivity M_hat_v.

    Args:
        spatial_mask: [B, 1, H, W] sensitivity mask M_hat_v in [0, 1].
        p_v: [B, 1, H, W] visual gating probabilities in (0, 1).
    """
    weights = 1.0 + beta_vis_mask * spatial_mask
    drift = (p_v * delta_vis) ** 2
    return (weights * drift).mean()


def sample_asymmetric_mask(
    batch_size: int,
    text_len: int,
    vis_hw: Tuple[int, int],
    device: torch.device,
    probs: Tuple[float, float, float] = (0.34, 0.33, 0.33),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sample differentiable asymmetric attack masks A_tilde per batch item:
      0: clean (both intact)
      1: drop_text (heavy paraphrasing / truncation -> attenuate text weights)
      2: degrade_vis (crop / JPEG -> mask random visual patches)
    """
    h, w = vis_hw
    text_mask = torch.ones(batch_size, text_len, device=device)
    vis_mask = torch.ones(batch_size, 1, h, w, device=device)

    mode_probs = torch.tensor(probs, device=device, dtype=torch.float32)
    modes = torch.multinomial(mode_probs, num_samples=batch_size, replacement=True)

    for i in range(batch_size):
        mode = int(modes[i].item())
        if mode == 1:
            # Simulate heavy paraphrasing surviving only 5-15% of text signal
            keep_ratio = 0.05 + 0.10 * torch.rand(1, device=device).item()
            text_mask[i] *= keep_ratio
        elif mode == 2:
            # Simulate strong spatial crop / heavy compression wiping out 90%+ of discrete AR visual signal
            drop = (torch.rand(1, h, w, device=device) > 0.85).to(torch.float32)
            vis_mask[i] = vis_mask[i] * (0.02 + 0.98 * drop)

    return text_mask, vis_mask


def compute_robust_detection_loss(
    topk_probs: torch.Tensor,
    topk_is_green: torch.Tensor,
    p_t: torch.Tensor,
    surrogate_snr: torch.Tensor,
    p_v: torch.Tensor,
    text_attack_mask: torch.Tensor,
    vis_attack_mask: torch.Tensor,
    gamma: float = 0.25,
    delta_text: float = 2.0,
    soft_max_eta: float = 2.0,
    vis_target: float = 6.5,
    joint_target: float = 5.5,
    r_text_budget: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Differentiable surrogate Max-Stouffer detection loss under asymmetric masking A_tilde.
    """
    # Surrogate text z-score from expected green probability gain
    probs = topk_probs.clamp_min(1e-8)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    log_probs = torch.log(probs)
    bias = p_t.unsqueeze(-1) * delta_text * topk_is_green.to(probs.dtype)
    wm_probs = F.softmax(log_probs + bias, dim=-1)

    green_prob = (wm_probs * topk_is_green.to(probs.dtype)).sum(dim=-1)  # [B, T]
    masked_green = green_prob * text_attack_mask
    eff_t = text_attack_mask.sum(dim=-1).clamp_min(1.0)
    z_text_tilde = (masked_green.sum(dim=-1) - gamma * eff_t) / torch.sqrt(
        eff_t * gamma * (1.0 - gamma) + 1e-6
    )

    # Surrogate visual z-score from spatial SNR & gating
    vis_signal = p_v * surrogate_snr * vis_attack_mask
    eff_hw = vis_attack_mask.sum(dim=(-3, -2, -1)).clamp_min(1.0)
    z_vis_tilde = vis_signal.sum(dim=(-3, -2, -1)) / torch.sqrt(eff_hw + 1e-6)

    # Surrogate joint Stouffer score
    z_joint_tilde = (z_text_tilde + z_vis_tilde) / (2.0 ** 0.5)

    stacked = torch.stack([z_text_tilde, z_vis_tilde, z_joint_tilde], dim=-1)  # [B, 3]
    soft_max_z = torch.logsumexp(soft_max_eta * stacked, dim=-1) / soft_max_eta
    # Scale per-modality standalone target by surviving fraction under A_tilde
    text_keep = text_attack_mask.mean(dim=-1)
    vis_keep = vis_attack_mask.mean(dim=(-3, -2, -1))
    if r_text_budget is not None:
        vis_target_eff = vis_target * (1.25 - 0.65 * r_text_budget.detach().clamp(0.0, 1.0))
    else:
        vis_target_eff = vis_target
    loss = (
        F.relu(3.0 * text_keep - z_text_tilde).mean()
        + F.relu(vis_target_eff * vis_keep - z_vis_tilde).mean()
        + F.relu(joint_target - soft_max_z).mean()
    )

    stats = {
        "z_text_tilde": float(z_text_tilde.mean().detach().item()),
        "z_vis_tilde": float(z_vis_tilde.mean().detach().item()),
        "z_joint_tilde": float(z_joint_tilde.mean().detach().item()),
        "p_t_mean": float(p_t.mean().detach().item()),
        "p_v_mean": float(p_v.mean().detach().item()),
    }
    return loss, stats
