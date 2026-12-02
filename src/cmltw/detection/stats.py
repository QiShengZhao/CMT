import math
from typing import Sequence
import torch

from cmltw.watermark.key_manager import DualLayerKeyManager
from cmltw.watermark.text_injector import _green_mask_from_seed


def compute_text_z_score(
    token_ids: Sequence[int],
    key_manager: DualLayerKeyManager,
    vocab_size: int,
    gamma: float = 0.25,
) -> float:
    """Compute standardized green-list z-score Z_text using independent base key k_text."""
    if len(token_ids) < 2:
        return 0.0

    green_count = 0
    total = len(token_ids) - 1
    cpu = torch.device("cpu")
    for idx in range(1, len(token_ids)):
        prev_id = int(token_ids[idx - 1])
        cur_id = int(token_ids[idx])
        seed = key_manager.get_text_step_seed(prev_id)
        mask = _green_mask_from_seed(seed, vocab_size, gamma, cpu)
        if 0 <= cur_id < vocab_size and bool(mask[cur_id].item()):
            green_count += 1

    expected = gamma * total
    std = math.sqrt(total * gamma * (1.0 - gamma) + 1e-8)
    return (green_count - expected) / std


def compute_visual_ar_z_scores(
    vis_token_ids: Sequence[int],
    preceding_text: str,
    key_manager: DualLayerKeyManager,
    codebook_size: int,
    gamma: float = 0.25,
    seed_mode: str = "positional",
) -> tuple[float, float]:
    """
    Compute (Z_vis, Z_bind) for Track A discrete AR visual tokens:
      - Z_vis uses independent k_vis (survives text laundering)
      - Z_bind uses LSH-modulated k_bind (verifies cross-modal provenance)
    """
    total = len(vis_token_ids)
    if total == 0:
        return 0.0, 0.0

    lsh_sig = key_manager.compute_text_lsh(preceding_text)
    cpu = torch.device("cpu")
    vis_hits = 0
    bind_hits = 0

    start_idx = 1 if seed_mode == "contextual" else 0
    eff_total = total - start_idx
    if eff_total <= 0:
        return 0.0, 0.0

    for cell_idx in range(start_idx, total):
        tok_id = int(vis_token_ids[cell_idx])
        if not (0 <= tok_id < codebook_size):
            continue
        key_id = int(vis_token_ids[cell_idx - 1]) if seed_mode == "contextual" else cell_idx
        base_seed = key_manager.get_vis_base_seed(key_id)
        bind_seed = key_manager.get_vis_binding_seed(lsh_sig, key_id)
        if bool(_green_mask_from_seed(base_seed, codebook_size, gamma, cpu)[tok_id].item()):
            vis_hits += 1
        if bool(_green_mask_from_seed(bind_seed, codebook_size, gamma, cpu)[tok_id].item()):
            bind_hits += 1

    expected = gamma * eff_total
    std = math.sqrt(eff_total * gamma * (1.0 - gamma) + 1e-8)
    return (vis_hits - expected) / std, (bind_hits - expected) / std


def compute_visual_fm_z_scores(
    recovered_noise: torch.Tensor,
    preceding_text: str,
    key_manager: DualLayerKeyManager,
    orthogonal_channels: bool = False,
    bind_channel_frac: float = 0.375,
) -> tuple[float, float]:
    """
    Compute (Z_vis, Z_bind) for Track B Flow Matching / Diffusion via normalized correlation
    between recovered noise/residual and independent base pattern vs LSH-bound pattern.
    When orthogonal_channels=True, base and bind occupy disjoint latent channel subsets
    to eliminate cross-talk between provenance binding and independent visual detection.
    """
    x = recovered_noise.detach().float()
    if x.numel() == 0:
        return 0.0, 0.0

    lsh_sig = key_manager.compute_text_lsh(preceding_text)
    base_seed = key_manager.get_vis_base_seed(0)
    bind_seed = key_manager.get_vis_binding_seed(lsh_sig, 0)

    g_base = torch.Generator(device="cpu").manual_seed(base_seed & ((1 << 63) - 1))
    g_bind = torch.Generator(device="cpu").manual_seed(bind_seed & ((1 << 63) - 1))

    if orthogonal_channels and x.ndim == 4 and x.shape[1] >= 2:
        c = x.shape[1]
        c_bind = max(1, min(c - 1, int(round(c * bind_channel_frac))))
        c_base = c - c_bind
        x_base = x[:, :c_base].reshape(-1)
        x_bind = x[:, c_base:].reshape(-1)
        x_base = (x_base - x_base.mean()) / (x_base.std() + 1e-8)
        x_bind = (x_bind - x_bind.mean()) / (x_bind.std() + 1e-8)

        pat_base = torch.randn(x_base.numel(), generator=g_base, dtype=torch.float32).to(x.device)
        pat_bind = torch.randn(x_bind.numel(), generator=g_bind, dtype=torch.float32).to(x.device)
        z_vis = float((x_base * pat_base).sum().item() / math.sqrt(x_base.numel()))
        z_bind = float((x_bind * pat_bind).sum().item() / math.sqrt(x_bind.numel()))
        return z_vis, z_bind

    flat = x.reshape(-1)
    n = flat.numel()
    flat = (flat - flat.mean()) / (flat.std() + 1e-8)

    pat_base = torch.randn(n, generator=g_base, dtype=torch.float32).to(flat.device)
    pat_bind = torch.randn(n, generator=g_bind, dtype=torch.float32).to(flat.device)

    z_vis = float((flat * pat_base).sum().item() / math.sqrt(n))
    z_bind = float((flat * pat_bind).sum().item() / math.sqrt(n))
    return z_vis, z_bind


def compute_visual_fm_z_scores_sync(
    recovered_noise: torch.Tensor,
    preceding_text: str,
    key_manager: DualLayerKeyManager,
    orthogonal_channels: bool = True,
    bind_channel_frac: float = 0.375,
    area_scales: Sequence[float] = (1.0, 0.75, 0.50),
) -> tuple[float, float, int]:
    """
    Crop/shift-synchronized Flow Matching detector via multi-scale 2D valid cross-correlation.
    Tests candidate crop area scales (e.g., 1.0, 0.75, 0.50) and all valid integer spatial
    offsets (dy, dx) in latent space using fast conv2d, returning:
      (max_z_vis, max_z_bind, total_hypotheses_M)
    Callers should apply Šidák/Bonferroni correction over total_hypotheses_M to control FPR.
    """
    import torch.nn.functional as F

    x = recovered_noise.detach().float()
    if x.ndim != 4 or x.numel() == 0:
        return 0.0, 0.0, 1

    _, c, h, w = x.shape
    lsh_sig = key_manager.compute_text_lsh(preceding_text)
    base_seed = key_manager.get_vis_base_seed(0)
    bind_seed = key_manager.get_vis_binding_seed(lsh_sig, 0)

    g_base = torch.Generator(device="cpu").manual_seed(base_seed & ((1 << 63) - 1))
    g_bind = torch.Generator(device="cpu").manual_seed(bind_seed & ((1 << 63) - 1))

    if orthogonal_channels and c >= 2:
        c_bind = max(1, min(c - 1, int(round(c * bind_channel_frac))))
        c_base = c - c_bind
        x_base = x[:, :c_base]
        x_bind = x[:, c_base:]
    else:
        c_base = c_bind = c
        x_base = x_bind = x

    pat_base = torch.randn((1, c_base, h, w), generator=g_base, dtype=torch.float32).to(x.device)
    pat_bind = torch.randn((1, c_bind, h, w), generator=g_bind, dtype=torch.float32).to(x.device)

    best_z_vis = -1e9
    best_z_bind = -1e9
    total_m = 0

    for area in area_scales:
        lin = math.sqrt(float(area))
        ch = max(4, min(h, int(round(h * lin))))
        cw = max(4, min(w, int(round(w * lin))))

        xb = x_base if (ch == h and cw == w) else F.interpolate(x_base, size=(ch, cw), mode="bilinear", align_corners=False)
        xd = x_bind if (ch == h and cw == w) else F.interpolate(x_bind, size=(ch, cw), mode="bilinear", align_corners=False)

        xb = (xb - xb.mean()) / (xb.std() + 1e-8)
        xd = (xd - xd.mean()) / (xd.std() + 1e-8)

        corr_v = F.conv2d(pat_base, xb) / math.sqrt(float(c_base * ch * cw))
        corr_b = F.conv2d(pat_bind, xd) / math.sqrt(float(c_bind * ch * cw))

        total_m += int(corr_v.numel())
        cur_v = float(corr_v.max().item())
        cur_b = float(corr_b.max().item())
        if cur_v > best_z_vis:
            best_z_vis = cur_v
        if cur_b > best_z_bind:
            best_z_bind = cur_b

    return best_z_vis, best_z_bind, max(1, total_m)
