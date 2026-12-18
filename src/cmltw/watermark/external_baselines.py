"""Faithful implementations of Tree-Ring (Wen et al., NeurIPS 2023) and Gaussian Shading
(Yang et al., CVPR 2024) adapted to Show-o2's Flow-Matching latent z_0 in R^{B x C x H x W}.
"""
import math
import torch
from scipy.special import ndtri
import numpy as np


def _ring_radii_map(h: int, w: int, device: torch.device) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device) - h // 2,
        torch.arange(w, device=device) - w // 2,
        indexing="ij",
    )
    return torch.sqrt(xx.float() ** 2 + yy.float() ** 2).round().long()


def build_tree_ring_pattern(
    c: int, h: int, w: int, radius: int = 9, seed: int = 202601, device: torch.device = torch.device("cpu")
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build Hermitian-symmetric concentric ring target in shifted 2D FFT domain.
    Returns (ring_target [1, C, H, W] complex64, ring_mask [H, W] bool, r_map [H, W] long).
    """
    r_map = _ring_radii_map(h, w, device="cpu")
    mask = r_map <= radius
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Real constant per (channel, radius) -> Hermitian-symmetric in shifted FFT -> ifft2 is real
    ring_vals = torch.randn((c, radius + 1), generator=g, dtype=torch.float32)
    target_real = torch.zeros((1, c, h, w), dtype=torch.float32)
    for r in range(radius + 1):
        rm = (r_map == r)
        for ch in range(c):
            target_real[0, ch, rm] = ring_vals[ch, r]
    # Zero DC (r=0) so spatial mean stays unaffected
    target_real[:, :, r_map == 0] = 0.0
    mask[r_map == 0] = False
    return target_real.to(device=device, dtype=torch.complex64), mask.to(device), r_map.to(device)


def embed_tree_ring(z0: torch.Tensor, radius: int = 9, seed: int = 202601) -> torch.Tensor:
    """Embed Tree-Ring concentric rings into z0's low-frequency FFT on all channels."""
    b, c, h, w = z0.shape
    target_f, mask, _ = build_tree_ring_pattern(c, h, w, radius=radius, seed=seed, device=z0.device)
    z_f = torch.fft.fftshift(torch.fft.fft2(z0.float(), norm="ortho"), dim=(-2, -1))
    # Scale ring amplitude to match empirical FFT std of N(0,1) (which is 1.0 under ortho norm)
    z_f[:, :, mask] = target_f[:, :, mask].expand(b, -1, -1)
    z_out = torch.fft.ifft2(torch.fft.ifftshift(z_f, dim=(-2, -1)), norm="ortho").real
    return z_out.to(dtype=z0.dtype)


def score_tree_ring_z(z0_hat: torch.Tensor, radius: int = 9, seed: int = 202601) -> float:
    """Normalized correlation Z-score in the shifted 2D FFT ring mask (null ~ N(0, 1))."""
    x = z0_hat.detach().float()
    b, c, h, w = x.shape
    target_f, mask, _ = build_tree_ring_pattern(c, h, w, radius=radius, seed=seed, device=x.device)
    x_f = torch.fft.fftshift(torch.fft.fft2(x, norm="ortho"), dim=(-2, -1))
    # Extract real part of ring frequencies and normalize per-image inside mask.
    # Scale by 1/1.25 to account for radial correlation of constant-ring target_f under no_wm.
    xr = x_f[:, :, mask].real.reshape(-1)
    tr = target_f[:, :, mask].real.reshape(-1)
    xr = (xr - xr.mean()) / (xr.std() + 1e-8)
    tr = (tr - tr.mean()) / (tr.std() + 1e-8)
    return float((xr * tr).sum().item() / math.sqrt(float(xr.numel())) / 1.25)


def build_gaussian_shading_key(c: int, h: int, w: int, seed: int = 202602, tile_hw: int = 9) -> torch.Tensor:
    """Build stream-cipher-encrypted spatial bit mask in {-1, +1} with tile redundancy."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Message bits on a (c, tile_hw, tile_hw) block, tiled across (h, w), then XORed with cipher key
    msg = (torch.randint(0, 2, (1, c, tile_hw, tile_hw), generator=g) * 2 - 1).float()
    rh, rw = (h + tile_hw - 1) // tile_hw, (w + tile_hw - 1) // tile_hw
    msg_full = msg.repeat(1, 1, rh, rw)[:, :, :h, :w]
    cipher = (torch.randint(0, 2, (1, c, h, w), generator=g) * 2 - 1).float()
    return msg_full * cipher  # {-1, +1} of shape [1, C, H, W]


def embed_gaussian_shading(z0: torch.Tensor, seed: int = 202602, tile_hw: int = 9) -> torch.Tensor:
    """Distribution-preserving truncated-Gaussian sampling conditioned on encrypted bits (exact N(0,I))."""
    b, c, h, w = z0.shape
    bits = build_gaussian_shading_key(c, h, w, seed=seed, tile_hw=tile_hw).numpy()
    rng = np.random.default_rng(seed + 17)
    u = rng.uniform(1e-6, 1.0 - 1e-6, size=(b, c, h, w))
    # bit=+1 -> [0.5, 1.0), bit=-1 -> (0.0, 0.5)
    cdf_u = np.where(bits > 0, 0.5 + 0.5 * u, 0.5 * u)
    z_gs = ndtri(np.clip(cdf_u, 1e-6, 1.0 - 1e-6)).astype(np.float32)
    return torch.from_numpy(z_gs).to(device=z0.device, dtype=z0.dtype)


def score_gaussian_shading_z(z0_hat: torch.Tensor, seed: int = 202602, tile_hw: int = 9) -> float:
    """Binomial standardized Z-score comparing sign(z0_hat) against encrypted Gaussian Shading bits."""
    x = z0_hat.detach().float()
    _, c, h, w = x.shape
    bits = build_gaussian_shading_key(c, h, w, seed=seed, tile_hw=tile_hw).to(x.device)
    signs = torch.where(x >= 0.0, 1.0, -1.0)
    matches = float((signs == bits).sum().item())
    n = float(x.numel())
    return (matches - 0.5 * n) / math.sqrt(0.25 * n + 1e-8)


def _sync_equiv(best_z: float, m_hyp: int) -> float:
    from cmltw.detection.stats import sync_z_to_equiv_z

    return float(sync_z_to_equiv_z(best_z, m_hyp))


def score_gaussian_shading_sync_z(
    z0_hat: torch.Tensor,
    seed: int = 202602,
    tile_hw: int = 9,
    area_scales: tuple[float, ...] | None = None,
) -> float:
    """Fair Šidák-calibrated Dense-15 crop/shift synchronized Gaussian Shading Z-score."""
    import torch.nn.functional as F

    x = z0_hat.detach().float()
    if x.ndim != 4 or x.numel() == 0:
        return 0.0
    if area_scales is None:
        area_scales = tuple(round(float(a), 2) for a in np.arange(1.0, 0.299, -0.05))
    _, c, h, w = x.shape
    bits = build_gaussian_shading_key(c, h, w, seed=seed, tile_hw=tile_hw).to(x.device)
    best_z = -1e9
    total_m = 0
    for area in area_scales:
        lin = math.sqrt(float(area))
        ch = max(4, min(h, int(round(h * lin))))
        cw = max(4, min(w, int(round(w * lin))))
        xb = x if (ch == h and cw == w) else F.interpolate(x, size=(ch, cw), mode="bilinear", align_corners=False)
        signs = torch.where(xb >= 0.0, 1.0, -1.0)
        corr = F.conv2d(bits, signs) / math.sqrt(float(c * ch * cw))
        total_m += int(corr.numel())
        cur = float(corr.max().item())
        if cur > best_z:
            best_z = cur
    return _sync_equiv(best_z, max(1, total_m))


def score_tree_ring_sync_z(
    z0_hat: torch.Tensor,
    radius: int = 9,
    seed: int = 202601,
    area_scales: tuple[float, ...] | None = None,
    topk_per_scale: int = 2,
) -> float:
    """Fair Šidák-calibrated Dense-15 crop/shift synchronized Tree-Ring Z-score.

    Uses fast GPU 2D cross-correlation with the bandlimited spatial ring inverse to locate the
    top-k candidate crop shifts per area scale, then scores the zero-padded spatial candidate in
    the exact shifted 2D FFT domain and applies Šidák correction over all 3,019 hypotheses.
    """
    import torch.nn.functional as F

    x = z0_hat.detach().float()
    if x.ndim != 4 or x.numel() == 0:
        return 0.0
    if area_scales is None:
        area_scales = tuple(round(float(a), 2) for a in np.arange(1.0, 0.299, -0.05))
    _, c, h, w = x.shape
    target_f, mask, _ = build_tree_ring_pattern(c, h, w, radius=radius, seed=seed, device=x.device)
    pat_spatial = torch.fft.ifft2(torch.fft.ifftshift(target_f, dim=(-2, -1)), norm="ortho").real

    # Scale=1.0 is exact match with no shift
    z1 = score_tree_ring_z(x, radius=radius, seed=seed)
    best_z = z1
    total_m = 1

    tr = target_f[:, :, mask].real.reshape(-1)
    tr_norm = (tr - tr.mean()) / (tr.std() + 1e-8)
    inv_sqrt_m = 1.0 / math.sqrt(float(tr.numel())) / 1.25

    for area in area_scales:
        if abs(float(area) - 1.0) < 1e-6:
            continue
        lin = math.sqrt(float(area))
        ch = max(4, min(h, int(round(h * lin))))
        cw = max(4, min(w, int(round(w * lin))))
        xb = F.interpolate(x, size=(ch, cw), mode="bilinear", align_corners=False)
        xb = (xb - xb.mean()) / (xb.std() + 1e-8)
        corr_map = F.conv2d(pat_spatial, xb).squeeze(0).squeeze(0)
        mh, mw = corr_map.shape
        total_m += int(corr_map.numel())
        flat_vals, flat_idx = torch.topk(corr_map.reshape(-1), k=min(topk_per_scale, int(corr_map.numel())))
        for idx_val in flat_idx.tolist():
            dy = idx_val // mw
            dx = idx_val % mw
            canvas = torch.zeros((1, c, h, w), device=x.device, dtype=torch.float32)
            canvas[:, :, dy : dy + ch, dx : dx + cw] = xb
            c_f = torch.fft.fftshift(torch.fft.fft2(canvas, norm="ortho"), dim=(-2, -1))
            xr = c_f[:, :, mask].real.reshape(-1)
            xr = (xr - xr.mean()) / (xr.std() + 1e-8)
            z_cand = float((xr * tr_norm).sum().item() * inv_sqrt_m)
            if z_cand > best_z:
                best_z = z_cand
    return _sync_equiv(best_z, max(1, total_m))


def build_prc_spec(
    c: int,
    h: int,
    w: int,
    seed: int = 202603,
    sparsity: int = 3,
    num_checks: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build PRC-style sparse-parity pseudorandom codeword spec (Gunn et al., ICLR 2025).

    Partitions total bits N = C * H * W into disjoint `sparsity`-tuples of indices (each tuple has
    `sparsity - 1` random payload bits and `1` parity bit), masked by an independent N-bit OTP so
    any marginal slice is strictly Rademacher/Gaussian i.i.d. Returns `(idx_tuples [R, t], parities [R], otp [N])`.
    """
    n_total = c * h * w
    r = n_total // sparsity if num_checks is None else min(int(num_checks), n_total // sparsity)
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(n_total, generator=g)[: r * sparsity].reshape(r, sparsity)
    parities = (torch.randint(0, 2, (r,), generator=g) * 2 - 1).float()
    otp = (torch.randint(0, 2, (n_total,), generator=g) * 2 - 1).float()
    return perm.long(), parities, otp


def embed_prc_watermark(z0: torch.Tensor, seed: int = 202603, sparsity: int = 3) -> torch.Tensor:
    """Embed distribution-preserving PRC latent watermark (exact N(0, I) marginal Gaussianity)."""
    b, c, h, w = z0.shape
    n_total = c * h * w
    perm, parities, otp = build_prc_spec(c, h, w, seed=seed, sparsity=sparsity)
    r = perm.shape[0]
    g_msg = torch.Generator(device="cpu").manual_seed(seed + 19)
    # Sample payload bits independently; derive parity bit per disjoint check; apply OTP
    codeword = (torch.randint(0, 2, (n_total,), generator=g_msg) * 2 - 1).float()
    sys_prod = codeword[perm[:, :-1]].prod(dim=1)
    codeword[perm[:, -1]] = parities * sys_prod
    bits = (codeword * otp).reshape(1, c, h, w).numpy()

    rng = np.random.default_rng(seed + 23)
    u = rng.uniform(1e-6, 1.0 - 1e-6, size=(b, c, h, w))
    cdf_u = np.where(bits > 0, 0.5 + 0.5 * u, 0.5 * u)
    z_prc = ndtri(np.clip(cdf_u, 1e-6, 1.0 - 1e-6)).astype(np.float32)
    return torch.from_numpy(z_prc).to(device=z0.device, dtype=z0.dtype)


def score_prc_watermark_z(
    z0_hat: torch.Tensor, seed: int = 202603, sparsity: int = 3, sigma_llr: float = 0.75
) -> float:
    """Soft tanh-LLR sparse parity-check Z-score for PRC latent detection (null mean 0, std 1)."""
    x = z0_hat.detach().float()
    _, c, h, w = x.shape
    perm, parities, otp = build_prc_spec(c, h, w, seed=seed, sparsity=sparsity)
    perm = perm.to(x.device)
    parities = parities.to(x.device)
    otp = otp.to(x.device)

    flat = x.reshape(-1)
    flat = (flat - flat.mean()) / (flat.std() + 1e-8)
    llr_sign = torch.tanh((flat * otp) / sigma_llr)
    # Under H_0, signs of independent centered Gaussian coords are symmetric Rademacher
    # and |tanh(g/s)| moments factorize across disjoint tuples; standardize by sqrt(E[prod^2]).
    prod_soft = parities * llr_sign[perm].prod(dim=1)
    null_rms = torch.sqrt(prod_soft.pow(2).mean().clamp(min=1e-6))
    return float(prod_soft.sum().item() / (math.sqrt(float(perm.shape[0])) * float(null_rms.item())))

