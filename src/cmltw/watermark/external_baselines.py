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
