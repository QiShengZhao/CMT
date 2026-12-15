import torch

from cmltw.watermark.key_manager import DualLayerKeyManager


def build_bitwise_bind_pattern(
    c_bind: int,
    h: int,
    w: int,
    lsh_sig: int,
    lsh_bits: int,
    key_manager: DualLayerKeyManager,
    device: torch.device,
) -> torch.Tensor:
    """Build bit-wise orthogonal sub-block binding pattern in {-1,+1}*N(0,1).

    Partitions the c_bind * h * w binding elements into `lsh_bits` equal-sized
    keyed-permuted subsets, flipping the sign of subset j according to bit j
    of `lsh_sig`. Flipping d bits preserves correlation ~(1 - 2d/lsh_bits) instead
    of collapsing to 0 under HMAC avalanche.
    """
    n_elem = int(c_bind) * int(h) * int(w)
    g_car = torch.Generator(device="cpu").manual_seed(key_manager.get_vis_bitwise_carrier_seed() & ((1 << 63) - 1))
    g_perm = torch.Generator(device="cpu").manual_seed(key_manager.get_vis_bitwise_perm_seed() & ((1 << 63) - 1))
    base_pat = torch.randn((n_elem,), generator=g_car, dtype=torch.float32)
    perm = torch.randperm(n_elem, generator=g_perm)
    signs = torch.tensor(
        [1.0 if ((lsh_sig >> j) & 1) else -1.0 for j in range(lsh_bits)],
        dtype=torch.float32,
    )
    bit_assign = torch.arange(n_elem, dtype=torch.long) % int(lsh_bits)
    pat = torch.empty_like(base_pat)
    pat[perm] = base_pat[perm] * signs[bit_assign]
    return pat.view(1, c_bind, h, w).to(device)


class VisualFMInjector:
    """Track B (AR + Flow Matching): spatially masked modulation on initial noise / velocity."""

    def __init__(
        self,
        key_manager: DualLayerKeyManager,
        gamma_vis: float = 0.25,
        coupling_ratio: float = 0.25,
        orthogonal_channels: bool = False,
        bind_channel_frac: float = 0.375,
        tile_size: int | None = None,
        bitwise_bind: bool = False,
    ) -> None:
        self.key_manager = key_manager
        self.gamma_vis = gamma_vis
        self.coupling_ratio = coupling_ratio
        self.orthogonal_channels = orthogonal_channels
        self.bind_channel_frac = bind_channel_frac
        self.tile_size = tile_size
        self.bitwise_bind = bitwise_bind

    def _sample_pattern(
        self,
        c: int,
        h: int,
        w: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        if self.tile_size is not None and self.tile_size > 0:
            p = int(self.tile_size)
            tile = torch.randn((1, c, p, p), generator=generator, dtype=torch.float32)
            rh = (h + p - 1) // p
            rw = (w + p - 1) // p
            return tile.repeat(1, 1, rh, rw)[:, :, :h, :w]
        return torch.randn((1, c, h, w), generator=generator, dtype=torch.float32)

    def build_watermark_pattern(
        self,
        shape: tuple[int, int, int, int],
        lsh_sig: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Generate spatial carrier pattern combining independent base key and LSH binding key."""
        b, c, h, w = shape
        base_seed = self.key_manager.get_vis_base_seed(0)
        bind_seed = self.key_manager.get_vis_binding_seed(lsh_sig, 0)

        g_base = torch.Generator(device="cpu").manual_seed(base_seed & ((1 << 63) - 1))
        g_bind = torch.Generator(device="cpu").manual_seed(bind_seed & ((1 << 63) - 1))

        if self.orthogonal_channels and c >= 2:
            c_bind = max(1, min(c - 1, int(round(c * self.bind_channel_frac))))
            c_base = c - c_bind
            pat_base = self._sample_pattern(c_base, h, w, g_base)
            if self.bitwise_bind:
                pat_bind = build_bitwise_bind_pattern(
                    c_bind, h, w, lsh_sig, self.key_manager.lsh_bits, self.key_manager, torch.device("cpu")
                )
            else:
                pat_bind = self._sample_pattern(c_bind, h, w, g_bind)
            pattern = torch.cat([pat_base, pat_bind], dim=1).to(device=device, dtype=dtype)
        else:
            pat_base = self._sample_pattern(c, h, w, g_base).to(device=device, dtype=dtype)
            pat_bind = self._sample_pattern(c, h, w, g_bind).to(device=device, dtype=dtype)
            # Variance-preserving combination when coupling_ratio in (0, 1)
            w_base = (1.0 - self.coupling_ratio)
            w_bind = self.coupling_ratio
            norm = (w_base ** 2 + w_bind ** 2) ** 0.5
            pattern = (w_base / norm) * pat_base + (w_bind / norm) * pat_bind
        return pattern.expand(b, -1, -1, -1)

    def modulate_velocity(
        self,
        velocity: torch.Tensor,
        p_v: torch.Tensor,
        lsh_sig: int,
    ) -> torch.Tensor:
        """Modulate Flow Matching velocity field or initial latent noise weighted by p_v(h, w)."""
        pattern = self.build_watermark_pattern(
            tuple(velocity.shape), lsh_sig=lsh_sig, device=velocity.device, dtype=velocity.dtype
        )
        return velocity + self.gamma_vis * p_v * pattern
