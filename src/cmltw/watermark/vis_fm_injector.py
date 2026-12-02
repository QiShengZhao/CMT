import torch

from cmltw.watermark.key_manager import DualLayerKeyManager


class VisualFMInjector:
    """Track B (AR + Flow Matching): spatially masked modulation on initial noise / velocity."""

    def __init__(
        self,
        key_manager: DualLayerKeyManager,
        gamma_vis: float = 0.25,
        coupling_ratio: float = 0.25,
        orthogonal_channels: bool = False,
        bind_channel_frac: float = 0.375,
    ) -> None:
        self.key_manager = key_manager
        self.gamma_vis = gamma_vis
        self.coupling_ratio = coupling_ratio
        self.orthogonal_channels = orthogonal_channels
        self.bind_channel_frac = bind_channel_frac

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
            pat_base = torch.randn((1, c_base, h, w), generator=g_base, dtype=torch.float32)
            pat_bind = torch.randn((1, c_bind, h, w), generator=g_bind, dtype=torch.float32)
            pattern = torch.cat([pat_base, pat_bind], dim=1).to(device=device, dtype=dtype)
        else:
            pat_base = torch.randn((1, c, h, w), generator=g_base, dtype=torch.float32).to(device=device, dtype=dtype)
            pat_bind = torch.randn((1, c, h, w), generator=g_bind, dtype=torch.float32).to(device=device, dtype=dtype)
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
