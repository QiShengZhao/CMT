import torch
import torch.nn as nn
import torch.nn.functional as F


class ResConvBlock(nn.Module):
    """Residual 3x3 convolution block with GroupNorm and GELU."""

    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        g = max(1, min(groups, channels))
        while channels % g != 0:
            g -= 1
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class SqueezeExcite(nn.Module):
    """Channel-wise squeeze-and-excitation block."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3))
        w = self.fc(w).unsqueeze(-1).unsqueeze(-1)
        return x * w


class LatentAwareAllocator(nn.Module):
    """Full-capacity (~4.5M param) latent-aware U-Net allocator for CM-LTW v4.

    Predicts both spatial intensity map `p_spatial` (unit L1 mean, floored at `p_v_floor`)
    and sample-wise scalar gain `gain` conditioned on Flow-Matching mid-step latent features
    (x1_hat, v_cfg, cfg_sens, tol_prior, local_var_map, r_text).
    """

    def __init__(
        self,
        latent_channels: int = 16,
        base_channels: int = 80,
        p_v_floor: float = 0.45,
        p_v_ceil: float = 2.50,
        gain_min: float = 0.75,
        gain_max: float = 1.38,
    ) -> None:
        super().__init__()
        in_ch = latent_channels * 2 + 4  # x1_hat (16) + v_cfg (16) + cfg_sens + tol_prior + local_var_map + r_text
        c1 = int(base_channels)
        c2 = c1 * 2
        c3 = c1 * 4

        self.in_ch = in_ch
        self.p_v_floor = float(p_v_floor)
        self.p_v_ceil = float(p_v_ceil)
        self.gain_min = float(gain_min)
        self.gain_max = float(gain_max)

        self.in_norm = nn.GroupNorm(1, in_ch)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c1, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, c1),
            nn.GELU(),
            ResConvBlock(c1),
            ResConvBlock(c1),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, c2),
            nn.GELU(),
            ResConvBlock(c2),
            ResConvBlock(c2),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, c3),
            nn.GELU(),
            ResConvBlock(c3),
            SqueezeExcite(c3, reduction=8),
        )

        self.up1_reduce = nn.Sequential(
            nn.Conv2d(c3 + c2, c2, kernel_size=1, bias=False),
            nn.GroupNorm(8, c2),
            nn.GELU(),
            ResConvBlock(c2),
        )
        self.up2_reduce = nn.Sequential(
            nn.Conv2d(c2 + c1, c1, kernel_size=1, bias=False),
            nn.GroupNorm(8, c1),
            nn.GELU(),
            ResConvBlock(c1),
        )

        self.spatial_head = nn.Sequential(
            nn.Conv2d(c1, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )

        # Bottleneck avg+max pool (2*c3) + [log1p_mean_var, std_var, r_text]
        self.gain_head = nn.Sequential(
            nn.Linear(2 * c3 + 3, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 1),
        )
        # Initialize heads near neutral uniform p_spatial=1 and gain~1.04
        nn.init.zeros_(self.spatial_head[-1].weight)
        nn.init.zeros_(self.spatial_head[-1].bias)
        nn.init.zeros_(self.gain_head[-1].weight)
        nn.init.zeros_(self.gain_head[-1].bias)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        x1_hat: torch.Tensor,
        v_cfg: torch.Tensor,
        cfg_sens: torch.Tensor,
        tol_prior: torch.Tensor,
        local_var_map: torch.Tensor,
        r_text: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, h, w = x1_hat.shape
        r_vec = r_text.float().view(b, 1)
        r_map = r_vec.view(b, 1, 1, 1).expand(b, 1, h, w)

        x = torch.cat(
            [
                x1_hat.float(),
                v_cfg.float(),
                cfg_sens.float(),
                tol_prior.float(),
                local_var_map.float(),
                r_map,
            ],
            dim=1,
        )
        x = self.in_norm(x)

        h54 = self.stem(x)
        h27 = self.down1(h54)
        h14 = self.down2(h27)

        u27 = F.interpolate(h14, size=h27.shape[-2:], mode="bilinear", align_corners=False)
        d27 = self.up1_reduce(torch.cat([u27, h27], dim=1))
        u54 = F.interpolate(d27, size=h54.shape[-2:], mode="bilinear", align_corners=False)
        d54 = self.up2_reduce(torch.cat([u54, h54], dim=1))

        s_logits = self.spatial_head(d54)
        p_raw = self.p_v_floor + (self.p_v_ceil - self.p_v_floor) * torch.sigmoid(s_logits)
        # Differentiable two-pass unit-mean L1 normalization with soft floor
        p_spatial = p_raw / p_raw.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)
        p_spatial = p_spatial.clamp(min=self.p_v_floor, max=self.p_v_ceil)
        p_spatial = p_spatial / p_spatial.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)

        b_avg = h14.mean(dim=(2, 3))
        b_max = h14.amax(dim=(2, 3))
        var_mean = local_var_map.float().mean(dim=(1, 2, 3)).unsqueeze(-1)
        var_std = local_var_map.float().std(dim=(1, 2, 3), unbiased=False).unsqueeze(-1)
        g_in = torch.cat([b_avg, b_max, var_mean, var_std, r_vec], dim=-1)
        g_logit = self.gain_head(g_in).squeeze(-1)
        gain = self.gain_min + (self.gain_max - self.gain_min) * torch.sigmoid(g_logit)

        p_v_total = gain.view(b, 1, 1, 1) * p_spatial
        return p_v_total, p_spatial, gain
