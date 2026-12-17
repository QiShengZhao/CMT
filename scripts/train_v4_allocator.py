"""Train full-capacity LatentAwareAllocator (~4.5M params) on RTX 5090 (>=20 GB VRAM).

Trains end-to-end through frozen Wan2.1 VAE decoder and VGG LPIPS with real differentiable
blur, random spatial crop [0.30, 0.75], white-box background erasure, and strict energy budget
regularization using the 1,600/500 Train/Val latent shards from Milestone 2.
"""
import argparse
import json
import math
import time
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.checkpoint import checkpoint

from cmltw.backbones.showo2_adapter import _SHOWO2_ROOT
from cmltw.selector.latent_allocator import LatentAwareAllocator


def _load_shards(cache_dir: Path, target_split: str) -> dict[str, torch.Tensor]:
    shards = sorted(cache_dir.glob("shard_*.pt"))
    if not shards:
        raise FileNotFoundError(f"No shards found in {cache_dir}")
    keys = ["x1_hat_mid", "v_cfg_mid", "cfg_sens", "tol_prior", "local_var_map", "z_clean_end"]
    buckets: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
    for sp_path in shards:
        sd = torch.load(sp_path, map_location="cpu", weights_only=True)
        idx = [i for i, sp in enumerate(sd["split"]) if sp == target_split]
        if not idx:
            continue
        idx_t = torch.tensor(idx, dtype=torch.long)
        for k in keys:
            buckets[k].append(sd[k][idx_t])
    return {k: torch.cat(buckets[k], dim=0) for k in keys}


def _weighted_ssim(img_a: torch.Tensor, img_b: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Differentiable foreground-weighted SSIM on images in [-1, 1]."""
    x = (img_a + 1.0) * 0.5
    y = (img_b + 1.0) * 0.5
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = F.avg_pool2d(x, 7, 1, 3)
    mu_y = F.avg_pool2d(y, 7, 1, 3)
    sig_x = (F.avg_pool2d(x * x, 7, 1, 3) - mu_x * mu_x).clamp_min(0.0)
    sig_y = (F.avg_pool2d(y * y, 7, 1, 3) - mu_y * mu_y).clamp_min(0.0)
    sig_xy = F.avg_pool2d(x * y, 7, 1, 3) - mu_x * mu_y
    ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2) + 1e-8
    )
    ssim_hw = ssim_map.mean(dim=1, keepdim=True)
    w = weight / weight.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
    return (w * ssim_hw).mean(dim=(1, 2, 3))


def _corr_z(lat: torch.Tensor, pat: torch.Tensor) -> torch.Tensor:
    """Per-sample standardized Z-score correlation [B]."""
    b = lat.shape[0]
    lf = lat.reshape(b, -1)
    pf = pat.reshape(b, -1)
    mu = lf.mean(dim=1, keepdim=True)
    sd = lf.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-6)
    lf_norm = (lf - mu) / sd
    return (lf_norm * pf).sum(dim=1) / math.sqrt(float(lf.shape[1]))


def _decode_vae_diff(vae, z_bf16: torch.Tensor, use_ckpt: bool = False) -> torch.Tensor:
    def _fn(z_in):
        return vae.model.decode(z_in.unsqueeze(2), vae.scale).squeeze(2)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if use_ckpt:
            out = checkpoint(_fn, z_bf16, use_reentrant=False)
        else:
            out = _fn(z_bf16)
    return out.float().clamp(-1.0, 1.0)


def _compute_batch_losses(
    allocator: LatentAwareAllocator,
    vae,
    lpips_fn,
    batch: tuple[torch.Tensor, ...],
    device: torch.device,
    use_ckpt: bool = False,
    gamma_vis: float = 0.25,
    c_base: int = 10,
    eval_mode: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    x1_hat, v_cfg, cfg_sens, tol_prior, lvar, z_clean = [t.to(device) for t in batch]
    b, c, h, w = z_clean.shape

    r_text = (
        torch.full((b, 1), 0.55, device=device, dtype=torch.float32)
        if eval_mode
        else (0.20 + 0.70 * torch.rand((b, 1), device=device, dtype=torch.float32))
    )
    p_v_total, p_spatial, gain = allocator(x1_hat, v_cfg, cfg_sens, tol_prior, lvar, r_text)

    if eval_mode:
        g_w = torch.Generator(device="cpu").manual_seed(98765)
        w_pat = torch.randn((b, c, h, w), generator=g_w, dtype=torch.float32).to(device)
        eps_inv = torch.randn((b, c, h, w), generator=g_w, dtype=torch.float32).to(device)
        eps_blur = torch.randn((b, c_base, h, w), generator=g_w, dtype=torch.float32).to(device) * 0.35
    else:
        w_pat = torch.randn((b, c, h, w), device=device, dtype=torch.float32)
        eps_inv = torch.randn((b, c, h, w), device=device, dtype=torch.float32)
        eps_blur = torch.randn((b, c_base, h, w), device=device, dtype=torch.float32) * 0.35

    # 1. Calibrated perceptual branch on synchronized 32x32 latent crop -> 256x256 RGB
    z_clean_f = z_clean.float()
    z_wm_vis = z_clean_f + 0.11 * p_v_total * w_pat
    p_sz = 32
    y_p = (h - p_sz) // 2 if eval_mode else int(torch.randint(0, h - p_sz + 1, (1,)).item())
    x_p = (w - p_sz) // 2 if eval_mode else int(torch.randint(0, w - p_sz + 1, (1,)).item())
    z_clean_p = z_clean[:, :, y_p : y_p + p_sz, x_p : x_p + p_sz]
    z_wm_p = z_wm_vis[:, :, y_p : y_p + p_sz, x_p : x_p + p_sz]
    cfg_p = cfg_sens[:, :, y_p : y_p + p_sz, x_p : x_p + p_sz]

    with torch.no_grad():
        img_clean = _decode_vae_diff(vae, z_clean_p.to(torch.bfloat16), use_ckpt=False)

    img_wm = _decode_vae_diff(vae, z_wm_p.to(torch.bfloat16), use_ckpt=use_ckpt)
    loss_lpips = lpips_fn(img_wm, img_clean).mean()

    cfg_up = F.interpolate(cfg_p.float(), size=img_clean.shape[-2:], mode="bilinear", align_corners=False)
    fg_w = 0.2 + 2.5 * cfg_up
    fg_w_norm = fg_w / fg_w.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
    fg_l1 = (fg_w_norm * (img_wm - img_clean).abs()).mean()
    fg_ssim = _weighted_ssim(img_wm, img_clean, fg_w_norm).mean()
    loss_fg = fg_l1 + 0.5 * (1.0 - fg_ssim)

    # 2. Realistic inversion-SNR robustness branch on full 54x54 latent
    z_rec = gamma_vis * p_v_total * w_pat[:, :c_base] + eps_inv[:, :c_base]
    w_base = w_pat[:, :c_base]

    z_blur = F.avg_pool2d(z_rec, kernel_size=3, stride=1, padding=1) + eps_blur
    z_full = _corr_z(z_blur, w_base)
    loss_full = F.relu(18.0 - z_full).mean()

    area = 0.50 if eval_mode else float(0.30 + 0.40 * torch.rand(1).item())
    lin = math.sqrt(area)
    ch = max(12, min(h, int(round(h * lin))))
    cw = max(12, min(w, int(round(w * lin))))
    y0 = (h - ch) // 2 if eval_mode else int(torch.randint(0, h - ch + 1, (1,)).item())
    x0 = (w - cw) // 2 if eval_mode else int(torch.randint(0, w - cw + 1, (1,)).item())
    zc = z_rec[:, :, y0 : y0 + ch, x0 : x0 + cw]
    wc = w_base[:, :, y0 : y0 + ch, x0 : x0 + cw]
    zc_rs = F.interpolate(
        F.interpolate(zc, scale_factor=0.75, mode="bilinear", align_corners=False),
        size=(ch, cw),
        mode="bilinear",
        align_corners=False,
    )
    z_crop = _corr_z(zc_rs, wc)
    loss_crop = F.relu(9.5 - z_crop).mean()

    q60 = torch.quantile(cfg_sens.float().view(b, -1), 0.60, dim=1, keepdim=True).view(b, 1, 1, 1)
    mask_fg = (cfg_sens.float() >= q60).float()
    z_bg_drop = _corr_z(z_rec * mask_fg, w_base)
    loss_bg_drop = F.relu(10.5 - z_bg_drop).mean()

    loss_budget = 18.0 * (gain.mean() - 1.0).pow(2) + 2.0 * F.relu(p_v_total.pow(2).mean() - 1.05).pow(2)

    total = (
        12.0 * loss_lpips
        + 4.0 * loss_fg
        + 0.30 * loss_full
        + 0.90 * loss_crop
        + 0.50 * loss_bg_drop
        + loss_budget
    )
    metrics = {
        "total": float(total.item()),
        "lpips": float(loss_lpips.item()),
        "fg_l1": float(fg_l1.item()),
        "fg_ssim": float(fg_ssim.item()),
        "z_full": float(z_full.mean().item()),
        "z_crop": float(z_crop.mean().item()),
        "z_bg_drop": float(z_bg_drop.mean().item()),
        "gain_mean": float(gain.mean().item()),
        "p_rms": float(p_v_total.pow(2).mean().sqrt().item()),
    }
    return total, metrics


def _probe_train_batch(
    allocator: LatentAwareAllocator,
    vae,
    lpips_fn,
    sample_batch_fn,
    device: torch.device,
) -> tuple[int, bool, float]:
    """Probe largest batch_size hitting [20.0, 22.8] GB reserved VRAM without shared-memory spill."""
    for use_ckpt in (False, True):
        best_bs = None
        best_res = 0.0
        candidates = (6, 8, 10, 12, 14, 16) if not use_ckpt else (10, 12, 14, 16, 18)
        for bs in candidates:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                batch = sample_batch_fn(bs)
                allocator.zero_grad(set_to_none=True)
                loss, _ = _compute_batch_losses(
                    allocator, vae, lpips_fn, batch, device, use_ckpt=use_ckpt, eval_mode=False
                )
                loss.backward()
                allocator.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                res_gb = torch.cuda.max_memory_reserved() / 1e9
                alloc_gb = torch.cuda.max_memory_allocated() / 1e9
                print(
                    f"  [Probe Train use_ckpt={use_ckpt}] bs={bs}: max_alloc={alloc_gb:.2f}GB, max_reserved={res_gb:.2f}GB",
                    flush=True,
                )
                if res_gb > 22.8:
                    print(f"  [Probe Train use_ckpt={use_ckpt}] bs={bs} exceeded 22.8GB guard, stopping", flush=True)
                    torch.cuda.empty_cache()
                    break
                best_bs, best_res = bs, res_gb
                if res_gb >= 20.0:
                    torch.cuda.empty_cache()
                    return best_bs, use_ckpt, best_res
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    print(f"  [Probe Train use_ckpt={use_ckpt}] bs={bs}: OOM", flush=True)
                    allocator.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    break
                raise
        if best_bs is not None and best_res >= 19.5:
            return best_bs, use_ckpt, best_res
    return 8, False, 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-dir", default="outputs/v4_scale")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    import sys
    if str(_SHOWO2_ROOT) not in sys.path:
        sys.path.insert(0, str(_SHOWO2_ROOT))
    from models import WanVAE  # type: ignore

    t_all = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda")

    v4 = Path(args.v4_dir)
    cache_dir = v4 / "cache"
    ckpt_dir = v4 / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    tr_data = _load_shards(cache_dir, "train")
    va_data = _load_shards(cache_dir, "val_cal")
    print(f"Loaded shards: train={len(tr_data['z_clean_end'])}, val={len(va_data['z_clean_end'])}", flush=True)

    tr_ds = TensorDataset(
        tr_data["x1_hat_mid"],
        tr_data["v_cfg_mid"],
        tr_data["cfg_sens"],
        tr_data["tol_prior"],
        tr_data["local_var_map"],
        tr_data["z_clean_end"],
    )
    va_ds = TensorDataset(
        va_data["x1_hat_mid"],
        va_data["v_cfg_mid"],
        va_data["cfg_sens"],
        va_data["tol_prior"],
        va_data["local_var_map"],
        va_data["z_clean_end"],
    )

    vae_path = str(_SHOWO2_ROOT / "Wan2.1_VAE.pth")
    vae = WanVAE(vae_pth=vae_path, dtype=torch.bfloat16, device=device)
    vae.model.eval()
    for p in vae.model.parameters():
        p.requires_grad_(False)

    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval()
    for p in lpips_fn.parameters():
        p.requires_grad_(False)

    allocator = LatentAwareAllocator(latent_channels=16, base_channels=80).to(device)
    print(f"LatentAwareAllocator trainable params: {allocator.count_parameters():,}", flush=True)

    def _sample_batch(bs: int):
        return tuple(tr_ds.tensors[i][:bs] for i in range(6))

    batch_size, use_ckpt, probed_gb = _probe_train_batch(allocator, vae, lpips_fn, _sample_batch, device)
    print(f"Selected batch_size={batch_size}, use_ckpt={use_ckpt} (probed peak_reserved={probed_gb:.2f} GB)", flush=True)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

    opt = torch.optim.AdamW(allocator.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_val_loss = float("inf")
    best_path = ckpt_dir / "latent_allocator_v4.pt"
    history = []

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        allocator.train()
        torch.cuda.reset_peak_memory_stats()
        tr_agg: dict[str, list[float]] = {}
        for batch in tr_loader:
            opt.zero_grad(set_to_none=True)
            loss, m = _compute_batch_losses(allocator, vae, lpips_fn, batch, device, use_ckpt=use_ckpt, eval_mode=False)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss encountered at epoch {ep}: {m}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(allocator.parameters(), max_norm=1.0)
            opt.step()
            for k, v in m.items():
                tr_agg.setdefault(k, []).append(v)
        sched.step()
        ep_peak_alloc = torch.cuda.max_memory_allocated() / 1e9
        ep_peak_res = torch.cuda.max_memory_reserved() / 1e9

        allocator.eval()
        va_agg: dict[str, list[float]] = {}
        with torch.no_grad():
            for batch in va_loader:
                _, vm = _compute_batch_losses(allocator, vae, lpips_fn, batch, device, use_ckpt=False, eval_mode=True)
                for k, v in vm.items():
                    va_agg.setdefault(k, []).append(v)

        tr_mean = {k: round(float(np.mean(v)), 5) for k, v in tr_agg.items()}
        va_mean = {k: round(float(np.mean(v)), 5) for k, v in va_agg.items()}
        rec = {
            "epoch": ep,
            "lr": round(float(opt.param_groups[0]["lr"]), 6),
            "peak_alloc_gb": round(ep_peak_alloc, 3),
            "peak_reserved_gb": round(ep_peak_res, 3),
            "train": tr_mean,
            "val": va_mean,
            "dt_s": round(time.time() - t_ep, 1),
        }
        history.append(rec)
        improved = va_mean["total"] < best_val_loss
        if improved:
            best_val_loss = va_mean["total"]
            torch.save(
                {
                    "state_dict": allocator.state_dict(),
                    "config": {
                        "latent_channels": 16,
                        "base_channels": 80,
                        "p_v_floor": allocator.p_v_floor,
                        "p_v_ceil": allocator.p_v_ceil,
                        "gain_min": allocator.gain_min,
                        "gain_max": allocator.gain_max,
                    },
                    "best_val": va_mean,
                    "epoch": ep,
                },
                best_path,
            )
        print(
            f"[Ep {ep:02d}/{args.epochs}] loss={tr_mean['total']:.4f}/{va_mean['total']:.4f} | "
            f"val_lpips={va_mean['lpips']:.4f} fg_ssim={va_mean['fg_ssim']:.4f} "
            f"z_crop50={va_mean['z_crop']:.2f} z_bgdrop={va_mean['z_bg_drop']:.2f} "
            f"gain={va_mean['gain_mean']:.3f} rms={va_mean['p_rms']:.3f} | "
            f"VRAM={ep_peak_res:.2f}GB ({rec['dt_s']}s){' *' if improved else ''}",
            flush=True,
        )

    out_log = {
        "params": allocator.count_parameters(),
        "batch_size": batch_size,
        "use_ckpt": use_ckpt,
        "best_val_loss": best_val_loss,
        "elapsed_s": round(time.time() - t_all, 1),
        "history": history,
    }
    (v4 / "allocator_train_log.json").write_text(json.dumps(out_log, indent=2), encoding="utf-8")
    print(f"[Allocator Training DONE] Best ckpt={best_path} in {out_log['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
