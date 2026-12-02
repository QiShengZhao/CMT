import io
from typing import Tuple
import numpy as np
from PIL import Image


def jpeg_compress(image: Image.Image, quality: int = 70) -> Image.Image:
    """Apply real JPEG lossy compression via in-memory buffer."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def center_or_random_crop(
    image: Image.Image,
    area_ratio: float = 0.75,
    seed: int = 42,
) -> Image.Image:
    """Randomly crop a sub-region of given area ratio and resize back to original size."""
    w, h = image.size
    scale = float(np.sqrt(area_ratio))
    cw, ch = max(1, int(w * scale)), max(1, int(h * scale))
    rng = np.random.default_rng(seed)
    x0 = int(rng.integers(0, max(1, w - cw + 1)))
    y0 = int(rng.integers(0, max(1, h - ch + 1)))
    cropped = image.crop((x0, y0, x0 + cw, y0 + ch))
    return cropped.resize((w, h), resample=Image.BICUBIC)


def add_gaussian_noise(
    image: Image.Image,
    sigma: float = 0.03,
    seed: int = 42,
) -> Image.Image:
    """Add zero-mean Gaussian pixel noise (sigma relative to [0, 1])."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    noisy = np.clip(arr + noise, 0.0, 1.0)
    return Image.fromarray((noisy * 255.0).round().astype(np.uint8))


def apply_image_attack(image: Image.Image, attack_name: str, seed: int = 42) -> Image.Image:
    if attack_name == "clean":
        return image.copy()
    if attack_name == "jpeg_70":
        return jpeg_compress(image, quality=70)
    if attack_name == "jpeg_50":
        return jpeg_compress(image, quality=50)
    if attack_name == "crop_75":
        return center_or_random_crop(image, area_ratio=0.75, seed=seed)
    if attack_name == "crop_50":
        return center_or_random_crop(image, area_ratio=0.50, seed=seed)
    if attack_name == "noise_03":
        return add_gaussian_noise(image, sigma=0.03, seed=seed)
    raise ValueError(f"Unknown image attack: {attack_name}")
