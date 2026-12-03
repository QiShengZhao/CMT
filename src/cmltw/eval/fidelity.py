from pathlib import Path
from typing import List
import numpy as np
from PIL import Image
import torch
from transformers import CLIPImageProcessor, CLIPModel, CLIPProcessor, CLIPTokenizerFast


def compute_psnr(img_a: Image.Image, img_b: Image.Image) -> float:
    """Compute PSNR (dB) between two RGB PIL images of the same size."""
    a = np.asarray(img_a.convert("RGB"), dtype=np.float64)
    b = np.asarray(img_b.convert("RGB").resize(img_a.size, Image.BICUBIC), dtype=np.float64)
    mse = float(np.mean((a - b) ** 2))
    if mse <= 1e-10:
        return 100.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


class CLIPScoreEvaluator:
    """Local offline CLIPScore evaluator reusing cached openai/clip-vit-base-patch32."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch32",
        device: str = "cuda",
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model = None

    def _resolve_local(self) -> str:
        hub = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{self.model_id.replace('/', '--')}" / "snapshots"
        if hub.exists():
            for s in sorted(hub.iterdir()):
                if (s / "config.json").exists():
                    return str(s)
        return self.model_id

    def load(self) -> None:
        self.processor = CLIPProcessor.from_pretrained(self.model_id)
        self.model = CLIPModel.from_pretrained(self.model_id).to(self.device).eval()

    @torch.inference_mode()
    def score_batch(self, images: List[Image.Image], texts: List[str], batch_size: int = 32) -> List[float]:
        """Return CLIPScore (100 * max(0, cos_sim)) for each (image, text) pair."""
        scores: List[float] = []
        for start in range(0, len(images), batch_size):
            imgs = images[start : start + batch_size]
            txts = texts[start : start + batch_size]
            inputs = self.processor(text=txts, images=imgs, return_tensors="pt", padding=True, truncation=True).to(self.device)
            out = self.model(**inputs)
            img_emb = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            txt_emb = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            cos = (img_emb * txt_emb).sum(dim=-1).clamp_min(0.0) * 100.0
            scores.extend([float(x) for x in cos.cpu().tolist()])
        return scores

    @torch.inference_mode()
    def image_sim_batch(
        self, imgs_a: List[Image.Image], imgs_b: List[Image.Image], batch_size: int = 32
    ) -> List[float]:
        """Return CLIP image-image cosine similarity (x100) between paired images."""
        scores: List[float] = []
        for start in range(0, len(imgs_a), batch_size):
            a_chunk = imgs_a[start : start + batch_size]
            b_chunk = imgs_b[start : start + batch_size]
            in_a = self.processor(images=a_chunk, return_tensors="pt").to(self.device)
            in_b = self.processor(images=b_chunk, return_tensors="pt").to(self.device)
            emb_a = self.model.get_image_features(**in_a)
            emb_b = self.model.get_image_features(**in_b)
            emb_a = emb_a / emb_a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            emb_b = emb_b / emb_b.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            cos = (emb_a * emb_b).sum(dim=-1).clamp_min(0.0) * 100.0
            scores.extend([float(x) for x in cos.cpu().tolist()])
        return scores

    @torch.inference_mode()
    def get_image_embeddings(self, images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
        """Return normalized 512-d CLIP image embeddings [N, 512] on CPU."""
        feats = []
        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            inputs = self.processor(images=chunk, return_tensors="pt").to(self.device)
            emb = self.model.get_image_features(**inputs)
            emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            feats.append(emb.float().cpu().numpy())
        return np.concatenate(feats, axis=0) if feats else np.zeros((0, 512), dtype=np.float32)

    def unload(self) -> None:
        del self.model
        del self.processor
        self.model = None
        self.processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
