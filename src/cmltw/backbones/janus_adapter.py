import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

# Ensure third_party/Janus is importable
_JANUS_ROOT = Path(__file__).resolve().parents[3] / "third_party" / "Janus"
if _JANUS_ROOT.exists() and str(_JANUS_ROOT) not in sys.path:
    sys.path.insert(0, str(_JANUS_ROOT))

from cmltw.backbones.base import UnifiedBackboneAdapter
from cmltw.selector.network import CrossModalSelector
from cmltw.types import TextStepSignals
from cmltw.watermark.key_manager import DualLayerKeyManager
from cmltw.watermark.text_injector import TextWatermarkInjector, _green_mask_from_seed
from cmltw.watermark.vis_ar_injector import VisualARInjector


class JanusProAdapter(UnifiedBackboneAdapter):
    """Track A Adapter wrapping DeepSeek Janus-Pro-1B (Discrete AR unified model)."""

    def __init__(
        self,
        model_path: str = "deepseek-ai/Janus-Pro-1B",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.model_path = model_path
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.processor = None
        self.tokenizer = None
        self.model = None
        self.vocab_size = 102400
        self.codebook_size = 16384

    def _resolve_local_snapshot(self) -> str:
        p = Path(self.model_path)
        if p.exists():
            return str(p)
        hub_cache = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{self.model_path.replace('/', '--')}" / "snapshots"
        if hub_cache.exists():
            for snap in sorted(hub_cache.iterdir()):
                if (snap / "pytorch_model.bin").exists() or (snap / "model.safetensors").exists():
                    return str(snap)
        return self.model_path

    def load(self, eager_attention: bool = False, load_in_4bit: bool = False) -> None:
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        from janus.models import VLChatProcessor  # type: ignore

        resolved = self._resolve_local_snapshot()
        self.processor = VLChatProcessor.from_pretrained(resolved, local_files_only=True)
        self.tokenizer = self.processor.tokenizer

        load_kwargs = {
            "trust_remote_code": True,
            "local_files_only": True,
            "torch_dtype": self.dtype,
        }
        if eager_attention:
            load_kwargs["attn_implementation"] = "eager"
        if load_in_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=self.dtype,
                bnb_4bit_quant_type="nf4",
            )
            load_kwargs["device_map"] = "auto"

        self.model = AutoModelForCausalLM.from_pretrained(resolved, **load_kwargs)
        if eager_attention and hasattr(self.model, "language_model"):
            self.model.language_model.config._attn_implementation = "eager"
        if not load_in_4bit:
            self.model = self.model.to(self.dtype).to(self.device)
        else:
            # Align non-quantized VQ-VAE and vision heads with compute dtype (bfloat16)
            self.model.gen_vision_model = self.model.gen_vision_model.to(self.dtype)
            self.model.gen_head = self.model.gen_head.to(self.dtype)
            self.model.gen_aligner = self.model.gen_aligner.to(self.dtype)
            self.model.gen_embed = self.model.gen_embed.to(self.dtype)
        self.model = self.model.eval()
        self.vocab_size = int(self.model.language_model.lm_head.out_features)

    def extract_text_signals(
        self,
        logits: torch.Tensor,
        cross_attentions: Optional[torch.Tensor],
        r_text: float,
        r_vis: float,
        step_ratio: float,
    ) -> TextStepSignals:
        probs = F.softmax(logits.float(), dim=-1)
        log_probs = torch.log(probs.clamp_min(1e-12))
        entropy = -(probs * log_probs).sum(dim=-1, keepdim=True)
        norm_entropy = (entropy / float(np.log(self.vocab_size))).clamp(0.0, 1.0)

        b = logits.shape[0]
        if cross_attentions is not None:
            v2t = cross_attentions.mean(dim=-1, keepdim=True).clamp(0.0, 1.0)
        else:
            v2t = torch.zeros((b, 1), device=logits.device, dtype=torch.float32)

        return TextStepSignals(
            entropy=norm_entropy,
            v2t_attention=v2t,
            r_text=torch.full((b, 1), r_text, device=logits.device, dtype=torch.float32),
            r_vis=torch.full((b, 1), r_vis, device=logits.device, dtype=torch.float32),
            step_ratio=torch.full((b, 1), step_ratio, device=logits.device, dtype=torch.float32),
        )

    def extract_visual_priors(
        self,
        model_intermediates: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tol = model_intermediates["tolerance_prior"]
        p2g = model_intermediates["prompt2grid_attn"]
        return tol, p2g

    @torch.inference_mode()
    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_p: float = 0.95,
        mode: str = "no_wm",
        text_injector: Optional[TextWatermarkInjector] = None,
        ltw_entropy_thresh: float = 0.35,
        selector: Optional[CrossModalSelector] = None,
        r_vis_init: float = 0.5,
    ) -> Tuple[str, List[int], List[float]]:
        """
        Generate text tokens with optional watermarking:
          - no_wm: unwatermarked baseline
          - static: uniform green-list bias (p_t = 1.0)
          - ltw_entropy: selective bias only when normalized token entropy >= ltw_entropy_thresh
          - cm_ltw: dynamic cross-modal selector g_theta(H_t, A_{t->v}, r_text, r_vis)
        """
        conversation = [
            {"role": "User", "content": prompt},
            {"role": "Assistant", "content": ""},
        ]
        sft_prompt = self.processor.apply_sft_template_for_multi_turn_prompts(
            conversations=conversation,
            sft_format=self.processor.sft_format,
            system_prompt="",
        )
        input_ids = self.tokenizer.encode(sft_prompt)
        prompt_len = len(input_ids)
        ids_tensor = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        inputs_embeds = self.model.language_model.get_input_embeddings()(ids_tensor)

        generated: List[int] = []
        entropies: List[float] = []
        past_kv = None
        eos_id = self.tokenizer.eos_token_id
        prev_tok = input_ids[-1]
        use_attn = (mode == "cm_ltw")
        r_text_sum = 0.0

        for step in range(max_new_tokens):
            out = self.model.language_model.model(
                inputs_embeds=inputs_embeds,
                use_cache=True,
                past_key_values=past_kv,
                output_attentions=use_attn,
            )
            past_kv = out.past_key_values
            logits = self.model.language_model.lm_head(out.last_hidden_state[:, -1, :]).float()

            probs_raw = F.softmax(logits, dim=-1)
            ent = float(-(probs_raw * torch.log(probs_raw.clamp_min(1e-12))).sum().item())
            norm_ent = ent / float(np.log(self.vocab_size))
            entropies.append(norm_ent)

            if mode == "static" and text_injector is not None:
                logits = text_injector.apply_logit_bias(
                    logits, prev_token_id=prev_tok, p_t=torch.tensor([[1.0]], device=self.device)
                )
            elif mode == "ltw_entropy" and text_injector is not None:
                p_t = 1.0 if norm_ent >= ltw_entropy_thresh else 0.0
                if p_t > 0.0:
                    logits = text_injector.apply_logit_bias(
                        logits, prev_token_id=prev_tok, p_t=torch.tensor([[p_t]], device=self.device)
                    )
            elif mode == "cm_ltw" and text_injector is not None and selector is not None:
                # Aggregate last-4-layer attention on prompt context as grounding proxy A_{t->v}
                last4 = torch.stack([a[:, :, -1, :prompt_len].float() for a in out.attentions[-4:]], dim=0)
                attn_max = float(last4.mean(dim=(0, 2)).max().item())
                r_text_cur = r_text_sum / float(step + 1)
                sig = TextStepSignals(
                    entropy=torch.tensor([[norm_ent]], device=self.device, dtype=torch.float32),
                    v2t_attention=torch.tensor([[min(1.0, attn_max * 4.0)]], device=self.device, dtype=torch.float32),
                    r_text=torch.tensor([[r_text_cur]], device=self.device, dtype=torch.float32),
                    r_vis=torch.tensor([[r_vis_init]], device=self.device, dtype=torch.float32),
                    step_ratio=torch.tensor([[float(step) / float(max(1, max_new_tokens - 1))]], device=self.device, dtype=torch.float32),
                )
                p_t_tensor = selector.forward_text(sig)
                r_text_sum += float(p_t_tensor.item())
                logits = text_injector.apply_logit_bias(logits, prev_token_id=prev_tok, p_t=p_t_tensor)

            scaled = logits / max(temperature, 1e-5)
            sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            remove_mask = cum_probs > top_p
            remove_mask[:, 1:] = remove_mask[:, :-1].clone()
            remove_mask[:, 0] = False
            sorted_logits[remove_mask] = float("-inf")
            probs = F.softmax(sorted_logits, dim=-1)
            sampled_sorted = torch.multinomial(probs, num_samples=1)
            next_tok = int(sorted_indices.gather(-1, sampled_sorted).item())

            if next_tok == eos_id:
                break
            generated.append(next_tok)
            prev_tok = next_tok
            next_tensor = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
            inputs_embeds = self.model.language_model.get_input_embeddings()(next_tensor)

        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return text, generated, entropies

    @torch.inference_mode()
    def generate_image(
        self,
        image_prompt: str,
        preceding_text: str = "",
        cfg_weight: float = 5.0,
        temperature: float = 1.0,
        image_token_num: int = 576,
        img_size: int = 384,
        patch_size: int = 16,
        mode: str = "no_wm",
        vis_injector: Optional[VisualARInjector] = None,
        key_manager: Optional[DualLayerKeyManager] = None,
    ) -> Tuple[Image.Image, List[int]]:
        """Generate a single 384x384 image via Janus-Pro discrete visual AR stream."""
        conversation = [
            {"role": "User", "content": image_prompt},
            {"role": "Assistant", "content": ""},
        ]
        sft_format = self.processor.apply_sft_template_for_multi_turn_prompts(
            conversations=conversation,
            sft_format=self.processor.sft_format,
            system_prompt="",
        )
        prompt = sft_format + self.processor.image_start_tag
        input_ids = torch.LongTensor(self.tokenizer.encode(prompt))

        tokens = torch.zeros((2, len(input_ids)), dtype=torch.int, device=self.device)
        tokens[0, :] = input_ids
        tokens[1, :] = input_ids
        tokens[1, 1:-1] = self.processor.pad_id

        inputs_embeds = self.model.language_model.get_input_embeddings()(tokens)
        generated_tokens = torch.zeros((1, image_token_num), dtype=torch.int, device=self.device)

        lsh_sig = key_manager.compute_text_lsh(preceding_text) if key_manager is not None else 0
        past_kv = None

        for i in range(image_token_num):
            outputs = self.model.language_model.model(
                inputs_embeds=inputs_embeds,
                use_cache=True,
                past_key_values=past_kv,
            )
            past_kv = outputs.past_key_values
            hidden_states = outputs.last_hidden_state
            logits = self.model.gen_head(hidden_states[:, -1, :]).float()
            logit_cond = logits[0:1, :]
            logit_uncond = logits[1:2, :]
            logits_cfg = logit_uncond + cfg_weight * (logit_cond - logit_uncond)

            if mode in ("static", "ltw_entropy") and vis_injector is not None:
                logits_cfg = vis_injector.apply_logit_bias(
                    logits_cfg,
                    cell_idx=i,
                    p_v_cell=torch.tensor([[1.0]], device=self.device),
                    lsh_sig=lsh_sig,
                )

            probs = torch.softmax(logits_cfg / max(temperature, 1e-5), dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated_tokens[:, i] = next_token.squeeze(dim=-1)

            paired = torch.cat([next_token, next_token], dim=1).view(-1)
            img_embeds = self.model.prepare_gen_img_embeds(paired)
            inputs_embeds = img_embeds.unsqueeze(dim=1)

        dec = self.model.gen_vision_model.decode_code(
            generated_tokens.to(dtype=torch.int),
            shape=[1, 8, img_size // patch_size, img_size // patch_size],
        )
        dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
        dec = np.clip((dec + 1.0) / 2.0 * 255.0, 0, 255).astype(np.uint8)
        img = Image.fromarray(dec[0])
        return img, generated_tokens[0].cpu().tolist()

    @torch.inference_mode()
    def generate_image_batch(
        self,
        image_prompts: List[str],
        preceding_texts: List[str],
        modes: List[str],
        cfg_weight: float = 5.0,
        temperature: float = 1.0,
        image_token_num: int = 576,
        img_size: int = 384,
        patch_size: int = 16,
        vis_injector: Optional[VisualARInjector] = None,
        key_manager: Optional[DualLayerKeyManager] = None,
        vis_seed_mode: str = "positional",
        selector: Optional[CrossModalSelector] = None,
        r_text_list: Optional[List[float]] = None,
    ) -> List[Tuple[Image.Image, List[int]]]:
        """Batched image generation (2*B CFG batch) to maximize GPU memory & compute utilization."""
        b = len(image_prompts)
        assert len(preceding_texts) == b and len(modes) == b

        encoded_list: List[List[int]] = []
        for p in image_prompts:
            conversation = [
                {"role": "User", "content": p},
                {"role": "Assistant", "content": ""},
            ]
            sft_format = self.processor.apply_sft_template_for_multi_turn_prompts(
                conversations=conversation,
                sft_format=self.processor.sft_format,
                system_prompt="",
            )
            encoded_list.append(self.tokenizer.encode(sft_format + self.processor.image_start_tag))

        max_len = max(len(ids) for ids in encoded_list)
        pad_id = self.processor.pad_id
        tokens = torch.full((2 * b, max_len), pad_id, dtype=torch.long, device=self.device)
        attn_mask = torch.zeros((2 * b, max_len), dtype=torch.long, device=self.device)

        for idx, ids in enumerate(encoded_list):
            start = max_len - len(ids)
            t_ids = torch.tensor(ids, dtype=torch.long, device=self.device)
            # cond at 2*idx
            tokens[2 * idx, start:] = t_ids
            attn_mask[2 * idx, start:] = 1
            # uncond at 2*idx + 1 (keep BOS and image_start_tag, pad middle)
            tokens[2 * idx + 1, start] = t_ids[0]
            tokens[2 * idx + 1, -1] = t_ids[-1]
            attn_mask[2 * idx + 1, start:] = 1

        inputs_embeds = self.model.language_model.get_input_embeddings()(tokens)
        generated_tokens = torch.zeros((b, image_token_num), dtype=torch.int, device=self.device)

        lsh_sigs = [
            key_manager.compute_text_lsh(txt) if key_manager is not None else 0
            for txt in preceding_texts
        ]
        past_kv = None
        need_cm_ltw = any(m == "cm_ltw" for m in modes)
        num_layers = len(self.model.language_model.model.layers)
        mid_start, mid_end = num_layers // 3, (2 * num_layers) // 3
        log_c = float(np.log(self.codebook_size))
        cached_p2g = torch.full((b,), 0.5, device=self.device, dtype=torch.float32)

        for i in range(image_token_num):
            need_step_attn = need_cm_ltw and (i % 8 == 0)
            outputs = self.model.language_model.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
                use_cache=True,
                past_key_values=past_kv,
                output_attentions=need_step_attn,
            )
            past_kv = outputs.past_key_values
            logits = self.model.gen_head(outputs.last_hidden_state[:, -1, :]).float()
            logit_cond = logits[0::2, :]
            logit_uncond = logits[1::2, :]
            logits_cfg = logit_uncond + cfg_weight * (logit_cond - logit_uncond)

            if need_step_attn:
                # Middle-layer Prompt-to-Grid attention for true spatial foreground/text sensitivity
                mid_attn = torch.stack(
                    [a[0::2, :, -1, :max_len].float().sum(dim=-1).mean(dim=-1) for a in outputs.attentions[mid_start:mid_end]],
                    dim=0,
                ).mean(dim=0)  # [B]
                cached_p2g = mid_attn.clamp(0.0, 1.0)

            if vis_injector is not None:
                if need_cm_ltw:
                    probs_cur = torch.softmax(logits_cfg, dim=-1)
                    ent_cur = -(probs_cur * torch.log(probs_cur.clamp_min(1e-12))).sum(dim=-1) / log_c  # [B]
                    # True per-cell causal spatial gating: suppress low-entropy & high prompt-attention cells
                    spatial_gate = torch.sigmoid(4.0 * (ent_cur - 0.35) - 2.0 * (cached_p2g - 0.5)).clamp(0.05, 0.98)

                for idx in range(b):
                    if modes[idx] in ("static", "ltw_entropy", "cm_ltw"):
                        prev_v = int(generated_tokens[idx, i - 1].item()) if i > 0 else 0
                        p_cell = (
                            spatial_gate[idx : idx + 1].unsqueeze(-1)
                            if modes[idx] == "cm_ltw"
                            else torch.tensor([[1.0]], device=self.device)
                        )
                        logits_cfg[idx : idx + 1] = vis_injector.apply_logit_bias(
                            logits_cfg[idx : idx + 1],
                            cell_idx=i,
                            p_v_cell=p_cell,
                            lsh_sig=lsh_sigs[idx],
                            prev_vis_token=prev_v,
                            seed_mode=vis_seed_mode,
                        )

            probs = torch.softmax(logits_cfg / max(temperature, 1e-5), dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # [B, 1]
            generated_tokens[:, i] = next_token.squeeze(dim=-1)

            paired = torch.cat([next_token, next_token], dim=1).view(-1)  # [2*B]
            img_embeds = self.model.prepare_gen_img_embeds(paired)
            inputs_embeds = img_embeds.unsqueeze(dim=1)
            attn_mask = torch.cat(
                [attn_mask, torch.ones((2 * b, 1), dtype=torch.long, device=self.device)],
                dim=1,
            )

        dec = self.model.gen_vision_model.decode_code(
            generated_tokens.to(dtype=torch.int),
            shape=[b, 8, img_size // patch_size, img_size // patch_size],
        )
        dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
        dec = np.clip((dec + 1.0) / 2.0 * 255.0, 0, 255).astype(np.uint8)
        results: List[Tuple[Image.Image, List[int]]] = []
        for idx in range(b):
            results.append((Image.fromarray(dec[idx]), generated_tokens[idx].cpu().tolist()))
        return results

    @torch.inference_mode()
    def encode_image_tokens(self, image: Image.Image, img_size: int = 384) -> List[int]:
        """Re-encode a (potentially attacked) RGB PIL image back into discrete VQ codebook indices."""
        resized = image.convert("RGB").resize((img_size, img_size), resample=Image.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = arr * 2.0 - 1.0  # [-1, 1]
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=self.device, dtype=self.dtype)
        _, _, info = self.model.gen_vision_model.encode(tensor)
        indices = info[2].view(-1).cpu().tolist()
        return [int(x) for x in indices]

    @torch.inference_mode()
    def extract_cache_sample(
        self,
        text_prompt: str,
        image_prompt: str,
        key_manager: DualLayerKeyManager,
        max_text_tokens: int = 64,
        topk: int = 64,
        gamma: float = 0.25,
        grid_hw: Tuple[int, int] = (24, 24),
    ) -> Dict[str, torch.Tensor]:
        """Single-pass offline feature extraction for selector MGDA training."""
        # 1. Text stream cache
        conv_txt = [
            {"role": "User", "content": text_prompt},
            {"role": "Assistant", "content": ""},
        ]
        sft_txt = self.processor.apply_sft_template_for_multi_turn_prompts(
            conversations=conv_txt, sft_format=self.processor.sft_format, system_prompt=""
        )
        txt_ids = self.tokenizer.encode(sft_txt)
        prompt_len = len(txt_ids)
        ids_tensor = torch.tensor([txt_ids], dtype=torch.long, device=self.device)
        inputs_embeds = self.model.language_model.get_input_embeddings()(ids_tensor)

        ent_list: List[float] = []
        v2t_list: List[float] = []
        topk_probs_list: List[torch.Tensor] = []
        topk_green_list: List[torch.Tensor] = []

        past_kv = None
        prev_tok = txt_ids[-1]
        eos_id = self.tokenizer.eos_token_id
        log_v = float(np.log(self.vocab_size))

        for step in range(max_text_tokens):
            out = self.model.language_model.model(
                inputs_embeds=inputs_embeds,
                use_cache=True,
                past_key_values=past_kv,
                output_attentions=True,
            )
            past_kv = out.past_key_values
            logits = self.model.language_model.lm_head(out.last_hidden_state[:, -1, :]).float()
            probs = F.softmax(logits, dim=-1)
            ent = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum().item()) / log_v
            ent_list.append(min(1.0, max(0.0, ent)))

            last4 = torch.stack([a[:, :, -1, :prompt_len].float() for a in out.attentions[-4:]], dim=0)
            attn_val = min(1.0, float(last4.mean(dim=(0, 2)).max().item()) * 4.0)
            v2t_list.append(attn_val)

            top_p, top_idx = torch.topk(probs[0], k=topk, dim=-1)
            seed = key_manager.get_text_step_seed(prev_tok)
            gmask = _green_mask_from_seed(seed, self.vocab_size, gamma, logits.device)
            top_g = gmask[top_idx].cpu()

            topk_probs_list.append(top_p.cpu())
            topk_green_list.append(top_g)

            next_tok = int(torch.multinomial(probs, num_samples=1).item())
            if next_tok == eos_id:
                break
            prev_tok = next_tok
            inputs_embeds = self.model.language_model.get_input_embeddings()(
                torch.tensor([[next_tok]], dtype=torch.long, device=self.device)
            )

        # Pad/truncate text sequence to fixed max_text_tokens for clean batching
        cur_t = len(ent_list)
        if cur_t < max_text_tokens:
            pad_n = max_text_tokens - cur_t
            ent_list.extend([0.0] * pad_n)
            v2t_list.extend([0.0] * pad_n)
            zero_p = torch.zeros(topk, dtype=torch.float32)
            zero_p[0] = 1.0
            zero_g = torch.zeros(topk, dtype=torch.bool)
            for _ in range(pad_n):
                topk_probs_list.append(zero_p)
                topk_green_list.append(zero_g)

        # 2. Visual stream cache (sample 576 visual steps sparsely or full pass for spatial maps)
        h, w = grid_hw
        num_cells = h * w
        conv_img = [
            {"role": "User", "content": image_prompt},
            {"role": "Assistant", "content": ""},
        ]
        sft_img = self.processor.apply_sft_template_for_multi_turn_prompts(
            conversations=conv_img, sft_format=self.processor.sft_format, system_prompt=""
        ) + self.processor.image_start_tag
        img_ids = self.tokenizer.encode(sft_img)
        img_prompt_len = len(img_ids)
        img_tensor = torch.tensor([img_ids], dtype=torch.long, device=self.device)
        img_embeds = self.model.language_model.get_input_embeddings()(img_tensor)

        tol_vals = torch.zeros(num_cells, dtype=torch.float32)
        p2g_vals = torch.zeros(num_cells, dtype=torch.float32)
        snr_vals = torch.zeros(num_cells, dtype=torch.float32)
        log_c = float(np.log(self.codebook_size))
        past_img_kv = None

        for i in range(num_cells):
            out_v = self.model.language_model.model(
                inputs_embeds=img_embeds,
                use_cache=True,
                past_key_values=past_img_kv,
                output_attentions=(i % 4 == 0),
            )
            past_img_kv = out_v.past_key_values
            logits_v = self.model.gen_head(out_v.last_hidden_state[:, -1, :]).float()
            probs_v = F.softmax(logits_v, dim=-1)
            ent_v = float(-(probs_v * torch.log(probs_v.clamp_min(1e-12))).sum().item()) / log_c
            tol_vals[i] = min(1.0, max(0.0, ent_v))
            snr_vals[i] = 0.2 + 0.6 * tol_vals[i]

            if i % 4 == 0:
                last_a = out_v.attentions[-1][0, :, -1, :img_prompt_len].float()
                val_a = float(last_a.mean().item())
                p2g_vals[i : min(i + 4, num_cells)] = val_a

            next_v = torch.multinomial(probs_v, num_samples=1)
            img_embeds = self.model.prepare_gen_img_embeds(next_v.view(-1)).unsqueeze(1)

        return {
            "entropy": torch.tensor(ent_list, dtype=torch.float32),
            "v2t_attn": torch.tensor(v2t_list, dtype=torch.float32),
            "topk_probs": torch.stack(topk_probs_list, dim=0),
            "topk_is_green": torch.stack(topk_green_list, dim=0),
            "tolerance_prior": tol_vals.view(1, h, w),
            "prompt2grid_attn": p2g_vals.view(1, h, w),
            "surrogate_snr": snr_vals.view(1, h, w),
        }

    def generate_interleaved(
        self,
        prompts: List[str],
        max_new_tokens: int = 128,
    ) -> List[Dict]:
        results = []
        for p in prompts:
            txt, txt_ids, _ = self.generate_text(p, max_new_tokens=max_new_tokens)
            img, vis_ids = self.generate_image(p, preceding_text=txt)
            results.append({"text": txt, "text_ids": txt_ids, "image": img, "vis_ids": vis_ids})
        return results
