import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

_SHOWO2_ROOT = Path(__file__).resolve().parents[3] / "third_party" / "Show-o" / "Show-o-main" / "show-o2"
if _SHOWO2_ROOT.exists() and str(_SHOWO2_ROOT) not in sys.path:
    sys.path.insert(0, str(_SHOWO2_ROOT))

from cmltw.backbones.base import UnifiedBackboneAdapter
from cmltw.selector.network import CrossModalSelector
from cmltw.types import TextStepSignals
from cmltw.watermark.key_manager import DualLayerKeyManager
from cmltw.watermark.text_injector import TextWatermarkInjector, _green_mask_from_seed
from cmltw.watermark.vis_fm_injector import VisualFMInjector


def _resolve_hf_snapshot(repo_id: str, required_file: str = "config.json") -> str:
    p = Path(repo_id)
    if p.exists():
        return str(p)
    hub_cache = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / f"models--{repo_id.replace('/', '--')}"
        / "snapshots"
    )
    if hub_cache.exists():
        for snap in sorted(hub_cache.iterdir()):
            if (snap / required_file).exists():
                return str(snap)
    return repo_id


class ShowO2Adapter(UnifiedBackboneAdapter):
    """Track B Adapter wrapping Show-o2-1.5B (AR Qwen2.5 + Flow Matching + Wan2.1 VAE)."""

    def __init__(
        self,
        model_path: str = "showlab/Show-o2-1.5B",
        llm_path: str = "Qwen/Qwen2.5-1.5B-Instruct",
        clip_path: str = "google/siglip-so400m-patch14-384",
        vae_path: Optional[str] = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        resolution: int = 432,
        num_inference_steps: int = 20,
    ) -> None:
        self.model_path = model_path
        self.llm_path = llm_path
        self.clip_path = clip_path
        self.vae_path = vae_path or str(_SHOWO2_ROOT / "Wan2.1_VAE.pth")
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.resolution = resolution
        self.num_inference_steps = num_inference_steps

        self.tokenizer = None
        self.showo_token_ids = None
        self.model = None
        self.vae = None
        self.transport = None
        self.sampler = None
        self.vocab_size = 151936

        # Architecture constants for Show-o2-1.5B (432x432)
        self.image_latent_dim = 16
        self.patch_size = 2
        self.latent_h = 27
        self.latent_w = 27
        self.num_t2i_image_tokens = 27 * 27 + 1  # +1 for time embed
        self.max_text_len = 128
        self.max_seq_len = self.max_text_len + self.num_t2i_image_tokens + 4

    def load(self, eager_attention: bool = False) -> None:
        from models import Showo2Qwen2_5, WanVAE  # type: ignore
        from models.misc import get_text_tokenizer  # type: ignore
        from transport import Sampler, create_transport  # type: ignore

        llm_snap = _resolve_hf_snapshot(self.llm_path)
        clip_snap = _resolve_hf_snapshot(self.clip_path)
        showo_snap = _resolve_hf_snapshot(self.model_path, required_file="pytorch_model.bin")

        self.tokenizer, self.showo_token_ids = get_text_tokenizer(
            llm_snap,
            add_showo_tokens=True,
            return_showo_token_ids=True,
            llm_name="qwen2_5",
        )
        vocab_len = len(self.tokenizer)

        self.vae = WanVAE(vae_pth=self.vae_path, dtype=self.dtype, device=self.device)
        self.model = Showo2Qwen2_5(
            llm_vocab_size=vocab_len,
            llm_model_path=llm_snap,
            load_from_showo=True,
            image_latent_dim=self.image_latent_dim,
            image_latent_height=self.latent_h,
            image_latent_width=self.latent_w,
            video_latent_height=self.latent_h,
            video_latent_width=self.latent_w,
            patch_size=self.patch_size,
            hidden_size=1536,
            clip_latent_dim=1152,
            num_diffusion_layers=10,
            add_time_embeds=True,
            add_qk_norm=True,
            clip_pretrained_model_path=clip_snap,
        )
        ckpt_file = Path(showo_snap) / "pytorch_model.bin"
        state_dict = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state_dict, strict=False)
        self.model = self.model.to(self.dtype).to(self.device).eval()
        self.vocab_size = int(self.model.showo.lm_head.out_features)

        if eager_attention:
            self.model.showo.config._attn_implementation = "eager"

        self.transport = create_transport(
            path_type="Linear",
            prediction="velocity",
            loss_weight=None,
            train_eps=None,
            sample_eps=None,
            snr_type="lognorm",
            do_shift=True,
            seq_len=self.num_t2i_image_tokens,
        )
        self.sampler = Sampler(self.transport)

    def extract_text_signals(
        self,
        logits: torch.Tensor,
        cross_attentions: Optional[torch.Tensor],
        r_text: float,
        r_vis: float,
        step_ratio: float,
    ) -> TextStepSignals:
        probs = F.softmax(logits.float(), dim=-1)
        ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1, keepdim=True)
        norm_ent = (ent / float(np.log(self.vocab_size))).clamp(0.0, 1.0)
        b = logits.shape[0]
        v2t = (
            cross_attentions.mean(dim=-1, keepdim=True).clamp(0.0, 1.0)
            if cross_attentions is not None
            else torch.zeros((b, 1), device=logits.device, dtype=torch.float32)
        )
        return TextStepSignals(
            entropy=norm_ent,
            v2t_attention=v2t,
            r_text=torch.full((b, 1), r_text, device=logits.device, dtype=torch.float32),
            r_vis=torch.full((b, 1), r_vis, device=logits.device, dtype=torch.float32),
            step_ratio=torch.full((b, 1), step_ratio, device=logits.device, dtype=torch.float32),
        )

    def extract_visual_priors(
        self,
        model_intermediates: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute local latent variance + high-frequency Laplacian energy as tolerance prior."""
        latent = model_intermediates["latent"].float()  # [B, C, H_lat, W_lat]
        # Local 3x3 variance across spatial patches
        mean_pool = F.avg_pool2d(latent, kernel_size=3, stride=1, padding=1)
        sq_pool = F.avg_pool2d(latent ** 2, kernel_size=3, stride=1, padding=1)
        local_var = (sq_pool - mean_pool ** 2).clamp_min(0.0).mean(dim=1, keepdim=True)

        # High-frequency Laplacian energy
        lap_kernel = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            device=latent.device,
            dtype=torch.float32,
        ).view(1, 1, 3, 3).expand(latent.shape[1], 1, 3, 3)
        hf = F.conv2d(latent, lap_kernel, padding=1, groups=latent.shape[1]).abs().mean(dim=1, keepdim=True)

        tol = local_var + 0.5 * hf
        b = tol.shape[0]
        flat = tol.view(b, -1)
        min_v = flat.min(dim=1, keepdim=True).values.view(b, 1, 1, 1)
        max_v = flat.max(dim=1, keepdim=True).values.view(b, 1, 1, 1)
        tol_norm = (tol - min_v) / (max_v - min_v + 1e-6)

        p2g = model_intermediates.get("prompt2grid_attn", 1.0 - tol_norm)
        return tol_norm, p2g

    @torch.inference_mode()
    def generate_text_with_stats(
        self,
        prompt: str,
        max_new_tokens: int = 96,
        temperature: float = 0.8,
        top_p: float = 0.95,
        mode: str = "no_wm",
        text_injector: Optional[TextWatermarkInjector] = None,
        ltw_entropy_thresh: float = 0.35,
        selector: Optional[CrossModalSelector] = None,
        r_vis_init: float = 0.5,
    ) -> Tuple[str, List[int], List[float], List[float]]:
        sys_ids = self.tokenizer("system\nYou are a helpful assistant.<|im_end|>", add_special_tokens=False)["input_ids"]
        role_a = self.tokenizer("\n<|im_start|>user\n", add_special_tokens=False)["input_ids"]
        role_b = self.tokenizer("\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        user_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        input_ids = [self.showo_token_ids["bos_id"]] + sys_ids + role_a + user_ids + role_b
        prompt_len = len(input_ids)

        cur_ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        generated: List[int] = []
        entropies: List[float] = []
        p_t_list: List[float] = []
        past_kv = None
        eos_id = self.showo_token_ids["eos_id"]
        prev_tok = input_ids[-1]
        use_hidden = (mode == "cm_ltw")
        r_text_sum = 0.0
        log_v = float(np.log(self.vocab_size))
        prompt_repr: Optional[torch.Tensor] = None

        for step in range(max_new_tokens):
            out = self.model.showo(
                input_ids=cur_ids,
                use_cache=True,
                past_key_values=past_kv,
                output_hidden_states=use_hidden,
            )
            past_kv = out.past_key_values
            logits = out.logits[:, -1, :].float()

            probs_raw = F.softmax(logits, dim=-1)
            norm_ent = float(-(probs_raw * torch.log(probs_raw.clamp_min(1e-12))).sum().item()) / log_v
            entropies.append(norm_ent)

            p_step = 0.0
            if mode == "static" and text_injector is not None:
                p_step = 1.0
                logits = text_injector.apply_logit_bias(
                    logits, prev_token_id=prev_tok, p_t=torch.tensor([[1.0]], device=self.device)
                )
            elif mode == "ltw_entropy" and text_injector is not None:
                if norm_ent >= ltw_entropy_thresh:
                    p_step = 1.0
                    logits = text_injector.apply_logit_bias(
                        logits, prev_token_id=prev_tok, p_t=torch.tensor([[1.0]], device=self.device)
                    )
            elif mode == "cm_ltw" and text_injector is not None and selector is not None:
                last_h = out.hidden_states[-1].float()
                if step == 0:
                    prompt_repr = F.normalize(last_h[:, :prompt_len, :].mean(dim=1), dim=-1)
                cur_h = F.normalize(last_h[:, -1, :], dim=-1)
                sim = float((cur_h * prompt_repr).sum().clamp(0.0, 1.0).item())
                sig = TextStepSignals(
                    entropy=torch.tensor([[norm_ent]], device=self.device, dtype=torch.float32),
                    v2t_attention=torch.tensor([[sim]], device=self.device, dtype=torch.float32),
                    r_text=torch.tensor([[r_text_sum / float(step + 1)]], device=self.device, dtype=torch.float32),
                    r_vis=torch.tensor([[r_vis_init]], device=self.device, dtype=torch.float32),
                    step_ratio=torch.tensor([[float(step) / float(max(1, max_new_tokens - 1))]], device=self.device, dtype=torch.float32),
                )
                p_t_tensor = selector.forward_text(sig)
                p_step = float(p_t_tensor.item())
                r_text_sum += p_step
                logits = text_injector.apply_logit_bias(logits, prev_token_id=prev_tok, p_t=p_t_tensor)
            p_t_list.append(p_step)

            scaled = logits / max(temperature, 1e-5)
            sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            remove_mask = cum_probs > top_p
            remove_mask[:, 1:] = remove_mask[:, :-1].clone()
            remove_mask[:, 0] = False
            sorted_logits[remove_mask] = float("-inf")
            probs = F.softmax(sorted_logits, dim=-1)
            next_tok = int(sorted_indices.gather(-1, torch.multinomial(probs, num_samples=1)).item())

            if next_tok == eos_id or next_tok == self.tokenizer.eos_token_id:
                break
            generated.append(next_tok)
            prev_tok = next_tok
            cur_ids = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)

        return self.tokenizer.decode(generated, skip_special_tokens=True), generated, entropies, p_t_list

    @torch.inference_mode()
    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 96,
        temperature: float = 0.8,
        top_p: float = 0.95,
        mode: str = "no_wm",
        text_injector: Optional[TextWatermarkInjector] = None,
        ltw_entropy_thresh: float = 0.35,
        selector: Optional[CrossModalSelector] = None,
        r_vis_init: float = 0.5,
    ) -> Tuple[str, List[int], List[float]]:
        txt, gen, ent, _ = self.generate_text_with_stats(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            mode=mode,
            text_injector=text_injector,
            ltw_entropy_thresh=ltw_entropy_thresh,
            selector=selector,
            r_vis_init=r_vis_init,
        )
        return txt, gen, ent

    @torch.inference_mode()
    def generate_text_batch_with_stats(
        self,
        prompts: List[str],
        max_new_tokens_list: List[int],
        mode: str = "no_wm",
        text_injector: Optional[TextWatermarkInjector] = None,
        ltw_entropy_thresh: float = 0.35,
        temperature: float = 0.8,
        top_p: float = 0.95,
    ) -> List[Tuple[str, List[int], List[float], List[float]]]:
        """Batched left-padded KV-cache text generation for no_wm, static, and ltw_entropy."""
        b = len(prompts)
        if b == 0:
            return []
        sys_ids = self.tokenizer("system\nYou are a helpful assistant.<|im_end|>", add_special_tokens=False)["input_ids"]
        role_a = self.tokenizer("\n<|im_start|>user\n", add_special_tokens=False)["input_ids"]
        role_b = self.tokenizer("\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]

        prompt_seqs = [
            [self.showo_token_ids["bos_id"]]
            + sys_ids
            + role_a
            + self.tokenizer(p, add_special_tokens=False)["input_ids"]
            + role_b
            for p in prompts
        ]
        max_len = max(len(s) for s in prompt_seqs)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.showo_token_ids["eos_id"]

        input_ids = torch.full((b, max_len), int(pad_id), dtype=torch.long, device=self.device)
        valid_mask = torch.zeros((b, max_len), dtype=torch.bool, device=self.device)
        prev_toks: List[int] = []
        cur_positions: List[int] = []
        for i, seq in enumerate(prompt_seqs):
            l_i = len(seq)
            input_ids[i, max_len - l_i :] = torch.tensor(seq, dtype=torch.long, device=self.device)
            valid_mask[i, max_len - l_i :] = True
            prev_toks.append(int(seq[-1]))
            cur_positions.append(l_i)

        # Show-o2's custom qwen2.py passes attention_mask directly into SDPA without 4D expansion
        position_ids = (valid_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        causal_2d = torch.tril(torch.ones((max_len, max_len), dtype=torch.bool, device=self.device))
        eye_2d = torch.eye(max_len, dtype=torch.bool, device=self.device)
        attn_mask_4d = ((causal_2d.unsqueeze(0) & valid_mask.unsqueeze(1)) | eye_2d.unsqueeze(0)).unsqueeze(1)

        generated: List[List[int]] = [[] for _ in range(b)]
        ent_lists: List[List[float]] = [[] for _ in range(b)]
        p_t_lists: List[List[float]] = [[] for _ in range(b)]
        finished = [m <= 0 for m in max_new_tokens_list]

        eos_id = self.showo_token_ids["eos_id"]
        tok_eos_id = self.tokenizer.eos_token_id
        log_v = float(np.log(self.vocab_size))
        past_kv = None
        max_steps = max(max_new_tokens_list)
        ones_bool_col = torch.ones((b, 1), dtype=torch.bool, device=self.device)
        next_pos_vec = torch.tensor(cur_positions, dtype=torch.long, device=self.device)

        for _ in range(max_steps):
            if all(finished):
                break
            out = self.model.showo(
                input_ids=input_ids,
                attention_mask=attn_mask_4d,
                position_ids=position_ids,
                use_cache=True,
                past_key_values=past_kv,
                output_hidden_states=False,
            )
            past_kv = out.past_key_values
            logits = out.logits[:, -1, :].float()

            probs_raw = F.softmax(logits, dim=-1)
            norm_ents = (-(probs_raw * torch.log(probs_raw.clamp_min(1e-12))).sum(dim=-1) / log_v).tolist()

            for i in range(b):
                if finished[i]:
                    continue
                ne = float(norm_ents[i])
                ent_lists[i].append(ne)
                p_step = 0.0
                if mode == "static" and text_injector is not None:
                    p_step = 1.0
                    logits[i : i + 1] = text_injector.apply_logit_bias(
                        logits[i : i + 1], prev_token_id=prev_toks[i], p_t=torch.tensor([[1.0]], device=self.device)
                    )
                elif mode == "ltw_entropy" and text_injector is not None and ne >= ltw_entropy_thresh:
                    p_step = 1.0
                    logits[i : i + 1] = text_injector.apply_logit_bias(
                        logits[i : i + 1], prev_token_id=prev_toks[i], p_t=torch.tensor([[1.0]], device=self.device)
                    )
                p_t_lists[i].append(p_step)

            if temperature <= 1e-4:
                next_toks = torch.argmax(logits, dim=-1).tolist()
            else:
                scaled = logits / temperature
                sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove_mask = cum_probs > top_p
                remove_mask[:, 1:] = remove_mask[:, :-1].clone()
                remove_mask[:, 0] = False
                sorted_logits[remove_mask] = float("-inf")
                probs = F.softmax(sorted_logits, dim=-1)
                next_toks = sorted_indices.gather(-1, torch.multinomial(probs, num_samples=1)).squeeze(-1).tolist()

            next_step_ids = []
            for i, nt in enumerate(next_toks):
                nt = int(nt)
                if not finished[i]:
                    if nt == eos_id or (tok_eos_id is not None and nt == tok_eos_id):
                        finished[i] = True
                        nt = int(eos_id)
                    else:
                        generated[i].append(nt)
                        prev_toks[i] = nt
                        if len(generated[i]) >= max_new_tokens_list[i]:
                            finished[i] = True
                else:
                    nt = int(eos_id)
                next_step_ids.append(nt)

            input_ids = torch.tensor(next_step_ids, dtype=torch.long, device=self.device).unsqueeze(1)
            position_ids = next_pos_vec.unsqueeze(1)
            next_pos_vec = next_pos_vec + 1
            valid_mask = torch.cat([valid_mask, ones_bool_col], dim=1)
            attn_mask_4d = valid_mask[:, None, None, :]

        return [
            (
                self.tokenizer.decode(generated[i], skip_special_tokens=True),
                generated[i],
                ent_lists[i],
                p_t_lists[i],
            )
            for i in range(b)
        ]

    @torch.inference_mode()
    def encode_mmu_image_embeds(self, images: List[Image.Image], batch_size: int = 16) -> torch.Tensor:
        """Encode PIL images into Show-o2 MMU vision embeddings `[N, 729, 1536]` on CPU."""
        from datasets.utils import image_transform  # type: ignore

        out_chunks: List[torch.Tensor] = []
        for s in range(0, len(images), batch_size):
            batch_pil = images[s : s + batch_size]
            img_t = torch.cat(
                [image_transform(im.convert("RGB"), resolution=self.resolution).unsqueeze(0) for im in batch_pil],
                dim=0,
            ).to(device=self.device, dtype=self.dtype)
            lat_chunks = [
                self.vae.sample(img_t[k : k + 4].unsqueeze(2)).squeeze(2).to(self.dtype)
                for k in range(0, img_t.shape[0], 4)
            ]
            latents = torch.cat(lat_chunks, dim=0)
            emb_und = self.model.image_embedder_und(latents)
            emb_gen = self.model.image_embedder_gen(latents)
            emb_und = emb_und + self.model.position_embedding(self.model.image_position_ids)
            emb_und = self.model.und_trans(emb_und)["last_hidden_state"]
            fused = self.model.fusion_proj(torch.cat([emb_und, emb_gen], dim=-1))
            out_chunks.append(fused.cpu())
            del img_t, latents, emb_und, emb_gen, fused
        return torch.cat(out_chunks, dim=0)

    @torch.inference_mode()
    def answer_chartqa_batch(
        self,
        image_embeds_cpu: torch.Tensor,
        questions: List[str],
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 0.95,
        mode: str = "no_wm",
        delta: float = 4.5,
        text_injector: Optional[TextWatermarkInjector] = None,
        green_mask_gpu: Optional[torch.Tensor] = None,
        num_mask_gpu: Optional[torch.Tensor] = None,
        skip_numeric: bool = False,
    ) -> List[Tuple[str, List[int]]]:
        """Batched KV-cached Show-o2 MMU ChartQA inference with optional text watermarking."""
        from models import omni_attn_mask_naive  # type: ignore

        b = len(questions)
        if b == 0:
            return []
        sys_ids = self.tokenizer("system\nYou are a helpful assistant.<|im_end|>", add_special_tokens=False)["input_ids"]
        role_a = self.tokenizer("\n<|im_start|>user\n", add_special_tokens=False)["input_ids"]
        role_b = self.tokenizer("\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]

        tok_a = torch.tensor([[self.showo_token_ids["bos_id"]] + sys_ids + role_a], dtype=torch.long, device=self.device)
        emb_a = self.model.showo.model.embed_tokens(tok_a)[0]  # [L_a, D]
        time_emb = self.model.time_embed(torch.tensor([[1.0]], device=self.device), emb_a.dtype)
        if hasattr(self.model, "time_embed_proj"):
            time_emb = self.model.time_embed_proj(time_emb)
        time_emb = time_emb[0]  # [1, D]

        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.showo_token_ids["eos_id"]
        pad_emb = self.model.showo.model.embed_tokens(torch.tensor([[int(pad_id)]], dtype=torch.long, device=self.device))[0, 0]

        vis_n = int(image_embeds_cpu.shape[1])  # 729
        img_embs_dev = image_embeds_cpu.to(device=self.device, dtype=emb_a.dtype)

        seq_embs: List[torch.Tensor] = []
        raw_lens: List[int] = []
        vis_offsets: List[int] = []
        prev_toks: List[int] = []
        for i, q in enumerate(questions):
            q_ids = self.tokenizer(q, add_special_tokens=False)["input_ids"]
            b_ids = [self.showo_token_ids["boi_id"], self.showo_token_ids["eoi_id"]] + q_ids + role_b
            emb_b = self.model.showo.model.embed_tokens(torch.tensor([b_ids], dtype=torch.long, device=self.device))[0]
            seq_e = torch.cat([emb_a, emb_b[:1], time_emb, img_embs_dev[i], emb_b[1:]], dim=0)
            seq_embs.append(seq_e)
            raw_lens.append(int(seq_e.shape[0]))
            vis_offsets.append(int(tok_a.shape[1] + 2))
            prev_toks.append(int(b_ids[-1]))

        max_len = max(raw_lens)
        dim_h = int(emb_a.shape[1])
        input_embeds = pad_emb.view(1, 1, dim_h).expand(b, max_len, dim_h).clone()
        valid_mask = torch.zeros((b, max_len), dtype=torch.bool, device=self.device)
        modalities = torch.zeros((b, 1, 2), dtype=torch.long, device=self.device)
        cur_positions: List[int] = []
        for i in range(b):
            li = raw_lens[i]
            pad_n = max_len - li
            input_embeds[i, pad_n:] = seq_embs[i]
            valid_mask[i, pad_n:] = True
            modalities[i, 0, 0] = pad_n + vis_offsets[i]
            modalities[i, 0, 1] = vis_n + 1
            cur_positions.append(li)

        # Build left-padded omni attention mask (matches inference_mmu.py + causal validity)
        omni_bool = omni_attn_mask_naive(b, max_len, modalities, self.device, inverted=False).bool()
        eye_2d = torch.eye(max_len, dtype=torch.bool, device=self.device).unsqueeze(0).unsqueeze(0)
        attn_bool = (omni_bool & valid_mask.unsqueeze(1).unsqueeze(1)) | eye_2d

        position_ids = (valid_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
        eos_id = self.showo_token_ids["eos_id"]
        tok_eos_id = self.tokenizer.eos_token_id
        generated: List[List[int]] = [[] for _ in range(b)]
        finished = [False] * b
        past_kv = None
        ones_col = torch.ones((b, 1), dtype=torch.bool, device=self.device)
        next_pos = torch.tensor(cur_positions, dtype=torch.long, device=self.device)
        cur_embeds = input_embeds
        attn_mask = attn_bool

        for _ in range(max_new_tokens):
            if all(finished):
                break
            out = self.model.showo(
                inputs_embeds=cur_embeds,
                attention_mask=attn_mask,
                position_ids=position_ids,
                use_cache=True,
                past_key_values=past_kv,
                output_hidden_states=False,
            )
            past_kv = out.past_key_values
            logits = out.logits[:, -1, :].float()

            if mode == "kgw" and text_injector is not None:
                for i in range(b):
                    if not finished[i]:
                        logits[i : i + 1] = text_injector.apply_logit_bias(
                            logits[i : i + 1], prev_token_id=prev_toks[i], p_t=torch.tensor([[1.0]], device=self.device)
                        )
            elif mode in ("unigram", "funi") and green_mask_gpu is not None:
                bias_row = green_mask_gpu.float() * float(delta)
                if skip_numeric and num_mask_gpu is not None:
                    top1 = torch.argmax(logits, dim=-1)
                    is_num = num_mask_gpu[top1]
                    for i in range(b):
                        if not finished[i] and not bool(is_num[i].item()):
                            logits[i] = logits[i] + bias_row
                else:
                    logits = logits + bias_row.unsqueeze(0)

            if temperature <= 1e-4:
                next_toks = torch.argmax(logits, dim=-1).tolist()
            else:
                scaled = logits / temperature
                sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove_mask = cum_probs > top_p
                remove_mask[:, 1:] = remove_mask[:, :-1].clone()
                remove_mask[:, 0] = False
                sorted_logits[remove_mask] = float("-inf")
                probs = F.softmax(sorted_logits, dim=-1)
                next_toks = sorted_indices.gather(-1, torch.multinomial(probs, num_samples=1)).squeeze(-1).tolist()

            step_ids = []
            for i, nt in enumerate(next_toks):
                nt = int(nt)
                if not finished[i]:
                    if nt == eos_id or (tok_eos_id is not None and nt == tok_eos_id):
                        finished[i] = True
                        nt = int(eos_id)
                    else:
                        generated[i].append(nt)
                        prev_toks[i] = nt
                else:
                    nt = int(eos_id)
                step_ids.append(nt)

            step_t = torch.tensor(step_ids, dtype=torch.long, device=self.device).unsqueeze(1)
            cur_embeds = self.model.showo.model.embed_tokens(step_t).to(emb_a.dtype)
            position_ids = next_pos.unsqueeze(1)
            next_pos = next_pos + 1
            valid_mask = torch.cat([valid_mask, ones_col], dim=1)
            attn_mask = valid_mask[:, None, None, :]

        return [(self.tokenizer.decode(generated[i], skip_special_tokens=True).strip(), generated[i]) for i in range(b)]

    def _prepare_t2i_inputs(self, prompts: List[str], guidance_scale: float = 5.0):
        from models import omni_attn_mask_naive  # type: ignore
        from models.misc import prepare_gen_input  # type: ignore

        toks, toks_null, pos, pos_null = prepare_gen_input(
            prompts,
            self.tokenizer,
            self.num_t2i_image_tokens,
            self.showo_token_ids["bos_id"],
            self.showo_token_ids["eos_id"],
            self.showo_token_ids["boi_id"],
            self.showo_token_ids["eoi_id"],
            self.tokenizer.pad_token_id,
            self.showo_token_ids["img_pad_id"],
            self.max_text_len,
            self.device,
        )
        seq_len = toks.shape[1]
        if guidance_scale > 0:
            text_tokens = torch.cat([toks, toks_null], dim=0)
            mod_pos = torch.cat([pos, pos_null], dim=0)
        else:
            text_tokens = toks
            mod_pos = pos
        block_mask = omni_attn_mask_naive(text_tokens.size(0), seq_len, mod_pos, self.device).to(self.dtype)
        return text_tokens, mod_pos, block_mask, seq_len

    @torch.inference_mode()
    def generate_image_batch(
        self,
        image_prompts: List[str],
        preceding_texts: List[str],
        modes: List[str],
        guidance_scale: float = 5.0,
        vis_injector: Optional[VisualFMInjector] = None,
        key_manager: Optional[DualLayerKeyManager] = None,
        selector: Optional[CrossModalSelector] = None,
    ) -> List[Tuple[Image.Image, torch.Tensor]]:
        """
        Flow Matching image generation with spatial initial noise modulation (Track B).
        Returns list of (PIL Image, initial_noise_latent [1, C, H, W]).
        """
        b = len(image_prompts)
        h_lat = self.latent_h * self.patch_size
        w_lat = self.latent_w * self.patch_size
        z = torch.randn((b, self.image_latent_dim, h_lat, w_lat), dtype=self.dtype, device=self.device)

        # Apply spatially selective initial noise watermarking (Track B)
        if vis_injector is not None:
            for idx in range(b):
                if modes[idx] in ("static", "ltw_entropy", "cm_ltw"):
                    lsh_sig = key_manager.compute_text_lsh(preceding_texts[idx]) if key_manager else 0
                    if modes[idx] == "cm_ltw" and selector is not None:
                        tol_prior, p2g = self.extract_visual_priors({"latent": z[idx : idx + 1]})
                        p_v_map, _ = selector.forward_visual(
                            tol_prior,
                            p2g,
                            torch.tensor([[0.5]], device=self.device),
                            torch.tensor([[0.5]], device=self.device),
                        )
                    else:
                        p_v_map = torch.ones((1, 1, h_lat, w_lat), device=self.device, dtype=torch.float32)
                    z[idx : idx + 1] = vis_injector.modulate_velocity(
                        z[idx : idx + 1].float(), p_v_map, lsh_sig=lsh_sig
                    ).to(self.dtype)

        z_init_copy = z.detach().clone()
        z_in = torch.cat([z, z], dim=0) if guidance_scale > 0 else z
        text_tokens, mod_pos, block_mask, seq_len = self._prepare_t2i_inputs(image_prompts, guidance_scale)

        sample_fn = self.sampler.sample_ode(
            sampling_method="euler",
            num_steps=self.num_inference_steps,
            atol=1e-6,
            rtol=1e-3,
            reverse=False,
            time_shifting_factor=3.0,
        )
        model_kwargs = dict(
            text_tokens=text_tokens,
            attention_mask=block_mask,
            modality_positions=mod_pos,
            output_hidden_states=False,
            max_seq_len=seq_len,
            guidance_scale=guidance_scale,
        )
        samples = sample_fn(z_in, self.model.t2i_generate, **model_kwargs)[-1]
        if guidance_scale > 0:
            samples = torch.chunk(samples, 2)[0]

        images = self.vae.batch_decode(samples.unsqueeze(2)).squeeze(2)
        images_np = torch.clamp((images.float() + 1.0) / 2.0 * 255.0, 0.0, 255.0)
        images_np = images_np.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
        return [(Image.fromarray(images_np[i]), z_init_copy[i : i + 1].cpu()) for i in range(b)]

    @staticmethod
    def _build_time_grid(num_steps: int, time_shifting_factor: float = 3.0) -> torch.Tensor:
        """Exact Show-o2 shifted time grid matching transport/integrators.py."""
        t = torch.linspace(0.0, 1.0, num_steps, dtype=torch.float32)
        if time_shifting_factor and time_shifting_factor != 1.0:
            t = t / (t + time_shifting_factor - time_shifting_factor * t)
        return t

    def _compute_cfg_content_gate(
        self,
        z_t: torch.Tensor,
        t_val: float,
        v_cond: torch.Tensor,
        v_uncond: torch.Tensor,
        guidance_scale: float,
        selector: Optional[CrossModalSelector] = None,
        r_text: Optional[torch.Tensor] = None,
        r_vis: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Extract real content-aware spatial signals from mid-step Flow Matching CFG:
          1. cfg_sens = ||v_cond - v_uncond||_2 per spatial patch (high on prompt-driven foreground/text)
          2. x1_hat = z_t + (1 - t) * v_cfg -> local texture/Laplacian tolerance prior
        Returns (p_v_map [B,1,H,W], tol_prior [B,1,H,W], cfg_sens [B,1,H,W]).
        """
        v_cfg = v_uncond + guidance_scale * (v_cond - v_uncond)
        x1_hat = z_t.float() + (1.0 - float(t_val)) * v_cfg.float()

        # Spatial CFG sensitivity: L2 norm across latent channels
        cfg_diff = (v_cond.float() - v_uncond.float()).pow(2).mean(dim=1, keepdim=True).sqrt()
        cfg_diff = F.avg_pool2d(cfg_diff, kernel_size=3, stride=1, padding=1)
        b = cfg_diff.shape[0]
        flat_c = cfg_diff.view(b, -1)
        q_lo = torch.quantile(flat_c, 0.05, dim=1, keepdim=True).view(b, 1, 1, 1)
        q_hi = torch.quantile(flat_c, 0.95, dim=1, keepdim=True).view(b, 1, 1, 1)
        cfg_sens = ((cfg_diff - q_lo) / (q_hi - q_lo + 1e-6)).clamp(0.0, 1.0)

        tol_prior, _ = self.extract_visual_priors({"latent": x1_hat, "prompt2grid_attn": cfg_sens})

        if selector is not None:
            r_t = r_text.to(device=z_t.device, dtype=torch.float32).view(b, 1) if r_text is not None else torch.full((b, 1), 0.5, device=z_t.device, dtype=torch.float32)
            r_v = r_vis.to(device=z_t.device, dtype=torch.float32).view(b, 1) if r_vis is not None else torch.full((b, 1), 0.5, device=z_t.device, dtype=torch.float32)
            p_v_map, _ = selector.forward_visual(tol_prior, cfg_sens, r_t, r_v)
        else:
            raw_gate = torch.sigmoid(3.5 * (tol_prior - 0.35) - 4.0 * (cfg_sens - 0.45))
            p_v_map = F.avg_pool2d(raw_gate, kernel_size=5, stride=1, padding=2)
        return p_v_map, tol_prior, cfg_sens

    @torch.inference_mode()
    def extract_visual_midstep_priors_batch(
        self,
        image_prompts: List[str],
        mid_step: int = 4,
        guidance_scale: float = 5.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run mid_step Euler steps in batch to extract real content-aware (tol_prior, cfg_sens)."""
        b = len(image_prompts)
        h_lat = self.latent_h * self.patch_size
        w_lat = self.latent_w * self.patch_size
        z_cur = torch.randn((b, self.image_latent_dim, h_lat, w_lat), dtype=self.dtype, device=self.device)
        text_tokens, mod_pos, block_mask, seq_len = self._prepare_t2i_inputs(image_prompts, guidance_scale)
        t_grid = self._build_time_grid(self.num_inference_steps, time_shifting_factor=3.0)
        n_steps = len(t_grid) - 1
        target_step = min(mid_step, n_steps - 1)

        tol_out = cfg_out = None
        for s in range(target_step + 1):
            t_cur = float(t_grid[s].item())
            dt = float(t_grid[s + 1].item() - t_grid[s].item())
            z_in = torch.cat([z_cur, z_cur], dim=0) if guidance_scale > 0 else z_cur
            t_vec = torch.full((z_in.shape[0],), t_cur, device=self.device, dtype=self.dtype)
            _, v_out = self.model(
                text_tokens,
                image_latents=z_in,
                t=t_vec,
                attention_mask=block_mask,
                modality_positions=mod_pos,
                first_frame_as_cond=False,
                only_denoise_last_image=False,
                guidance_scale=guidance_scale,
                output_hidden_states=True,
                max_seq_len=seq_len,
            )
            if guidance_scale > 0:
                v_cond, v_uncond = torch.chunk(v_out, 2, dim=0)
                v_cfg = v_uncond + guidance_scale * (v_cond - v_uncond)
            else:
                v_cfg = v_cond = v_uncond = v_out

            if s == target_step:
                _, tol_out, cfg_out = self._compute_cfg_content_gate(
                    z_cur, t_cur, v_cond, v_uncond, guidance_scale, selector=None
                )
                break
            z_cur = (z_cur.float() + dt * v_cfg.float()).to(self.dtype)

        return tol_out.cpu(), cfg_out.cpu()

    @torch.inference_mode()
    def generate_image_batch_selective(
        self,
        image_prompts: List[str],
        preceding_texts: List[str],
        wm_mode: str = "no_wm",
        guidance_scale: float = 5.0,
        vis_injector: Optional[VisualFMInjector] = None,
        key_manager: Optional[DualLayerKeyManager] = None,
        selector: Optional[CrossModalSelector] = None,
        init_noise: Optional[torch.Tensor] = None,
        probe_steps: int = 4,
        mid_start_step: int = 4,
        mid_end_step: int = 14,
        preserve_energy: bool = False,
        r_text_values: Optional[List[float]] = None,
        spatial_contrast_gamma: float = 1.0,
        exact_rms: bool = False,
        invertibility_weight: bool = False,
        adaptive_gain_ref: Optional[float] = None,
        gain_min: float = 0.85,
        gain_max: float = 1.35,
        p_v_floor: float = 0.0,
        norm_mode: str = "rms",
        spatial_ablation_mode: str = "learned",
        spatial_perm_seed: int = 12345,
        latent_allocator: Optional[torch.nn.Module] = None,
    ) -> List[Dict]:
        """
        Unified Flow Matching image generation supporting same-seed comparison across:
          - 'no_wm': unperturbed baseline
          - 'static_z0': uniform p_v=1 injection at z_0
          - 'old_random_z0': legacy broken t=0 noise-prior injection
          - 'probe_z0': content-aware CFG + x1_hat layout probe -> selective p_v injection at z_0
          - 'mid_velocity': unperturbed layout steps -> selective CFG + x1_hat velocity injection
        """
        b = len(image_prompts)
        h_lat = self.latent_h * self.patch_size
        w_lat = self.latent_w * self.patch_size
        if init_noise is not None:
            z0 = init_noise.to(device=self.device, dtype=self.dtype).clone()
        else:
            z0 = torch.randn((b, self.image_latent_dim, h_lat, w_lat), dtype=self.dtype, device=self.device)

        text_tokens, mod_pos, block_mask, seq_len = self._prepare_t2i_inputs(image_prompts, guidance_scale)
        t_grid = self._build_time_grid(self.num_inference_steps, time_shifting_factor=3.0)
        n_steps = len(t_grid) - 1

        def _predict_v(z_cur: torch.Tensor, t_scalar: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            z_in = torch.cat([z_cur, z_cur], dim=0) if guidance_scale > 0 else z_cur
            t_vec = torch.full((z_in.shape[0],), float(t_scalar), device=self.device, dtype=self.dtype)
            _, v_out = self.model(
                text_tokens,
                image_latents=z_in,
                t=t_vec,
                attention_mask=block_mask,
                modality_positions=mod_pos,
                first_frame_as_cond=False,
                only_denoise_last_image=False,
                guidance_scale=guidance_scale,
                output_hidden_states=True,
                max_seq_len=seq_len,
            )
            if guidance_scale > 0:
                v_cond, v_uncond = torch.chunk(v_out, 2, dim=0)
                v_cfg = v_uncond + guidance_scale * (v_cond - v_uncond)
                return v_cfg, v_cond, v_uncond
            return v_out, v_out, v_out

        # Build watermark patterns per sample
        patterns = None
        if vis_injector is not None and wm_mode != "no_wm":
            pat_list = []
            for idx in range(b):
                lsh_sig = key_manager.compute_text_lsh(preceding_texts[idx]) if key_manager else 0
                pat_list.append(
                    vis_injector.build_watermark_pattern(
                        (1, self.image_latent_dim, h_lat, w_lat),
                        lsh_sig=lsh_sig,
                        device=self.device,
                        dtype=torch.float32,
                    )
                )
            patterns = torch.cat(pat_list, dim=0)  # [B, C, H, W]

        p_v_map = torch.ones((b, 1, h_lat, w_lat), device=self.device, dtype=torch.float32)
        cfg_sens_map = torch.zeros((b, 1, h_lat, w_lat), device=self.device, dtype=torch.float32)
        r_text_tensor = (
            torch.tensor(r_text_values, device=self.device, dtype=torch.float32).view(b, 1)
            if r_text_values is not None
            else torch.full((b, 1), 0.5, device=self.device, dtype=torch.float32)
        )

        # Optional lightweight layout probe for probe_z0 (extracts real CFG sensitivity + x1_hat)
        if wm_mode == "probe_z0" and vis_injector is not None:
            z_probe = z0.clone()
            last_v_cond = last_v_uncond = None
            t_last = 0.0
            for s in range(min(probe_steps, n_steps)):
                t_cur = float(t_grid[s].item())
                dt = float(t_grid[s + 1].item() - t_grid[s].item())
                v_cfg, v_cond, v_uncond = _predict_v(z_probe, t_cur)
                last_v_cond, last_v_uncond, t_last = v_cond, v_uncond, t_cur
                z_probe = (z_probe.float() + dt * v_cfg.float()).to(self.dtype)
            p_v_map, _, cfg_sens_map = self._compute_cfg_content_gate(
                z_probe, t_last, last_v_cond, last_v_uncond, guidance_scale, selector=selector, r_text=r_text_tensor
            )
            if preserve_energy:
                rms = p_v_map.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-4)
                p_v_map = (p_v_map / rms).clamp(0.0, 2.0)

        # Apply initial-noise modulation for z0 modes
        z_cur = z0.clone()
        if vis_injector is not None and patterns is not None:
            if wm_mode == "static_z0":
                z_cur = (z_cur.float() + vis_injector.gamma_vis * patterns).to(self.dtype)
            elif wm_mode == "old_random_z0":
                tol_prior, p2g = self.extract_visual_priors({"latent": z_cur})
                if selector is not None:
                    r_v = torch.full((b, 1), 0.5, device=self.device)
                    p_v_map, _ = selector.forward_visual(tol_prior, p2g, r_text_tensor, r_v)
                else:
                    p_v_map = tol_prior
                z_cur = (z_cur.float() + vis_injector.gamma_vis * p_v_map * patterns).to(self.dtype)
            elif wm_mode == "probe_z0":
                z_cur = (z_cur.float() + vis_injector.gamma_vis * p_v_map * patterns).to(self.dtype)

        # Main Euler ODE forward integration
        mid_dt_total = float(t_grid[min(mid_end_step, n_steps)].item() - t_grid[min(mid_start_step, n_steps)].item())
        mid_dt_total = max(mid_dt_total, 1e-4)
        mid_gate_computed = False
        x1_raw_var_vec = torch.zeros((b,), device=self.device, dtype=torch.float32)
        applied_gain_vec = torch.ones((b,), device=self.device, dtype=torch.float32)

        for s in range(n_steps):
            t_cur = float(t_grid[s].item())
            dt = float(t_grid[s + 1].item() - t_grid[s].item())
            v_cfg, v_cond, v_uncond = _predict_v(z_cur, t_cur)

            # Record CFG sensitivity map and raw x1_hat variance at mid_start_step
            if s == min(mid_start_step, n_steps - 1) and wm_mode != "probe_z0":
                x1_hat_mid = z_cur.float() + (1.0 - t_cur) * v_cfg.float()
                m_pool = F.avg_pool2d(x1_hat_mid, kernel_size=3, stride=1, padding=1)
                sq_pool = F.avg_pool2d(x1_hat_mid ** 2, kernel_size=3, stride=1, padding=1)
                x1_raw_var_vec = (sq_pool - m_pool ** 2).clamp_min(0.0).mean(dim=(1, 2, 3))

                gate_mid, tol_mid, cfg_mid = self._compute_cfg_content_gate(
                    z_cur, t_cur, v_cond, v_uncond, guidance_scale, selector=selector, r_text=r_text_tensor
                )
                cfg_sens_map = cfg_mid
                if wm_mode == "mid_velocity":
                    if latent_allocator is not None:
                        local_var_map = torch.log1p(
                            (sq_pool - m_pool ** 2).clamp_min(0.0).mean(dim=1, keepdim=True)
                        )
                        p_v_map, _, gain = latent_allocator(
                            x1_hat_mid,
                            v_cfg.float(),
                            cfg_mid,
                            tol_mid,
                            local_var_map,
                            r_text_tensor,
                        )
                        applied_gain_vec = gain.detach()
                    elif spatial_ablation_mode == "uniform":
                        p_v_map = torch.ones_like(gate_mid)
                    else:
                        if spatial_ablation_mode == "heuristic_cfg":
                            p_v_map = (1.0 - 0.5 * cfg_mid).clamp(0.1, 1.0)
                        else:
                            p_v_map = gate_mid
                        if invertibility_weight:
                            p_v_map = p_v_map * (0.35 + 0.65 * tol_mid)
                        if preserve_energy:
                            if spatial_contrast_gamma != 1.0:
                                p_v_map = p_v_map.clamp_min(1e-4).pow(spatial_contrast_gamma)
                            if norm_mode == "l1":
                                for _ in range(2):
                                    mean_p = p_v_map.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)
                                    p_v_map = (p_v_map / mean_p).clamp(max(0.15, float(p_v_floor)), 2.0)
                                mean_final = p_v_map.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)
                                p_v_map = p_v_map / mean_final
                            elif exact_rms:
                                mean_p = p_v_map.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)
                                p_v_map = (p_v_map / mean_p).clamp(max(0.25, float(p_v_floor)), 2.2)
                                for _ in range(2):
                                    rms = p_v_map.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-4)
                                    p_v_map = (p_v_map / rms).clamp(max(0.15, float(p_v_floor)), 2.2)
                                rms_final = p_v_map.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-4)
                                p_v_map = p_v_map / rms_final
                            else:
                                rms = p_v_map.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-4)
                                p_v_map = (p_v_map / rms).clamp(max(0.1, float(p_v_floor)), 2.0)
                        if spatial_ablation_mode == "random_perm":
                            perm_maps = []
                            for bi in range(b):
                                flat_m = p_v_map[bi].reshape(-1)
                                g_perm = torch.Generator(device="cpu").manual_seed(int(spatial_perm_seed) + bi)
                                idx_perm = torch.randperm(flat_m.numel(), generator=g_perm).to(flat_m.device)
                                perm_maps.append(flat_m[idx_perm].view_as(p_v_map[bi]))
                            p_v_map = torch.stack(perm_maps, dim=0)
                    if adaptive_gain_ref is not None and latent_allocator is None:
                        gain = (x1_raw_var_vec.clamp_min(1e-4) / float(adaptive_gain_ref)).pow(0.35).clamp(
                            float(gain_min), float(gain_max)
                        )
                        applied_gain_vec = gain
                        p_v_map = p_v_map * gain.view(b, 1, 1, 1)
                    mid_gate_computed = True

            if (
                wm_mode in ("mid_velocity", "static_mid_velocity")
                and vis_injector is not None
                and patterns is not None
                and mid_start_step <= s < mid_end_step
            ):
                if wm_mode == "mid_velocity" and not mid_gate_computed:
                    p_v_map, _, cfg_sens_map = self._compute_cfg_content_gate(
                        z_cur, t_cur, v_cond, v_uncond, guidance_scale, selector=selector, r_text=r_text_tensor
                    )
                    mid_gate_computed = True
                # Integrate total perturbation gamma_vis * p_v * pattern across [t_start, t_end]
                v_delta = (vis_injector.gamma_vis / mid_dt_total) * p_v_map * patterns
                v_cfg = (v_cfg.float() + v_delta).to(self.dtype)

            z_cur = (z_cur.float() + dt * v_cfg.float()).to(self.dtype)

        del text_tokens, mod_pos, block_mask
        img_chunks = []
        for vs in range(0, b, 4):
            img_chunks.append(
                self.vae.batch_decode(z_cur[vs : vs + 4].unsqueeze(2)).squeeze(2).float().cpu()
            )
        images = torch.cat(img_chunks, dim=0)
        images_np = torch.clamp((images + 1.0) / 2.0 * 255.0, 0.0, 255.0)
        images_np = images_np.permute(0, 2, 3, 1).numpy().astype(np.uint8)
        out = []
        for i in range(b):
            out.append({
                "image": Image.fromarray(images_np[i]),
                "z0": z0[i : i + 1].cpu(),
                "p_v_map": p_v_map[i : i + 1].cpu(),
                "cfg_sens_map": cfg_sens_map[i : i + 1].cpu(),
                "x1_raw_var": float(x1_raw_var_vec[i].item()),
                "applied_gain": float(applied_gain_vec[i].item()),
                "p_v_l1": float(p_v_map[i].mean().item()),
                "p_v_rms": float(p_v_map[i].pow(2).mean().sqrt().item()),
            })
        return out

    @torch.inference_mode()
    def invert_image_batch(
        self,
        images: List[Image.Image],
        prompts: List[str],
        steps: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Batched reverse Flow Matching Euler ODE inversion using exact time-shifted dt_shift.
        Returns recovered initial noise latents [B, C, H, W] on CPU.
        """
        b = len(images)
        img_tensors = []
        for image in images:
            resized = image.convert("RGB").resize((self.resolution, self.resolution), resample=Image.BICUBIC)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            arr = arr * 2.0 - 1.0
            img_tensors.append(torch.from_numpy(arr).permute(2, 0, 1))
        batch_img = torch.stack(img_tensors, dim=0).to(device=self.device, dtype=self.dtype)
        # WanVAE sample expects [B, C, T, H, W]; chunk by 4 to prevent shared-VRAM spill
        z1_chunks = []
        for vs in range(0, b, 4):
            z1_chunks.append(
                self.vae.sample(batch_img[vs : vs + 4].unsqueeze(2)).squeeze(2).to(self.dtype)
            )
        z_1 = torch.cat(z1_chunks, dim=0)
        del batch_img

        text_tokens, mod_pos, block_mask, seq_len = self._prepare_t2i_inputs(prompts, guidance_scale=0.0)
        num_pts = int(steps) if steps is not None else self.num_inference_steps
        t_grid = self._build_time_grid(num_pts, time_shifting_factor=3.0)
        z_t = z_1
        # Reverse Euler integration along exact shifted grid t=1.0 -> t=0.0
        for s in range(len(t_grid) - 1, 0, -1):
            t_cur = float(t_grid[s].item())
            t_prev = float(t_grid[s - 1].item())
            dt = t_prev - t_cur  # negative non-uniform step size
            t_tensor = torch.full((b,), t_cur, device=self.device, dtype=self.dtype)
            v_pred = self.model.t2i_generate(
                z_t,
                t_tensor,
                text_tokens=text_tokens,
                attention_mask=block_mask,
                modality_positions=mod_pos,
                output_hidden_states=False,
                max_seq_len=seq_len,
                guidance_scale=0.0,
            )
            z_t = (z_t.float() + dt * v_pred.float()).to(self.dtype)
        return z_t.detach().cpu()

    @torch.inference_mode()
    def extract_text_hidden_embeddings(
        self,
        texts: List[str],
        batch_size: int = 48,
        max_length: int = 384,
    ) -> torch.Tensor:
        """Extract L2-normalized [N, 3072] hidden embeddings from frozen Show-o2 Qwen2.5 LLM.

        Uses layers (-6, -1) with attention-masked mean pooling up to `max_length` tokens,
        avoiding CLIP's 77-token truncation and loading zero extra backbone models.
        """
        if not texts:
            return torch.empty((0, 3072), dtype=torch.float32)

        pad_id = (
            int(self.tokenizer.pad_token_id)
            if self.tokenizer.pad_token_id is not None
            else int(self.showo_token_ids["eos_id"])
        )
        bos_id = int(self.showo_token_ids["bos_id"])
        all_embs: List[torch.Tensor] = []

        for start in range(0, len(texts), max(1, int(batch_size))):
            chunk = texts[start : start + max(1, int(batch_size))]
            seqs = []
            for txt in chunk:
                ids = self.tokenizer(str(txt), add_special_tokens=False)["input_ids"][: max_length - 1]
                seqs.append([bos_id] + ids)
            bs = len(seqs)
            max_len = max(len(s) for s in seqs)
            input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=self.device)
            valid_mask = torch.zeros((bs, max_len), dtype=torch.bool, device=self.device)
            for i, seq in enumerate(seqs):
                l_i = len(seq)
                input_ids[i, max_len - l_i :] = torch.tensor(seq, dtype=torch.long, device=self.device)
                valid_mask[i, max_len - l_i :] = True

            position_ids = (valid_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
            causal_2d = torch.tril(torch.ones((max_len, max_len), dtype=torch.bool, device=self.device))
            eye_2d = torch.eye(max_len, dtype=torch.bool, device=self.device)
            attn_mask_4d = ((causal_2d.unsqueeze(0) & valid_mask.unsqueeze(1)) | eye_2d.unsqueeze(0)).unsqueeze(1)

            out = self.model.showo.model(
                input_ids=input_ids,
                attention_mask=attn_mask_4d,
                position_ids=position_ids,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
            hs = out.hidden_states
            h_cat = torch.cat([hs[-6].float(), hs[-1].float()], dim=-1)  # [B, L, 3072]
            m = valid_mask.unsqueeze(-1).float()
            pooled = (h_cat * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
            all_embs.append(F.normalize(pooled, dim=-1).cpu())

        return torch.cat(all_embs, dim=0)

    @torch.inference_mode()
    def invert_image_to_noise(self, image: Image.Image, prompt: str = "") -> torch.Tensor:
        """Single-image wrapper over exact time-shifted reverse Flow Matching ODE."""
        return self.invert_image_batch([image], [prompt])

    def generate_interleaved(self, prompts: List[str], max_new_tokens: int = 96) -> List[Dict]:
        results = []
        for p in prompts:
            txt, txt_ids, _ = self.generate_text(p, max_new_tokens=max_new_tokens)
            img, z0 = self.generate_image_batch([p], [txt], ["no_wm"])[0]
            results.append({"text": txt, "text_ids": txt_ids, "image": img, "z0": z0})
        return results

    @torch.inference_mode()
    def extract_cache_sample(
        self,
        text_prompt: str,
        image_prompt: str,
        key_manager: DualLayerKeyManager,
        max_text_tokens: int = 64,
        pad_to_len: Optional[int] = None,
        topk: int = 64,
        gamma: float = 0.25,
        skip_visual: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Single-pass offline feature extraction for Track B (Show-o2-1.5B)."""
        sys_ids = self.tokenizer("system\nYou are a helpful assistant.<|im_end|>", add_special_tokens=False)["input_ids"]
        role_a = self.tokenizer("\n<|im_start|>user\n", add_special_tokens=False)["input_ids"]
        role_b = self.tokenizer("\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        user_ids = self.tokenizer(text_prompt, add_special_tokens=False)["input_ids"]
        input_ids = [self.showo_token_ids["bos_id"]] + sys_ids + role_a + user_ids + role_b
        prompt_len = len(input_ids)

        cur_ids = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        ent_list, v2t_list, topk_probs_list, topk_green_list = [], [], [], []
        past_kv = None
        prev_tok = input_ids[-1]
        eos_id = self.showo_token_ids["eos_id"]
        log_v = float(np.log(self.vocab_size))

        prompt_repr: Optional[torch.Tensor] = None
        for step in range(max_text_tokens):
            out = self.model.showo(
                input_ids=cur_ids,
                use_cache=True,
                past_key_values=past_kv,
                output_hidden_states=True,
            )
            past_kv = out.past_key_values
            logits = out.logits[:, -1, :].float()
            probs = F.softmax(logits, dim=-1)
            ent = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum().item()) / log_v
            ent_list.append(min(1.0, max(0.0, ent)))

            last_h = out.hidden_states[-1].float()
            if step == 0:
                prompt_repr = F.normalize(last_h[:, :prompt_len, :].mean(dim=1), dim=-1)
            cur_h = F.normalize(last_h[:, -1, :], dim=-1)
            v2t_list.append(float((cur_h * prompt_repr).sum().clamp(0.0, 1.0).item()))

            top_p, top_idx = torch.topk(probs[0], k=topk, dim=-1)
            seed = key_manager.get_text_step_seed(prev_tok)
            gmask = _green_mask_from_seed(seed, self.vocab_size, gamma, logits.device)
            topk_probs_list.append(top_p.cpu())
            topk_green_list.append(gmask[top_idx].cpu())

            next_tok = int(torch.multinomial(probs, num_samples=1).item())
            if next_tok == eos_id or next_tok == self.tokenizer.eos_token_id:
                break
            prev_tok = next_tok
            cur_ids = torch.tensor([[next_tok]], dtype=torch.long, device=self.device)

        cur_t = len(ent_list)
        target_t = int(pad_to_len) if pad_to_len is not None else max_text_tokens
        valid_list = [1.0] * min(cur_t, target_t)
        if cur_t < target_t:
            pad_n = target_t - cur_t
            ent_list.extend([0.0] * pad_n)
            v2t_list.extend([0.0] * pad_n)
            valid_list.extend([0.0] * pad_n)
            zero_p = torch.zeros(topk, dtype=torch.float32)
            zero_p[0] = 1.0
            zero_g = torch.zeros(topk, dtype=torch.bool)
            for _ in range(pad_n):
                topk_probs_list.append(zero_p)
                topk_green_list.append(zero_g)

        out_dict: Dict[str, torch.Tensor] = {
            "entropy": torch.tensor(ent_list[:target_t], dtype=torch.float32),
            "v2t_attn": torch.tensor(v2t_list[:target_t], dtype=torch.float32),
            "topk_probs": torch.stack(topk_probs_list[:target_t], dim=0),
            "topk_is_green": torch.stack(topk_green_list[:target_t], dim=0),
            "text_valid_mask": torch.tensor(valid_list[:target_t], dtype=torch.float32),
            "text_len_ratio": torch.tensor([min(1.0, float(cur_t) / float(max(1, target_t)))], dtype=torch.float32),
        }

        if not skip_visual:
            h_lat = self.latent_h * self.patch_size
            w_lat = self.latent_w * self.patch_size
            z = torch.randn((1, self.image_latent_dim, h_lat, w_lat), dtype=self.dtype, device=self.device)
            tol_prior, p2g = self.extract_visual_priors({"latent": z})
            snr = (0.25 + 0.55 * tol_prior).clamp(0.1, 1.0)
            out_dict["tolerance_prior"] = tol_prior[0].cpu()
            out_dict["prompt2grid_attn"] = p2g[0].cpu()
            out_dict["surrogate_snr"] = snr[0].cpu()

        return out_dict
