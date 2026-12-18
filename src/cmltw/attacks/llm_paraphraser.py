from pathlib import Path
from typing import List
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class QwenParaphraser:
    """Local open-source black-box paraphrasing attacker using Qwen2.5-3B-Instruct."""

    def __init__(
        self,
        model_path: str = "Qwen/Qwen2.5-3B-Instruct",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        local_files_only: bool = True,
    ) -> None:
        self.model_path = model_path
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = dtype
        self.local_files_only = local_files_only
        self.tokenizer = None
        self.model = None

    def _resolve_local_snapshot(self) -> str:
        p = Path(self.model_path)
        if p.exists():
            return str(p)
        hub_cache = (
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / f"models--{self.model_path.replace('/', '--')}"
            / "snapshots"
        )
        if hub_cache.exists():
            for snap in sorted(hub_cache.iterdir()):
                if (snap / "model.safetensors.index.json").exists() or (snap / "model.safetensors").exists():
                    return str(snap)
        return self.model_path

    def load(self) -> None:
        resolved = self._resolve_local_snapshot()
        self.tokenizer = AutoTokenizer.from_pretrained(
            resolved, local_files_only=self.local_files_only, padding_side="left"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            resolved,
            torch_dtype=self.dtype,
            local_files_only=self.local_files_only,
        ).to(self.device).eval()

    @torch.inference_mode()
    def paraphrase_batch(
        self,
        texts: List[str],
        batch_size: int = 16,
        max_new_tokens: int = 140,
        temperature: float = 0.85,
    ) -> List[str]:
        """Paraphrase a list of texts in batches to strip surface n-gram watermarks."""
        results: List[str] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            prompts = []
            for t in chunk:
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "You are a professional editor. Rewrite the user's paragraph completely using "
                            "different sentence structures and vocabulary while preserving the core meaning. "
                            "Output only the rewritten paragraph without any preamble."
                        ),
                    },
                    {"role": "user", "content": t},
                ]
                prompts.append(
                    self.tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                )

            inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
            prompt_len = inputs["input_ids"].shape[1]
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.92,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            for i in range(len(chunk)):
                gen_ids = outputs[i, prompt_len:]
                results.append(self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip())
        return results

    def unload(self) -> None:
        del self.model
        del self.tokenizer
        self.model = None
        self.tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
