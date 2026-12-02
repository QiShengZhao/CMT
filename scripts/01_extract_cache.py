import argparse
from pathlib import Path
import time
import torch

from cmltw.backbones.janus_adapter import JanusProAdapter
from cmltw.data import build_phase1_prompts
from cmltw.watermark import DualLayerKeyManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract offline feature cache from frozen Janus-Pro-1B.")
    parser.add_argument("--num-general", type=int, default=50)
    parser.add_argument("--num-scientific", type=int, default=50)
    parser.add_argument("--max-text-tokens", type=int, default=64)
    parser.add_argument("--shard-size", type=int, default=25)
    parser.add_argument("--out-dir", type=str, default="outputs/cache/janus_pro_1b")
    parser.add_argument("--seed", type=int, default=1024)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter = JanusProAdapter(model_path="deepseek-ai/Janus-Pro-1B")
    print("[Cache] Loading Janus-Pro-1B (eager attention)...", flush=True)
    adapter.load(eager_attention=True)

    km = DualLayerKeyManager(master_key=b"cm-ltw-phase2-secret-key")
    # Build disjoint training prompts by offsetting seed/index variants
    prompts = build_phase1_prompts(num_general=args.num_general, num_scientific=args.num_scientific)

    buffer = []
    shard_idx = 0
    t0 = time.time()

    for idx, item in enumerate(prompts):
        # Slightly vary prompt wording so training cache does not memorize test prompts
        t_prompt = item.text_prompt.replace("variant #", "training sample #")
        sample = adapter.extract_cache_sample(
            text_prompt=t_prompt,
            image_prompt=item.image_prompt,
            key_manager=km,
            max_text_tokens=args.max_text_tokens,
        )
        buffer.append(sample)

        if len(buffer) >= args.shard_size or idx == len(prompts) - 1:
            shard_path = out_dir / f"shard_{shard_idx:03d}.pt"
            torch.save(buffer, shard_path)
            print(
                f"[Cache] Saved {shard_path} ({len(buffer)} samples) "
                f"[{idx + 1}/{len(prompts)}] elapsed={time.time() - t0:.1f}s",
                flush=True,
            )
            buffer = []
            shard_idx += 1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"[Cache] Complete! Total samples={len(prompts)} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
