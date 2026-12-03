import os
from pathlib import Path
import subprocess
import sys
import time


STAGES = [
    {
        "name": "Run1_Showo2_Large600",
        "done_file": Path("outputs/stage_d2_large600/summary.json"),
        "cmd": [
            sys.executable,
            "scripts/run_stage_d1_large200.py",
            "--n-coco", "300",
            "--n-chartqa", "300",
            "--coco-json", "data/coco/captions_500.json",
            "--text-batch-size", "16",
            "--batch-size-gen", "8",
            "--batch-size-inv", "12",
            "--out-dir", "outputs/stage_d2_large600",
        ],
    },
    {
        "name": "Run2_Showo2_Ablation100",
        "done_file": Path("outputs/stage_c3_ablation100/summary.json"),
        "cmd": [
            sys.executable,
            "scripts/run_stage_c2_adaptive_ablation.py",
            "--public-suite",
            "--num-per-regime", "50",
            "--coco-json", "data/coco/captions_500.json",
            "--text-batch-size", "16",
            "--batch-size", "8",
            "--batch-size-inv", "12",
            "--out-dir", "outputs/stage_c3_ablation100",
        ],
    },
    {
        "name": "Run3a_Janus7B_ChartQA500",
        "done_file": Path("outputs/stage_t1_chartqa500/pareto_summary.json"),
        "cmd": [
            sys.executable,
            "scripts/run_stage2_chartqa_pareto.py",
            "--n-train", "60",
            "--n-test", "500",
            "--batch-size", "10",
            "--out-dir", "outputs/stage_t1_chartqa500",
        ],
    },
    {
        "name": "Run3b_Janus7B_Joint200",
        "done_file": Path("outputs/stage_t2_joint200/final_joint_summary.json"),
        "cmd": [
            sys.executable,
            "scripts/run_final_joint_7b.py",
            "--n-train", "60",
            "--n-test", "200",
            "--text-batch-size", "10",
            "--img-batch-size", "6",
            "--out-dir", "outputs/stage_t2_joint200",
        ],
    },
]


def main() -> None:
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["PYTHONPATH"] = "src;scripts"

    t_start = time.time()
    print(f"[Pipeline] Starting 4-stage sequential large-scale benchmark ({len(STAGES)} stages)...", flush=True)

    for idx, st in enumerate(STAGES, start=1):
        name = st["name"]
        done_file: Path = st["done_file"]
        if done_file.exists():
            print(f"[Pipeline] ({idx}/{len(STAGES)}) {name}: SKIP (found {done_file})", flush=True)
            continue

        print(f"\n[Pipeline] ({idx}/{len(STAGES)}) STARTING {name}: {' '.join(st['cmd'])}", flush=True)
        t0 = time.time()
        proc = subprocess.run(st["cmd"], env=env)
        elapsed = time.time() - t0
        print(f"[Pipeline] ({idx}/{len(STAGES)}) FINISHED {name} | rc={proc.returncode} | elapsed={elapsed:.1f}s", flush=True)
        if proc.returncode != 0:
            raise SystemExit(f"Stage {name} failed with return code {proc.returncode}")

    print(f"\n[Pipeline] ALL 4 STAGES COMPLETED in {(time.time() - t_start) / 60.0:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
