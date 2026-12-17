# CM-LTW: Cross-Modal Selective Watermarking for Unified Multimodal Generation

CM-LTW is a modular, frozen-backbone watermarking framework for unified multimodal generative models—supporting both **Discrete Autoregressive (Track A: `Janus-Pro-1B` / `Janus-Pro-7B 4-bit`)** and **AR + Flow Matching (Track B: `Show-o2-1.5B`)** architectures on a single 24GB GPU (`RTX 5090 D v2`) without fine-tuning backbone weights.

---

## Key Features (CM-LTW v4)

- **Principled Capacity Allocation Across Modalities**:
  - On continuous Flow-Matching models (`Show-o2-1.5B`), `Val=500` capacity scaling shows zero-training **local content-variance scalar gain** (`v4-Robust`) and **CFG foreground shaping** (`v4-Fidelity`) outperform even a $4.49\text{M}$-parameter neural spatial allocator (`LatentAwareAllocator`) on both perceptual distortion and crop robustness.
  - On discrete VQ-AR models (`Janus-Pro`), a `21,570`-parameter offline **GradNorm-MGDA `CrossModalSelector`** transfers zero-shot from 1B to 7B 4-bit to protect numeric tokens in chart QA.
- **Frozen-LLM Contrastive Bit Binding (`ContrastiveBitBinder`, `4.77M` params)**: Pools frozen `Show-o2` LLM hidden states (`layers -6,-1`, up to `384` tokens, zero external CLIP model) to map `64`-bit semantic signatures onto keyed orthogonal latent channels, supporting out-of-sample three-state integrity triage via $\rho_{\text{bind}}$ (`intact` / `uncertain` / `spliced` / `unattributed`).
- **Frequency-Stratified Text Watermarking (`Freq-Unigram`) + Numeric Skipping**: Compresses $50$-seed null FPR variance on $V=151{,}669$ from `6.75% ± 14.81%` (max `82.10%`) down to `1.02% ± 0.65%` (`0.14%` empirical FPR for the out-of-sample frozen seed on $N=5{,}000$ texts).
- **Šidák-Consistent Early-Exit Crop Sync**: Exact inverse tail criterion ($Z_{\text{exit}} = 4.8124$) achieves `8.6×` faster clean synchronization (`0.435 ms` vs `3.734 ms`, `~0.5%` end-to-end with `656.8 ms` ODE inversion) with zero dense-grid misses.

---

## System Architecture

![CM-LTW architecture showing selective watermarking across text and image generation, dual-layer key anchoring, and calibrated detection.](docs/figures/cm-ltw-architecture.svg)

---

## Key Experimental Results (`CM-LTW v4`)

> **Full CM-LTW v4 Large-Scale & Out-of-Sample Report (ZH)**: [docs/V4_LARGE_SCALE_RESULTS.md](docs/V4_LARGE_SCALE_RESULTS.md).  
> **ICML 2027 Manuscript & Figures**: [paper/main.tex](paper/main.tex) and [docs/figures/](docs/figures/).

### 1. Held-Out `Test=1,000` Benchmark & Paired External SOTA (`Show-o2-1.5B`)

Evaluated strictly out-of-sample on `1,000` unseen prompts (`500 MS-COCO + 500 ChartQA`, shared $z_0$ seed, Šidák nominal $\alpha=0.01$ at $\tau=2.7119$, `B=2000` 95% CIs; [Core JSON](docs/results/v4_test1000_core_summary.json), [Ext-SOTA + Regen JSON](docs/results/v4_test1000_ext_sota_summary.json)):

| System (`Test=1,000`) | `L1 / RMS` | `LPIPS` ↓ | `FG_SSIM` ↑ | `CLIP-FID` ↓ | `JPEG15` (Vis / Joint) | `Crop75` (Vis / Joint) | `Crop50` (Vis / Joint) | `Crop30` (Vis / Joint) | `AdvWhite` | `Regen t75 / t50` (`N=200`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_wm` (Emp. FPR) | `0 / 0` | `0.0000` | `1.0000` | `0.0000` | `0.1% / 0.3%` (`J50`) | — | `0.0% / 0.3%` | — | `0.0% / 0.2%` | `0.0% / 0.0%` |
| `Tree-Ring` (NeurIPS'23) | $z_0$ | `0.4836` | `0.4070` | `0.0987` | **`100%`** / — | `23.8%` / — | `2.1%` / — | `1.1%` / — | — | **`100%`** / `96.0%` |
| `Gaussian Shading` (CVPR'24) | $z_0$ | `0.5309` | `0.3267` | `0.0432` | `99.8%` / — | `6.8%` / — | `0.7%` / — | `0.4%` / — | — | **`100%` / `99.5%`** |
| `A_fixed` | `1.000 / 1.000` | `0.1328` | `0.8297` | `0.0225` | `94.2% / 98.3%` | `87.4% / 95.3%` | `67.3% / 86.8%` | **`36.8% / 69.0%`** | `99.7% / 99.9%` | — |
| **`CM-LTW v4-Robust`** | `0.993 / 0.993` | `0.1238` | `0.8354` | `0.0236` | `97.1%` / **`99.2%`** | **`96.1% / 98.9%`** | **`75.3% / 90.6%`** | `28.3% / 63.6%` | **`99.9% / 99.9%`** | `98.0%/99.0%` (`58.5%/83.5%`) |
| **`CM-LTW v4-Fidelity`** | `0.993 / 1.007` | **`0.1218`** | **`0.8642`** | **`0.0219`** | `94.6% / 97.9%` | `94.2% / 97.8%` | `69.6% / 87.4%` | `24.2% / 61.3%` | **`99.9% / 99.9%`** | `93.5%/98.5%` (`51.0%/80.5%`) |

### 2. Out-of-Sample Cross-Modal Binding, `N=5,000` Null Text FPR, E2 Cost, E5 Pareto & E6 3-Seed

- **Out-of-Sample E3 Binding (`Test=1,000`, frozen `Val=500` thresholds `0.2730 / 0.5000`; [JSON](docs/results/v4_test1000_core_summary.json))**:
  - `Clean` / `JPEG50` AUROC (`TPR@1%FAR`): `orig_vs_rand` **`1.0000` (`100%`) / `0.9989` (`98.4%`)**, `orig_vs_hard` **`0.9996` (`99.8%`) / `0.9897` (`89.7%`)**, `rew1_vs_rand` **`0.9944` (`85.1%`) / `0.9737` (`60.1%`)**, `rew1_vs_hard` **`0.9424` (`43.5%`) / `0.8996` (`25.8%`)**, `orig_vs_num_tampered` (`n=346`) **`0.9629` (`86.4%`) / `0.9124` (`66.8%`)**.
  - Frozen 3-state triage (`Clean`): `intact_orig = 100%`, `paraphrase_rew1 = 2.0%` false splice (`86.1%` intact), `dual_wm_rand_swap = 94.0%` spliced, `human_img_swap = 97.7%` spliced, `unwatermarked = 99.7%` unattributed.
- **Disjoint `N=5,000` Null Text FPR ([JSON](docs/results/v4_fpr5000_summary.json))**: Frozen out-of-sample `Freq-Unigram` FPR is **`0.14%`** at `2.7119` (`0.02%` at `3.0902`, `1/5000`); 50-seed mean FPR drops `6.6×` from `6.75% ± 14.81%` (max `82.10%`) to **`1.02% ± 0.65%`** (max `2.58%`).
- **Unified Steady-State E2 Cost (`RTX 5090 D v2`, warmup discarded + `v4_pure64` bind included; [JSON](docs/results/v4_e2_cost_summary.json))**: Offline setup takes **`44.6s`** (`0.0124 GPU-h`); steady-state online generation adds **`+0.56% / +2.51%`** (`v4-Robust`, `cap128 / nat220`) and **`+1.07% / +2.97%`** (`v4-Fidelity`; `+1.83% / +3.67%` streaming `bs=1` bind) vs `+10.10% / +16.77%` for `KGW+Fixed`, with `0.000 GB` reserved VRAM increase (`18.866 GB`).
- **E5 Pareto (`N=200`) & E6 3-Seed Stability (`N=200×3`; [JSON](docs/results/v4_pareto_multiseed_summary.json))**: Across `γ ∈ {0.12, 0.18, 0.25, 0.32}`, both v4 arms shift the fidelity-robustness Pareto frontier well ahead of `Tree-Ring`/`Gaussian Shading` (`γ=0.32` `v4-Robust`: `LPIPS=0.1688`, `Crop50=97.5%` vis / `99.5%` joint). Across 3 image seeds, `v4-Robust` / `v4-Fidelity` maintain tight variance (`LPIPS std ≤ 0.0013`, `Crop50 Joint std ≤ 2.09%`, `E3 rew1_vs_hard AUROC 0.9551 ± 0.0019 / 0.9562 ± 0.0005`, `no_wm FPR 0.00%–0.17%`).

*(Prior pilot & Track A reports archived under [UNIFIED_V3_200_RESULTS.md](docs/UNIFIED_V3_200_RESULTS.md), [LARGE_SCALE_BENCHMARK_RESULTS.md](docs/LARGE_SCALE_BENCHMARK_RESULTS.md), and [STAGE_D1_LARGE200_RESULTS.md](docs/STAGE_D1_LARGE200_RESULTS.md).)*

---

## Repository Structure

```text
CMT/
├── configs/
│   ├── base.yaml                       # Global seed, output dir, target FPR
│   ├── selector_mgda.yaml              # Selector architecture & MGDA hyperparameters
│   └── backbone/
│       ├── janus_pro_1b.yaml           # Track A (Discrete AR) config
│       └── show_o2_1_5b.yaml           # Track B (AR + Flow Matching) config
├── docs/
│   ├── V4_LARGE_SCALE_RESULTS.md       # Full CM-LTW v4 Train/Val/Test=1k/FPR=5k report (ZH)
│   ├── UNIFIED_V3_200_RESULTS.md       # Archived leak-free V3 N=200/600 & E1-E4 pilot report (ZH)
│   ├── LARGE_SCALE_BENCHMARK_RESULTS.md# Archived 4-stage benchmark report (ZH)
│   ├── STAGE_D1_LARGE200_RESULTS.md    # Archived Stage D1 200-sample report (ZH)
│   ├── figures/                        # Publication PDF & 300-dpi PNG figures
│   └── results/
│       ├── v4_val500_gate_summary.json # Val=500 capacity allocation & frozen threshold calibration
│       ├── v4_fpr5000_summary.json     # Disjoint N=5,000 null text FPR & 50-seed sweep
│       ├── v4_e2_cost_summary.json     # Unified warmup-discarded E2 runtime & binding cost
│       ├── v4_test1000_core_summary.json     # Held-out Test=1,000 core + out-of-sample E3
│       ├── v4_test1000_ext_sota_summary.json # Held-out Test=1,000 Tree-Ring/GS + N=200 Regen
│       ├── v4_pareto_multiseed_summary.json  # E5 4-gamma Pareto + E6 3-seed stability
│       └── ...                         # Pilot V3/E1-E4 & Track A JSON summaries
├── paper/                              # ICML 2027 LaTeX manuscript (main.tex & sections/*.tex)
├── scripts/
│   ├── prepare_v4_splits.py            # Disjoint Train=1600 / Val=500 / Test=1200 / FPR=5000 split
│   ├── extract_v4_train_cache.py       # Offline FM latent shards & Show-o2 hidden state cache
│   ├── train_v4_binder.py              # ContrastiveBitBinder training on frozen LLM hidden states
│   ├── train_v4_allocator.py           # LatentAwareAllocator ablation training
│   ├── eval_v4_val500.py               # Val=500 gating & E3 three-state threshold freezing
│   ├── run_v4_phase2a_text_fpr5000.py  # Disjoint N=5,000 text FPR verification
│   ├── run_v4_e2_unified_cost.py       # Warmup-discarded three-stage E2 runtime benchmark
│   ├── run_v4_test1000_core.py         # Held-out Test=1,000 core + out-of-sample E3 evaluation
│   ├── run_v4_phase2_ext_sota_1000.py  # Held-out Test=1,000 Tree-Ring/GS + N=200 Regen eval
│   ├── run_v4_phase2_pareto_multiseed.py # E5 4-gamma Pareto + E6 3-image-seed stability
│   ├── plot_paper_figures_v4.py        # Generate v4 publication figures (docs/figures/)
│   └── ...                             # Track A (Janus-Pro) & pilot V3 scripts
├── src/cmltw/
│   ├── types.py                        # Shared signal & 3-state DetectionResult dataclasses
│   ├── attacks/                        # Image attacks, text attacks, Qwen2.5-3B paraphraser
│   ├── backbones/                      # UnifiedBackboneAdapter, JanusProAdapter, ShowO2Adapter
│   ├── caching/                        # Feature cache schema & dataset loader
│   ├── data/                           # Prompt builders
│   ├── detection/                      # Šidák calibration, fixed early-exit sync, 3-state detector
│   ├── eval/                           # Fidelity (CLIPScore/PSNR/SSIM/LPIPS), scientific & E3 metrics
│   ├── selector/                       # CrossModalSelector, SpatialMaskEstimator, LatentAwareAllocator
│   ├── training/                       # Surrogate losses, GradNorm MGDA solver, SelectorTrainer
│   └── watermark/                      # DualLayerKeyManager, ContrastiveBitBinder, injectors
├── tests/                              # Unit tests (pytest -q: 12 passed)
└── pyproject.toml
```

---

## Installation & Setup

### 1. Environment & Dependencies

Requires Python `>=3.10`, PyTorch `>=2.3.0`, and CUDA 12.x (tested on a 24GB single GPU):

```bash
conda create -n cmltw python=3.10 -y
conda activate cmltw

# Install PyTorch (adjust CUDA index URL for your environment)
pip install torch>=2.3.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install CM-LTW with dev and evaluation dependencies
pip install -e ".[dev,eval]"
```

### 2. Third-Party Backbones & Local Datasets

Upstream model repositories (`Janus` and `Show-o` / `Show-o2`), datasets (`data/`), and experiment artifacts (`outputs/`) are excluded via `.gitignore`:

- Place upstream `Janus` and `Show-o` / `Show-o2` repositories under `third_party/` if running full backbone adapters locally.
- Local evaluation datasets (e.g., `ChartQA`, `MSCOCO`) go under `data/`.

---

## Quick Start

### Run Unit Tests

```bash
pytest -q
```

### CM-LTW v4 Pipeline (`Show-o2-1.5B`)

```bash
# 1. Create disjoint splits & extract offline cache
python scripts/prepare_v4_splits.py
python scripts/extract_v4_train_cache.py

# 2. Train ContrastiveBitBinder (15s) & evaluate Val=500 gate
python scripts/train_v4_binder.py
python scripts/eval_v4_val500.py

# 3. Run Phase 2 out-of-sample evaluations & generate figures
python scripts/run_v4_phase2a_text_fpr5000.py
python scripts/run_v4_e2_unified_cost.py
python scripts/run_v4_test1000_core.py
python scripts/run_v4_phase2_ext_sota_1000.py
python scripts/run_v4_phase2_pareto_multiseed.py
python scripts/plot_paper_figures_v4.py
```

---

## Documentation

- [CM-LTW v4 Large-Scale & Out-of-Sample Report (ZH)](docs/V4_LARGE_SCALE_RESULTS.md)
- [Research Proposal (EN)](docs/CM-LTW_Research_Proposal_EN.pdf)
- [Development & Architecture Specification (ZH)](docs/DEVELOPMENT_DOC.md)
- [Experiment Plan (ZH)](docs/EXPERIMENT_PLAN.md)
- [Preliminary Experiment Report (ZH)](docs/PRELIMINARY_EXPERIMENT_REPORT.md)
- [Stage 2 Formal Results Report (ZH)](docs/STAGE2_FORMAL_RESULTS.md)
- [Stage D1 200-Sample Public Benchmark Report (ZH)](docs/STAGE_D1_LARGE200_RESULTS.md)
- [Large-Scale 4-Stage Benchmark Report (ZH)](docs/LARGE_SCALE_BENCHMARK_RESULTS.md)
- [Leak-Free Unified N=200 & Bottleneck Report (ZH)](docs/UNIFIED_V3_200_RESULTS.md)
- [Large-Scale JSON Summaries](docs/results/)
