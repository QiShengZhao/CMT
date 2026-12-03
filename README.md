# CM-LTW: Cross-Modal Selective Watermarking for Unified Multimodal Generation

CM-LTW is a modular, backbone-agnostic watermarking framework for unified multimodal generation models. It keeps the underlying multimodal backbone completely frozen and attaches a lightweight cross-modal selector (<1M parameters; `21,570` parameters in the default configuration), dual-layer key anchoring, and a calibrated Max-Stouffer detector—supporting both **Discrete Autoregressive (Track A: `Janus-Pro-1B` / `Janus-Pro-7B 4-bit`)** and **AR + Flow Matching (Track B: `Show-o2-1.5B`)** architectures on a single 16GB–24GB GPU using local open-source models.

---

## Key Features

- **Cross-Modal Lightweight Selector (`< 1M` Params)**: Uses scale-invariant normalized signals—token entropy $H_t$, middle-layer vision-to-text attention $A_{t\to v}^{\text{mid}}$, Gaussian-smoothed spatial sensitivity mask $\hat{M}_v$, and running budget ratios—with `Gumbel-Sigmoid` stochastic gating to dynamically avoid sensitive factual tokens (e.g., numbers/charts) and foreground regions, enabling zero-shot transfer from 1B to 7B 4-bit models.
- **Dual-Layer Key Anchoring (`DualLayerKeyManager`)**:
  - **Layer 1 (Independent Base Keys)**: Derives independent `k_text` and `k_vis` from `master_key` via HMAC-SHA256 so either modality can still be verified independently under asymmetric single-modality attacks.
  - **Layer 2 (Weak Cross-Modal Coupling)**: Softly modulates secondary phases/seeds using a 32-bit SimHash LSH signature (`all-MiniLM-L6-v2`) for cross-source splicing detection.
- **Offline Feature Caching & GradNorm MGDA**: Extracts frozen backbone signals once into `.pt` shards and trains only the lightweight selector using differentiable KL/visual surrogates, asymmetric attack masking, and gradient-normalized MGDA.
- **Calibrated Max-Stouffer Detector (`CalibratedMaxStoufferDetector`)**: Combines $Z_{\text{text}}$, $Z_{\text{vis}}$, and $Z_{\text{bind}}$ with Šidák / Bonferroni calibration to control empirical FPR $\le 1\%$ while detecting cross-source image-text splicing.

---

## System Architecture

![CM-LTW architecture showing token and spatial watermark gates, dual-layer key anchoring, offline selector training, and calibrated detection.](docs/figures/cm-ltw-architecture.svg)

**Figure 1. Selective watermarking across text and image generation.** **a,** The chart and gate values are schematic. A weaker token gate reduces the logit bias on “42,” while a weaker spatial gate reduces watermark strength over the plotted bars. **b,** Independent base keys support detection in either modality. A keyed SimHash-derived seed also binds the visual watermark to the preceding text. **c,** Cached backbone features let GradNorm MGDA train the selector offline. **d,** The detector combines text, visual, and binding evidence into $Z_{\mathrm{joint}}$ and compares the strongest branch with a calibrated threshold.

---

## Key Experimental Results

### 1. ChartQA-200 Pareto Frontier (`Janus-Pro-7B 4-bit`, Unbudget-Locked MGDA)

Measured on 200 public `ChartQA` test charts using middle-layer attention $A_{t\to v}^{\text{mid}}$ (where numerical tokens exhibit `+21.7%` higher cross-modal attention: `0.1591` vs `0.1307`).

| `delta` | Method | ChartQA Relaxed Acc | `mean_z_text` | TPR ($Z > 2.712$) | Mean Gate `p_t` | Num / Non-Num `p_t` (Avoidance Ratio) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| — | `no_wm` | `0.395` | `-0.373` | `1.0%` (Emp. FPR) | `0.000` | — |
| `3.5` | `static` | `0.345` (-5.0%) | `5.569` | `88.5%` | `1.000` | `1.000` / `1.000` (1.00x) |
| `3.5` | `ltw_entropy_only` | `0.405` | `3.641` | `68.0%` | `0.506` | `0.342` / `0.538` (1.57x) |
| `3.5` | **`cm_ltw`** | **`0.445`** (+10.0% vs static) | `2.359` | `45.5%` | `0.322` | `0.165` / `0.355` (**2.15x**) |
| `4.5` | `static` | `0.280` (-11.5%) | `7.545` | `93.0%` | `1.000` | `1.000` / `1.000` (1.00x) |
| `4.5` | `ltw_entropy_only` | `0.410` | `4.302` | `75.5%` | `0.462` | `0.314` / `0.490` (1.56x) |
| `4.5` | **`cm_ltw`** | **`0.445`** (+16.5% vs static) | `3.554` | **`68.5%`** | `0.377` | `0.210` / `0.409` (**1.95x**) |
| `5.5` | `static` | `0.210` (-18.5%) | `9.430` | `97.0%` | `1.000` | `1.000` / `1.000` (1.00x) |
| `5.5` | `ltw_entropy_only` | `0.390` | `3.190` | `60.5%` | `0.260` | `0.158` / `0.279` (1.77x) |
| `5.5` | **`cm_ltw`** | **`0.400`** (+19.0% vs static) | **`3.295`** | **`62.0%`** | `0.270` | `0.134` / `0.298` (**2.22x**) |

At iso-detection (`~68.5%` TPR@1%FPR), `cm_ltw` (`delta=4.5`) outperforms `ltw_entropy_only` (`delta=3.5`, `68.0%` TPR) by `+4.0%` ChartQA accuracy and `static` by `+16.5%`. At `delta=5.5`, `cm_ltw` simultaneously outperforms `ltw_entropy_only` on both accuracy and TPR.

### 2. Joint Multimodal Attack Robustness (`Janus-Pro-7B 4-bit`, 50 ChartQA + Images)

Evaluated with `delta_text=4.5, delta_vis=3.2` (peak VRAM `18.34 GB`):

| Method | ChartQA Acc | CLIPScore | PSNR (dB) | Clean | Rewrite-Txt (`Qwen-3B`) | Trunc-50% | JPEG-50 (`Linear` → `Max-Stouffer`) | Noise (`Linear` → `Max-Stouffer`) | Splice AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_wm` | `0.420` | `21.728` | `∞` | `2.0%` (FPR) | `0.0%` | `4.0%` | `0.0%` → `2.0%` | `0.0%` → `2.0%` | — |
| `static` | `0.240` (-18%) | `21.788` | `13.06` | `100%` | `100%` | `100%` | `100%` → `100%` | `100%` → `100%` | `1.000` |
| `ltw + static_vis` | `0.420` | `21.696` | `13.05` | `100%` | `100%` | `100%` | `82.0%` → `86.0%` | `84.0%` → `92.0%` | `0.9996` |
| **`cm_ltw` (Ours)** | **`0.420`** (+18%) | **`22.117`** | **`14.01`** (+0.95 dB) | **`100%`** | **`100%`** | **`100%`** | `66.0%` → **`84.0%`** (+18%) | `70.0%` → **`84.0%`** (+14%) | **`0.9510`** |

### 3. Cross-Architecture Validation on Track B (`Show-o2-1.5B`, AR + Flow Matching)

Measured on the 200-sample Stage D1 public benchmark (`100 MS-COCO` natural captions + `100 ChartQA` numeric/chart queries, peak VRAM `16.67 GB`, calibrated `ltw_thresh=0.1273`, `delta_text=3.5, gamma_vis=0.25`, orthogonal `10+6` latent channels):

| System | `applied_gain` | `LPIPS` ↓ | `FG_SSIM` ↑ | `PSNR` (dB) ↑ | `CLIP` ↑ | `JPG50(V)` | `Dbl Rew+JPG50` | `Dbl Rew+Noise` | `Dbl Trunc+Crop75Sync` | `Splice J50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_wm` (Emp. FPR) | `1.000` | `0.0000` | `1.0000` | `100.0` | `29.200` | `0.5%` | `2.0%` | `1.5%` | `1.0%` | `0.4634` |
| `static_joint` ($t=0$) | `1.000` | `0.2030` | `0.7430` | `19.69` | `29.046` | `98.0%` | `98.0%` | `96.0%` | `89.0%` | `0.9832` |
| `ltw_cal_plus_static_mid` | `1.000` | `0.1071` | `0.8396` | `23.46` | `29.083` | `99.5%` | `99.5%` | `100.0%` | `94.5%` | `0.9974` |
| **`cm_ltw_adaptive_v2`** | `0.998` | **`0.0900`** | **`0.8753`** | **`24.00`** | **`29.248`** | **`99.5%`** | **`99.5%`** | **`100.0%`** | **`94.5%`** | **`0.9977`** |

Across all 200 public samples at iso-energy (`applied_gain=0.998`), `cm_ltw_adaptive_v2` matches `ltw_cal_plus_static_mid` across single attacks, all three compound double attacks (`Qwen2.5-3B` rewrite + JPEG-50/Noise, truncation + Crop-75 sync), and post-JPEG splicing (`0.9977` AUROC) while reducing overall `LPIPS` by `16.0%` (`0.1071 -> 0.0900`) and improving `FG_SSIM` by `+0.0357` (driven by automatically lowering redundant natural-image gain to `0.835` on `MS-COCO` while boosting stiff chart gain to `1.161` on `ChartQA`). Detailed per-domain breakdowns are in [STAGE_D1_LARGE200_RESULTS.md](docs/STAGE_D1_LARGE200_RESULTS.md).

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
│   ├── CM-LTW_Research_Proposal_EN.pdf # Research proposal (EN)
│   ├── DEVELOPMENT_DOC.md              # Architecture & module specification (ZH)
│   ├── EXPERIMENT_PLAN.md              # Experiment design & RQ matrix (ZH)
│   ├── PRELIMINARY_EXPERIMENT_REPORT.md# Phase 1-3 PoC report (ZH)
│   ├── STAGE2_FORMAL_RESULTS.md        # Formal Track A benchmark report (ZH)
│   ├── STAGE_D1_LARGE200_RESULTS.md    # Stage D1 200-sample public benchmark (ZH)
│   └── results/stage_d1_large200_summary.json
├── scripts/
│   ├── 01_extract_cache.py             # Extract offline feature cache shards
│   ├── 02_train_selector.py            # Train CrossModalSelector with MGDA
│   ├── run_stage2_chartqa_pareto.py    # ChartQA-200 Pareto frontier (Janus-Pro-7B)
│   ├── run_stage2_visual_spatial.py    # Visual spatial selectivity evaluation
│   ├── run_final_joint_7b.py           # 7B joint dual-modality attack evaluation
│   ├── run_phase3_transfer_7b.py       # 1B -> 7B 4-bit zero-shot transfer
│   ├── run_track_b_showo2.py           # Show-o2 Track B baseline evaluation
│   ├── run_stage_b1_train_and_readability.py
│   ├── run_stage_b2_joint_eval.py
│   ├── run_stage_c1_showo2_v2.py       # Show-o2 v2 joint attack suite
│   ├── run_stage_c2_adaptive_ablation.py
│   ├── run_stage_d1_large200.py        # Large-scale 200-sample Show-o2 evaluation
│   └── plot_paper_figures.py           # Generate paper figures
├── src/cmltw/
│   ├── types.py                        # Shared signal & detection dataclasses
│   ├── attacks/                        # Image attacks, text attacks, Qwen2.5-3B paraphraser
│   ├── backbones/                      # UnifiedBackboneAdapter, JanusProAdapter, ShowO2Adapter
│   ├── caching/                        # Feature cache schema & dataset loader
│   ├── data/                           # Prompt builders
│   ├── detection/                      # Z-stats, Šidák/Bonferroni calibration, Max-Stouffer detector
│   ├── eval/                           # Fidelity (CLIPScore/PSNR/SSIM), scientific & detection metrics
│   ├── selector/                       # CrossModalSelector, SpatialMaskEstimator, StochasticGate
│   ├── training/                       # Surrogate losses, GradNorm MGDA solver, SelectorTrainer
│   └── watermark/                      # DualLayerKeyManager, text & AR/FM visual injectors
├── tests/                              # Unit tests for selector, MGDA, FPR calibration & keys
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
pytest -v
```

### Offline Feature Caching & Selector Training

```bash
# 1. Extract offline cached features from frozen Janus-Pro-1B
python scripts/01_extract_cache.py --num-general 50 --num-scientific 50

# 2. Train the lightweight CrossModalSelector with GradNorm MGDA
python scripts/02_train_selector.py --config configs/selector_mgda.yaml
```

### Running Evaluations & Plotting

- **Track A (`Janus-Pro`)**:
  - `python scripts/run_stage2_chartqa_pareto.py` — ChartQA-200 Pareto frontier (`Janus-Pro-7B 4-bit`)
  - `python scripts/run_stage2_visual_spatial.py` — Spatial visual selectivity evaluation
  - `python scripts/run_final_joint_7b.py` — Joint dual-modality & asymmetric attack evaluation
  - `python scripts/run_phase3_transfer_7b.py` — 1B-to-7B 4-bit zero-shot transfer
- **Track B (`Show-o2`)**:
  - `python scripts/run_track_b_showo2.py`
  - `python scripts/run_stage_b1_train_and_readability.py`
  - `python scripts/run_stage_b2_joint_eval.py`
  - `python scripts/run_stage_c1_showo2_v2.py`
  - `python scripts/run_stage_c2_adaptive_ablation.py`
  - `python scripts/run_stage_d1_large200.py`
- **Paper Figures**:
  - `python scripts/plot_paper_figures.py`

---

## Documentation

- [Research Proposal (EN)](docs/CM-LTW_Research_Proposal_EN.pdf)
- [Development & Architecture Specification (ZH)](docs/DEVELOPMENT_DOC.md)
- [Experiment Plan (ZH)](docs/EXPERIMENT_PLAN.md)
- [Preliminary Experiment Report (ZH)](docs/PRELIMINARY_EXPERIMENT_REPORT.md)
- [Stage 2 Formal Results Report (ZH)](docs/STAGE2_FORMAL_RESULTS.md)
- [Stage D1 200-Sample Public Benchmark Report (ZH)](docs/STAGE_D1_LARGE200_RESULTS.md)
- [Stage D1 Machine-Readable Summary (JSON)](docs/results/stage_d1_large200_summary.json)
