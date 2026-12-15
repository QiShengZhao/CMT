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

> Full 4-stage large-scale benchmark report: [LARGE_SCALE_BENCHMARK_RESULTS.md](docs/LARGE_SCALE_BENCHMARK_RESULTS.md).  
> Leak-free unified $N=200$ report (with L1-norm + foreground-floored FM visual carrier & frequency-stratified Unigram text watermark): [UNIFIED_V3_200_RESULTS.md](docs/UNIFIED_V3_200_RESULTS.md).

### 0. Leak-Free Unified Benchmark (`Show-o2-1.5B`, $N=600$ & Regeneration $N=200$, Dual-End Upgraded V3)

Measured on `600` public samples (`300 MS-COCO` + `300 ChartQA` without ground-truth prompt leak, `max_new_tokens=220`, `400`-sample disjoint frequency calibration, `dense_to_0.3` crop sync, `sidak_threshold=2.7119`; [N=600 JSON](docs/results/unified_v3_600_summary.json), [N=200 Regen JSON](docs/results/unified_v3_200_regen_summary.json)):

| System ($N=600$) | `gain` | `CLIP-Text Sim`↑ | `LPIPS`↓ | `FG_SSIM`↑ | `Txt rew1 / rew2` | `rew1 + JPG15` | `rew1 + Crop75` | `rew1 + Crop50` | `rew1 + Crop30` | `rew1 + C50+J50` | `Splice J50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_wm` (Emp. FPR) | `1.000` | `1.0000` | `0.0000` | `1.0000` | `0.33% / 0.50%` | `0.50%` | `0.67%` | `0.67%` | `0.67%` | `0.67%` | `0.4969` |
| `baseline_kgw_fixed` | `1.000` | **`0.8067`** | `0.1029` | `0.8381` | `10.83% / 8.67%` | `94.67%` | `91.00%` | `73.00%` | `48.33%` | `46.83%` | `0.9962` |
| `funi_plus_fixed` | `1.000` | `0.7608` | `0.1032` | `0.8377` | **`41.67% / 33.17%`** | `96.83%` | `95.50%` | `88.50%` | **`69.83%`** | **`70.50%`** | `0.9954` |
| **`funi_plus_adap_l1f70`** | `1.000` | `0.7608` | **`0.1012`** | **`0.8468`** | **`41.67% / 33.17%`** | **`98.67%`** | **`99.00%`** | **`90.17%`** | `65.17%` | `65.67%` | **`0.9991`** |

At iso-gain (`1.000`), `funi_plus_adap_l1f70` outperforms `baseline_kgw_fixed` across all 10 `rew1 + image` attacks on `N=600` (`98.67%–100.0%` on 7 attacks, `90.17%` on `crop50`, `65.17%` on `crop30`, `65.67%` on `crop50_jpeg50`, `0.9991` `Splice J50`) while improving `LPIPS` (`0.1012`) and `FG_SSIM` (`0.8468`). Under Flow-Matching generative regeneration (`N=200`), `funi_plus_adap_l1f70` achieves **`98.0%`** (`regen_t75 + rew1`, vs `94.0%` baseline) and **`83.0%`** (`regen_t50 + rew1`, vs `70.0%` baseline) at `<= 0.5%` empirical FPR. Remaining trade-offs (`CLIP-Text Sim 0.7608 vs 0.8067`, `no_wm` clean text FPR `1.50%`, `crop30 / crop50_jpeg50` `65.17%/65.67% vs 69.83%/70.50%` for `funi_plus_fixed`, ChartQA `CLIP-FID 0.09557 vs 0.08219`) and paper figures (`docs/figures/`) are detailed in [UNIFIED_V3_200_RESULTS.md](docs/UNIFIED_V3_200_RESULTS.md).

**Paired External SOTA Image Baselines (`Show-o2-1.5B`, $N=200$, Calibrated Emp. FPR $\le 0.5\%$ at `th=2.7119`; [JSON](docs/results/unified_v3_200_external_baselines_summary.json)):**

| System ($N=200$) | `LPIPS`↓ | `FG_SSIM`↑ | `CLIP-FID`↓ | `Clean / JPG15 / Noise08` (Img) | `Crop75 / Crop50` (Img / Joint `rew1`) | `Regen t75 / t50` (Img / Joint `rew1`) | `Splice` (Clean / J50) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tree_ring` (NeurIPS'23) | `0.5439` | `0.4365` | `0.16532` | `100% / 99.5% / 99.5%` | `20.0% / 1.5%` | `100%` / `95.5%` | `0.5000 / 0.5000` |
| `gaussian_shading` (CVPR'24) | `0.5848` | `0.3429` | `0.13317` | `100% / 99.5% / 100%` | `7.5% / 0.5%` | **`100%` / `98.5%`** | `0.5000 / 0.5000` |
| **`funi_plus_adap_l1f70`** | **`0.1010`** | **`0.8536`** | **`0.08211`** | `100% / 98.0% / 99.0%` (`100%/100%/99.5%` joint) | **`99.0% / 72.5%`** (**`99.5% / 89.5%`**) | `96.0% / 62.0%` (`98.0% / 83.0%`) | **`1.0000 / 1.0000`** |

*(Honest trade-off: initial-noise $z_0$ baselines outperform mid-trajectory velocity injection on heavy `regen_t50` (`95.5%–98.5%` vs `62.0%` img-only / `83.0%` joint), whereas `funi_plus_adap_l1f70` achieves `5.4×–5.8×` lower `LPIPS`, `~2×` lower `CLIP-FID`, single-pass crop robustness (`99.5%/89.5%` vs `0.5%–20%`), and `1.0000` cross-modal splice detection.)*

**Paired External Text Baselines (`Show-o2-1.5B`, $N=200$, `th=2.7119`; [JSON](docs/results/unified_v3_200_text_external_baselines_summary.json)):**

| Text System ($N=200$) | `CLIP-Text Sim`↑ | `Qwen3B PPL`↓ | `Clean` | `rew1` (`Qwen-3B`) | `rew2` | `trunc50` | Key Trade-off |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `no_wm` (Emp. FPR) | `1.0000` | `5.132` | `0.00%` | `0.00%` | `0.50%` | `0.00%` | Reference baseline |
| `kgw_ltw` (`KGW+LTW`) | `0.8126` | `8.385` | `99.50%` | `9.50%` | `9.50%` | `97.00%` | Context-window breaks under paraphrase |
| `synthid_text` (Nature'24) | **`0.8440`** | **`5.114`** | `91.00%` | `0.50%` | `0.00%` | `78.00%` | Distortion-free PPL, `4`-gram breaks on `rew1` |
| `unigram_orig` (`seed=202406`) | `0.7961` | `8.145` | **`100.00%`** | **`47.50%`** | **`52.50%`** | **`100.00%`** | Unstratified FPR swings `0%–60%` across 10 seeds |
| `funi_d45` (Ours) | `0.7857` | `11.008` | **`100.00%`** | `30.00%` | `30.00%` | **`100.00%`** | Eliminates seed FPR drift; `3.2×–60×` vs `kgw/synthid` on `rew1` |

**Targeted Adaptive Background Attacks (`Show-o2-1.5B`, $N=200$, `B=2000` 95% Bootstrap CI; [JSON](docs/results/unified_v3_200_adaptive_bg_attack_summary.json)):**
Against an adversary who specifically blurs and noises the bottom 60% low-sensitivity background while leaving the high-sensitivity foreground intact (`no_wm` oracle `FG_SSIM=0.9852`, `BG_SSIM=0.1392`), `funi_plus_adap_l1f70` sustains **`100.0%`** (`[1.000, 1.000]`) `image_only` & `joint rew1` TPR at `0.00%` empirical FPR and **`0.9999–1.0000`** `Splice AUROC` (vs `98.5%` / `0.9982` for `funi_plus_fixed`), showing the `p_v >= 0.70` foreground floor prevents background-only watermark removal even though mean $Z_v$ drops slightly (`9.97` vs `11.11` under white-box oracle).

**Mechanism Decoupling, Bitwise Anti-Splicing & Efficiency (`Show-o2-1.5B`, E1–E4 & Stage A):**
- **Equal-Length & 50-Seed FPR Controls (`N=600`, $V=151{,}669$; [JSON](docs/results/stage_a_diagnostics_summary.json))**: Under matched length caps (`L=64/128/192`), `funi_d45` retains `3.1×–3.9×` higher `rew1` TPR than `kgw_ltw` (`16.3%/29.3%/40.7%` vs `4.2%/9.5%/11.0%`), while `Freq-Unigram` shrinks 50-seed clean FPR from `9.14% ± 11.86%` (max `46.83%`) to `2.06% ± 1.49%` (`1.10% ± 0.79%` under `rew1`).
- **E1 Mechanism Decoupling (`N=200`, 6 Arms; [JSON](docs/results/e1_decoupling_200_summary.json))**: Scalar variance-adaptive gain (`Gain-Only`: `LPIPS=0.0972`, `FG_SSIM=0.8488`, `crop75=100%`, `crop50=90.5%` joint) drives the primary visual fidelity & ChartQA crop improvement, whereas learned spatial selection raises `FG_SSIM` over random placement (`0.8475` vs `0.8288`) at matched `L1/RMS` (`1.000/1.081`) and `Heuristic-Spatial` attains `FG_SSIM=0.8676`.
- **E3 Fault-Tolerant Bitwise Binding (`N=200`, 9 Scenarios; [JSON](docs/results/e3_binding_200_summary.json))**: Fixed dual-watermarked splice detector + 64-bit mean-centered CLIP SimHash bit-wise orthogonal sub-block binding (`bitwise_bind=True`, zero fidelity loss `LPIPS=0.1005`) + compression-invariant ratio $\rho_{\text{bind}}$ yields **`1.0000 / 0.9996`** random-swap AUROC (`clean/JPEG50`), **`0.9999 / 0.9787`** hardest same-topic swap AUROC (`cos=0.813`), and **`0.9802 / 0.9544`** on `rew1_vs_rand` without paraphrase avalanche.
- **E2 Three-Stage Compute & E4 Crop Sync (`RTX 5090 D v2`, `N=100×3`; [E2 JSON](docs/results/e2_cost_benchmark_summary.json), [E4 JSON](docs/results/e4_sync_ablation_200_summary.json))**: Offline MGDA training takes `2.92s` (`0.083 GB` VRAM) + `225.5s` cache extraction (`0.0635 GPU-h` total); online steady-state pair generation adds only **`+0.06%–0.57%`** (`cap128`) / **`+1.92%–2.38%`** (`nat220`) latency and `+4 MB` VRAM (`0.568–0.644 GPU-h/1k` pairs). `Early-Exit Dense` cuts uncropped sync to **`0.48–0.56 ms`** (`7.1×` speedup vs `Dense-15`) while matching full `Dense-15` crop TPR bit-exactly (`3.79–4.47 ms`, `< 0.7%` of `636.0 ms` ODE inversion).

### 1. Track B: Large-Scale Public Benchmark (`Show-o2-1.5B`, AR + Flow Matching, $N=600$)

Measured across `600` public samples (`300 MS-COCO` natural captions + `300 ChartQA` numeric/chart queries, peak VRAM `16.68 GB`, calibrated `ltw_thresh=0.1232`, `delta_text=3.5`, `gamma_vis=0.25`, `contrast_gamma=1.5`, `invert_steps=15`, `tau_sync=4.0258`, `sidak_threshold=2.7119`; [JSON](docs/results/stage_d2_large600_summary.json)):

| System ($N=600$) | `NumAcc` (Chart) | `applied_gain` (All / Nat / Chart) | `LPIPS` ↓ | `FG_SSIM` ↑ | `PSNR` ↑ | `CLIP-FID` ↓ (All / Nat / Chart) | `Dbl Rew+JPG50` | `Dbl Rew+Noise` | `Dbl Trunc+Crop75` (All / Chart) | `Splice J50` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_wm` (Emp. FPR) | `0.9333` | `1.000` | `0.0000` | `1.0000` | `100.0` | `0.0000` | `1.17%` | `0.33%` | `0.83%` / `1.00%` | `0.4771` |
| `static_joint` ($t=0$) | `0.8367` | `1.000` | `0.2122` | `0.7286` | `19.36` | `0.04230` / `0.03162` / `0.09256` | `95.83%` | `95.67%` | `89.33%` / `78.67%` | `0.9899` |
| `ltw_cal_plus_static_mid` | **`0.9133`** | `1.000` | `0.1049` | `0.8362` | `23.36` | **`0.03545`** / `0.02330` / **`0.08003`** | **`99.33%`** | **`99.83%`** | **`92.83%`** / **`85.67%`** | **`0.9976`** |
| **`cm_ltw_adaptive_v2`** | **`0.9133`** | `0.996` (`0.852` / `1.141`) | **`0.0884`** | **`0.8699`** | **`23.78`** | `0.03767` / **`0.01689`** / `0.09009` | **`99.33%`** | `99.67%` | `90.50%` / `81.33%` | `0.9966` |

- **Verified gains (`N=600`)**: Recovering ChartQA `NumAcc` from `0.8367` (`static_joint`) to `0.9133`, `cm_ltw_adaptive_v2` cuts overall `LPIPS` by `15.7%` vs `ltw_cal_plus_static_mid` (`0.1049 -> 0.0884`) and raises `FG_SSIM` (`0.8362 -> 0.8699`, COCO `0.7988 -> 0.8655`) at iso-energy (`applied_gain=0.996`), while keeping `Dbl Rew+JPG50=99.33%`, `Dbl Rew+Noise=99.67%`, and `Splice J50 AUROC=0.9966`.
- **Component ablation ($N=100$: `50 MS-COCO` + `50 ChartQA`, [JSON](docs/results/stage_c3_ablation100_summary.json))**: Moving from `sel_exact_rms` (`FG_SSIM=0.8831`, Chart `DblJ50=74.0%`) $\to$ `+inv_aware` (`Chart DblJ50=90.0%`) $\to$ `sel_domain_adaptive_v2` lifts overall `Dbl Rew+JPG50` to `99.0%` (Chart `98.0%` vs `static_mid 92.0%`), `Dbl Rew+Noise` to `100.0%`, and `Splice J50` to `0.9985` while maintaining `FG_SSIM=0.8752` (`+0.0290` over `static_mid`).
- **Observed trade-offs**: Adaptive boosting on `ChartQA` (`applied_gain=1.141`) lowers `coco_nat clip_fid` by `27.5%` (`0.02330 -> 0.01689`) but raises `chartqa_sci clip_fid` (`0.08003 -> 0.09009`, overall `0.03767` vs `0.03545`), and `ChartQA` 75%-crop detection remains lower than `ltw_cal_plus_static_mid` (`81.33%` vs `85.67%`).

### 2. Track A: ChartQA-500 Pareto Frontier (`Janus-Pro-7B 4-bit`, Unbudget-Locked MGDA)

Measured on `500` public `ChartQA` test queries (`n_train=60`, peak VRAM `18.34 GB`; [JSON](docs/results/stage_t1_chartqa500_pareto_summary.json)):

| `delta` | Method | ChartQA Relaxed Acc | `mean_z_text` | TPR ($Z > 2.712$) | Mean Gate `p_t` | Num / Non-Num `p_t` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| — | `no_wm` | `0.396` | `-0.475` | `0.6%` (Emp. FPR) | `0.000` | — |
| `3.5` | `static` | `0.306` | `5.492` | `87.6%` | `1.000` | `1.000` / `1.000` |
| `3.5` | `ltw_entropy_only` | `0.374` | `3.514` | `65.8%` | `0.503` | `0.347` / `0.537` |
| `3.5` | `cm_ltw` | **`0.402`** | `2.293` | `40.4%` | `0.330` | **`0.181`** / `0.363` |
| `4.5` | `static` | `0.256` | `7.507` | `92.6%` | `1.000` | `1.000` / `1.000` |
| `4.5` | `ltw_entropy_only` | **`0.360`** | `3.899` | **`69.4%`** | `0.449` | `0.321` / `0.477` |
| `4.5` | `cm_ltw` | `0.350` | `3.384` | `62.6%` | `0.385` | **`0.228`** / `0.418` |
| `5.5` | `static` | `0.174` | `9.330` | `95.6%` | `1.000` | `1.000` / `1.000` |
| `5.5` | `ltw_entropy_only` | **`0.392`** | `2.980` | `54.6%` | `0.251` | `0.155` / `0.272` |
| `5.5` | `cm_ltw` | `0.370` | `3.159` | **`56.0%`** | `0.273` | **`0.138`** / `0.303` |

Both selective methods prevent `static` accuracy collapse (`30.6% -> 17.4%`), and `cm_ltw` consistently suppresses numeric-token watermarking (`p_t_numeric = 0.138–0.228`); however, on short text-only ChartQA answers without budget locking, `cm_ltw` does not strictly Pareto-dominate `ltw_entropy_only`.

### 3. Track A: Joint Multimodal Attack Robustness (`Janus-Pro-7B 4-bit`, $N=200$)

Evaluated on `200` `ChartQA` + generated figure pairs (`delta_text=4.5`, `delta_vis=3.2`, peak VRAM `18.34 GB`, `sidak_threshold=2.712`; [JSON](docs/results/stage_t2_joint200_final_joint_summary.json)):

| Method ($N=200$) | ChartQA Acc | CLIPScore | PSNR (dB) | `z_v` (Clean / JPG50) | Clean / RewTxt (`Qwen-3B`) | KeepTxt+JPG50 (`Linear` → `Šidák`) | KeepTxt+Noise (`Linear` → `Šidák`) | Splice AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_wm` | `0.440` | `22.052` | `100.0` | `-0.00` / `0.06` | `4.5%` (FPR) / `2.0%` | `0.0%` → `2.0%` | `1.0%` → `2.0%` | — |
| `static` | `0.285` | `21.941` | `12.93` | `30.20` / `1.86` | `100%` / `100%` | `100.0%` → **`100.0%`** | `100.0%` → **`100.0%`** | **`0.9999`** |
| `ltw_entropy_only` (`static_vis`) | **`0.435`** | `22.078` | `13.25` | `30.23` / `1.82` | `100%` / `100%` | `84.5%` → `91.5%` | `88.0%` → `90.5%` | `0.9848` |
| `cm_ltw` (VQ spatial mask) | `0.420` | **`22.251`** | **`14.19`** | `16.51` / `0.82` | `100%` / `100%` | `66.5%` → `84.5%` | `76.0%` → `86.0%` | `0.9443` |

On discrete VQ-VAE (`Janus-Pro-7B`, where VQ re-encoding keeps `PSNR` at `12.93–14.19 dB`), naive spatial masking without Track B's exact-RMS normalization, invertibility weighting, and domain-adaptive gain trades `-7.0%` Šidák JPG50 TPR (`84.5%` vs `91.5%`) and `-0.0405` splice AUROC (`0.9443` vs `0.9848`) for `+0.94 dB` PSNR (`14.19` vs `13.25`), empirically highlighting the advantage of continuous Flow-Matching latent watermarking (`Show-o2`).

*(Prior smaller-scale Stage D1 $N=200$ details remain archived in [STAGE_D1_LARGE200_RESULTS.md](docs/STAGE_D1_LARGE200_RESULTS.md).)*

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
│   ├── LARGE_SCALE_BENCHMARK_RESULTS.md# Full 4-stage large-scale benchmark report (ZH)
│   ├── UNIFIED_V3_200_RESULTS.md       # Leak-free unified N=200 & bottleneck diagnosis (ZH)
│   ├── results/
│   │   ├── attack_sweep_dense_grid_eval.json
│   │   ├── attack_sweep_l1f70_summary.json
│   │   ├── attack_sweep_summary.json
│   │   ├── e1_decoupling_200_summary.json
│   │   ├── e2_cost_benchmark_summary.json
│   │   ├── e3_binding_200_summary.json
│   │   ├── e4_sync_ablation_200_summary.json
│   │   ├── stage_a_diagnostics_summary.json
│   │   ├── stage_d1_large200_summary.json
│   │   ├── stage_d2_large600_summary.json
│   │   ├── stage_c3_ablation100_summary.json
│   │   ├── stage_t1_chartqa500_pareto_summary.json
│   │   ├── stage_t2_joint200_final_joint_summary.json
│   │   ├── unified_v3_200_adaptive_bg_attack_summary.json
│   │   ├── unified_v3_200_external_baselines_summary.json
│   │   ├── unified_v3_200_regen_summary.json
│   │   ├── unified_v3_200_summary.json
│   │   ├── unified_v3_200_text_external_baselines_summary.json
│   │   └── unified_v3_600_summary.json
├── paper/                              # ICML 2027 LaTeX manuscript & outline
├── scripts/
│   ├── 01_extract_cache.py             # Extract offline feature cache shards
│   ├── 02_train_selector.py            # Train CrossModalSelector with MGDA
│   ├── run_stage2_chartqa_pareto.py    # ChartQA-200/500 Pareto frontier (Janus-Pro-7B)
│   ├── run_stage2_visual_spatial.py    # Visual spatial selectivity evaluation
│   ├── run_final_joint_7b.py           # 7B joint dual-modality attack evaluation
│   ├── run_phase3_transfer_7b.py       # 1B -> 7B 4-bit zero-shot transfer
│   ├── run_track_b_showo2.py           # Show-o2 Track B baseline evaluation
│   ├── run_stage_b1_train_and_readability.py
│   ├── run_stage_b2_joint_eval.py
│   ├── run_stage_c1_showo2_v2.py       # Show-o2 v2 joint attack suite
│   ├── run_stage_c2_adaptive_ablation.py
│   ├── run_stage_d1_large200.py        # Large-scale 200/600-sample Show-o2 evaluation
│   ├── run_large_scale_pipeline.py     # Resumable 4-stage large-scale benchmark runner
│   ├── run_unified_v3_200.py           # Leak-free unified V3 N=200/600 benchmark
│   ├── run_regen_attack_200.py         # Flow-Matching generative regeneration attack eval
│   ├── plot_paper_figures_v3.py        # Generate V3 paper figures (docs/figures/)
│   └── plot_paper_figures.py           # Legacy figure script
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
- **Large-Scale 4-Stage Pipeline**:
  - `python scripts/run_large_scale_pipeline.py` — Runs Show-o2 (`N=600` + `N=100` ablation) and Janus-Pro-7B 4-bit (`N=500` + `N=200`) sequentially with resume support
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
- [Large-Scale 4-Stage Benchmark Report (ZH)](docs/LARGE_SCALE_BENCHMARK_RESULTS.md)
- [Leak-Free Unified N=200 & Bottleneck Report (ZH)](docs/UNIFIED_V3_200_RESULTS.md)
- [Large-Scale JSON Summaries](docs/results/)
