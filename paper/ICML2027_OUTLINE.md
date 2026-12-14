# ICML 2027 Paper Blueprint: CM-LTW

> **Target Venue**: ICML 2027 (Abstract: Jan 14, 2027; Full Paper: Jan 22, 2027 AoE)  
> **Format**: ICML 2-column LaTeX, **8 pages main body** (excluding references & appendix)  
> **Repository Ground Truth**: All metrics map 1-to-1 to archived JSON files in `docs/results/` and figures in `docs/figures/`.

---

## Title & Abstract (Page 1, ~0.4 pages)

- **Working Title**:  
  **CM-LTW: Cross-Modal Selective Watermarking for Unified Multimodal Generation**  
  *(Subtitle option: Balancing Fidelity, Asymmetric Robustness, and Anti-Splicing in AR + Flow-Matching Models)*

- **Abstract Structure (~180 words)**:
  1. **Problem**: Unified multimodal models (`Show-o2`, `Janus-Pro`) jointly generate coupled text and images from a single backbone, exposing a three-way tension that single-modality watermarks cannot solve simultaneously: preserving sensitive foreground/numeric fidelity, surviving asymmetric multimodal attacks (paraphrasing + cropping/regeneration), and detecting cross-modal text-image splicing.
  2. **Method**: We present **CM-LTW**, keeping the multimodal backbone completely frozen while attaching a `21,570`-parameter cross-modal selector trained offline via GradNorm MGDA, dual-layer HMAC/SimHash key anchoring, L1-normalized foreground-floored (`p_v >= 0.70`) mid-trajectory Flow-Matching visual injection with `dense_to_0.3` crop synchronization, frequency-stratified Unigram text watermarking (`Freq-Unigram`), and a Šidák-calibrated Max-Stouffer detector (`FPR <= 1%`).
  3. **Verified Results**:
     - On a leak-free `N=600` (`300 MS-COCO + 300 ChartQA`) `Show-o2-1.5B` benchmark at iso-energy (`gain = 1.000`), CM-LTW improves fidelity (`LPIPS = 0.1012`, `FG_SSIM = 0.8468`), attains `98.67%–100.0%` joint TPR across 7 standard `rew1 + image` attacks, `90.17%` on `crop50`, and `0.9991` `Splice J50 AUROC` at `0.50%–0.67%` empirical FPR.
     - Compared with paired external image SOTA (`Tree-Ring`, `Gaussian Shading`, `N=200`), CM-LTW achieves `5.4×–5.8×` lower `LPIPS`, `~1.6×–2.0×` lower `CLIP-FID`, single-pass crop robustness (`99.5%/89.5%` vs `0.5%–21.0%`), and `1.0000` splice AUROC (vs `0.5000`), while honestly noting that initial-noise $z_0$ baselines outperform mid-trajectory injection under heavy `regen_t50` (`95.5%–98.5%` vs `62.0%` image-only / `83.0%` joint).
     - Against paired external text SOTA (`Unigram-Watermark`, `SynthID-Text`, `N=200`), `Freq-Unigram` eliminates unstratified Unigram's `0%–60%` seed-dependent FPR instability while outperforming `KGW-LTW` (`9.5%`) and `SynthID-Text` (`0.5%`) by `3.2×–60×` under `Qwen2.5-3B` paraphrasing.
     - Under white-box oracle background degradation (`no_wm` `FG_SSIM = 0.9852`, `BG_SSIM = 0.1392`), the `p_v >= 0.70` floor maintains `100.0%` TPR (`95% CI [1.000, 1.000]`) and `0.9999` splice AUROC.

---

## Section-by-Section 8-Page Budget

### §1. Introduction (Pages 1–2, ~1.25 pages)
- **Motivation**: Unified multimodal generation requires simultaneous provenance over text and images without retraining the base model. Single-modality baselines fail along three axes:
  1. *Fidelity collapse*: initial-noise $z_0$ visual watermarks (`Tree-Ring`, `Gaussian Shading`) shift global layout and chart semantics (`LPIPS = 0.54–0.58`; **Fig. 5**), while static text watermarking collapses numeric chart reasoning (`ChartQA` drops `30.6% -> 17.4%` on `Janus-Pro-7B`).
  2. *Asymmetric attack vulnerability*: LLM paraphrasing breaks context-window text watermarks (`SynthID-Text: 0.5%`, `KGW-LTW: 9.5%`), while cropping breaks unsynchronized latent image watermarks (`Tree-Ring: 1.5%`, `Gaussian Shading: 0.5%` on `crop50`).
  3. *Splicing blindness*: independent watermarks yield `0.5000` AUROC when a watermarked image is paired with mismatched or clean text.
- **Contributions (4 crisp bullets)**:
  1. **Backbone-Agnostic Cross-Modal Selector (`<1M` params)**: `21,570`-parameter `CrossModalSelector` trained offline on cached `.pt` shards via GradNorm MGDA.
  2. **Continuous Flow-Matching Carrier**: Mid-trajectory (`steps 4..14` of `20`) velocity injection with L1 normalization, invertibility weighting, domain-adaptive gain, `p_v >= 0.70` foreground floor, and `dense_to_0.3` crop synchronization.
  3. **Frequency-Stratified Text Carrier (`Freq-Unigram`)**: Eliminates unstratified Unigram's `0%–60%` seed FPR drift on large vocabularies (`151,936` tokens) with numeric token protection.
  4. **Full Leak-Free, External-SOTA & Adaptive-Adversary Evaluation**: Cross-paradigm evaluation (`Show-o2-1.5B` & `Janus-Pro-7B 4-bit`) on a single 24GB GPU.
- **Anchor Figure**: **Fig. 1** (`docs/figures/cm-ltw-architecture.svg`, exported cleanly to PDF for LaTeX).

---

### §2. Related Work (Pages 2–3, ~0.75 pages)
- **Text Watermarking**: `KGW` (Kirchenbauer et al., ICML'23), entropy-selective `LTW`, `Unigram-Watermark` (Zhao et al., ICLR'24), and `SynthID-Text` (Dathathri et al., Nature'24).
- **Diffusion & Flow-Matching Visual Watermarking**: Initial-noise spectral/bit-block schemes (`Tree-Ring`, Wen et al., NeurIPS'23; `Gaussian Shading`, Yang et al., CVPR'24).
- **Unified Multimodal Models**: Discrete AR+VQ (`Janus-Pro`) vs hybrid AR + Flow Matching (`Show-o2`). Position CM-LTW as bridging both modalities and both generative paradigms under strict calibrated FPR control.

---

### §3. Method: CM-LTW (Pages 3–5, ~2.0 pages)
- **3.1 Problem Formulation & Threat Model**: Formalize unified $(T, I)$ generation, asymmetric attacks $(A_T, A_I)$, cross-modal splicing $(T', I)$, and adaptive foreground-preserving background attacks.
- **3.2 Lightweight Cross-Modal Selector & Offline GradNorm MGDA**: Scale-invariant features ($H_t$, $A_{t\to v}^{\text{mid}}$, $\hat{M}_v$, running budget ratios), `Gumbel-Sigmoid` stochastic gating, offline shard caching, and GradNorm MGDA balancing fidelity vs detectability surrogates.
- **3.3 Dual-Layer Key Anchoring (`DualLayerKeyManager`)**: Layer-1 independent HMAC-SHA256 keys $(k_{\text{text}}, k_{\text{vis}})$ + Layer-2 32-bit `all-MiniLM-L6-v2` SimHash LSH coupling bound to `37.5%` orthogonal visual channels (`bind_channel_frac=0.375`).
- **3.4 Selective Mid-Trajectory Flow-Matching Carrier**: Euler ODE mid-trajectory velocity injection (`steps 4..14`, `time_shifting_factor=3.0`), L1 gate normalization, `p_v >= 0.70` foreground floor, invertibility weighting, domain-adaptive gain (`[0.82, 1.30]` calibrated by `x1_raw_var`, iso-gain `1.000`), 15-step ODE inversion, and `dense_to_0.3` crop synchronization (`tau_sync = 4.0258`).
- **3.5 Frequency-Stratified Text Carrier (`Freq-Unigram`)**: 400-sample disjoint corpus frequency stratification (`gamma = 0.5, delta = 4.5`) with `skip_numeric = True`.
- **3.6 Calibrated Max-Stouffer Detector**: Combines $(Z_{\text{text}}, Z_{\text{vis}}, Z_{\text{bind}})$ under Šidák calibration (`th = 2.7119` for `FPR <= 1%`).

---

### §4. Experimental Setup (Page 5, ~0.75 pages)
- **Models & Hardware**: `Show-o2-1.5B` (primary Track B, `16.68 GB` peak VRAM) and `Janus-Pro-1B / 7B 4-bit` (Track A, `18.34 GB` peak VRAM) on a single 24GB GPU.
- **Suites**: Leak-free `N=600` (`300 MS-COCO + 300 ChartQA`, `max_new_tokens=220`, zero GT numeric leak), paired `N=200` (`100 MS-COCO + 100 ChartQA`, seed `2026`), `N=100` component ablation (`50 COCO + 50 ChartQA`), and `Janus` `ChartQA-500` / `Joint-200`.
- **Attacks & Calibration**: 10 standard image attacks, 2 FM regeneration attacks (`regen_t75`, `regen_t50`), 2 adaptive background attacks (`adv_gray_bg`, `adv_white_bg`), 4 text attacks (`clean, rew1, rew2` via `Qwen2.5-3B-Instruct`, `trunc50`), and cross-modal splicing (`(i + 37) % n`), all strictly calibrated to `FPR <= 1%` on `no_wm`.

---

### §5. Main Results & Analysis (Pages 5.75–7.5, ~2.75 pages)
- **5.1 Leak-Free Unified Benchmark (`N=600`)** — **Table 1** (`docs/results/unified_v3_600_summary.json`), **Fig. 2** (`fig1_v3_600_joint_robustness.pdf`), **Fig. 3** (`fig2_v3_600_fidelity_domain.pdf`):
  - `funi_plus_adap_l1f70` vs `baseline_kgw_fixed` & `funi_plus_fixed` at iso-gain `1.000`.
- **5.2 Paired External Image Baselines & Regeneration (`N=200`)** — **Table 2** (`docs/results/unified_v3_200_external_baselines_summary.json`, `docs/results/unified_v3_200_regen_summary.json`, `docs/results/unified_v3_200_summary.json`) + **Fig. 5** (`fig5_qualitative_comparison.pdf`):
  - `Tree-Ring` & `Gaussian Shading` vs `funi_plus_adap_l1f70`: fidelity (`0.1010` vs `0.5439 / 0.5848` LPIPS), `CLIP-FID` (`0.08211` vs `0.16532 / 0.13317`), crops (`99.5%/89.5%` vs `0.5%–21.0%`), `regen_t75/t50` (`96%/62%` img-only, `98%/83%` joint vs `100%/95.5%–98.5%`), and splice AUROC (`1.0000` vs `0.5000`).
- **5.3 Paired External Text Baselines (`N=200`)** — **Table 3** (`docs/results/unified_v3_200_text_external_baselines_summary.json`):
  - `SynthID-Text` (`PPL=5.114`, `CLIP-Sim=0.8440`, `rew1=0.50%`), `Unigram-Watermark` (10-seed FPR drift `0.00%–60.00%`; `seed=202406` `rew1=47.50%`, `PPL=8.145`), `funi_d45` (`rew1=30.00%`, `PPL=11.008`, eliminating seed FPR drift).
- **5.4 Ablations, Adaptive Attacks & Cross-Architecture Discrete VQ** — **Table 4**, **Fig. 4a** (`fig3_ablation_and_regen.pdf`), **Fig. 4b** (`fig4_janus_cross_arch.pdf`):
  - `N=100` ablation (`docs/results/stage_c3_ablation100_summary.json`): `sel_exact_rms -> +inv_aware -> sel_domain_adaptive_v2` (`Chart DblJ50: 74% -> 90% -> 98%`, `Splice J50 = 0.9985`).
  - `N=200` adaptive background attacks (`docs/results/unified_v3_200_adaptive_bg_attack_summary.json`): `100.0%` (`[1.000, 1.000]`) TPR and `0.9999–1.0000` splice AUROC at `0.00%` FPR even under white-box oracle preserving `98.52%` foreground SSIM (`mean_zv` drops slightly `11.11 -> 9.97` vs `funi_plus_fixed`).
  - `Janus-Pro-7B 4-bit` (`docs/results/stage_t1_chartqa500_pareto_summary.json`, `docs/results/stage_t2_joint200_final_joint_summary.json`): selector prevents `static` ChartQA collapse (`30.6% -> 17.4%`), but discrete VQ re-encoding limits spatial masking (`PSNR = 14.19 dB`, `-7.0%` Šidák JPG50 TPR).

---

### §6. Limitations, Trade-offs & Impact Statement (Page 8, ~0.5 pages)
1. **Heavy Regeneration vs. Fidelity**: Mid-trajectory velocity injection trails $z_0$ watermarks on `regen_t50` image-only TPR (`62.0%`, lifted to `83.0%` jointly vs `95.5%–98.5%`) in exchange for `5.4×–5.8×` lower LPIPS and `~2×` lower CLIP-FID.
2. **Fluency Cost of Frequency Stratification**: `funi_d45` increases `Qwen3B PPL` (`5.132 -> 11.008`) and reduces `CLIP-Text Sim` (`0.8067 -> 0.7608` on `N=600`) to guarantee seed-invariant FPR control.
3. **Evaluation Scope Caveats**: `Tree-Ring` used single-pass inversion without exhaustive translation/scale grid search (while CM-LTW used `dense_to_0.3` sync); main `N=600` runs used a single master seed (`2026`), supplemented by `B=2000` bootstrap CIs on adversarial suites.
4. **Discrete VQ Limitation**: `Janus-Pro-7B` VQ-VAE discretization restricts spatial selectivity gains relative to continuous Flow-Matching models.
5. **Impact Statement**: Provenance & cross-modal splicing defense benefits vs false-accusation risk mitigated via `<= 1%` calibrated FPR.

---

## Appendix Blueprint (Unlimited Pages)
- **Appendix A**: Statistical calibration proofs & empirical diagnostics (Šidák threshold, `tau_sync = 4.0258`, `Tree-Ring / 1.25` variance calibration, 10-seed Unigram FPR drift table).
- **Appendix B**: Hyperparameters, `21,570`-param `CrossModalSelector` architecture, GradNorm MGDA training setup, and single-GPU runtime/VRAM profile.
- **Appendix C**: Complete per-domain (`coco_nat` vs `chartqa_sci`) numerical tables for all 14 visual attacks and 4 text attacks.
- **Appendix D**: Extended qualitative visual grids and sample generated/paraphrased texts.
