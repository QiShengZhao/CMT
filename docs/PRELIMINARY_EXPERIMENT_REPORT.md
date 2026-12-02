# CM-LTW 前期预实验总结报告（Preliminary Experiment Report）

> **项目名称**：Cross-Modal Selective Watermarking for Unified Multimodal Generation (CM-LTW)  
> **实验时间**：2026-12-01  
> **硬件环境**：单张 `NVIDIA GeForce RTX 5090 D v2`（24GB VRAM），全程本地开源模型，零付费 API  
> **报告定位**：客观复盘前期可行性验证（Proof-of-Concept）的全部实测数据、已验证结论、暴露的机制性问题及下一阶段讨论议题

---

## 1. 总体结论（Executive Verdict）

| 评估维度 | 结论 | 关键依据 |
| :--- | :---: | :--- |
| **研究动机与痛点真实性** | **成立** | 静态水印显著损伤科学数值准确率（`-8.7%`）；真实 `Qwen2.5-3B` 改写与 `JPEG-50`/`Crop-50` 可单端洗白至 `0%–3%` |
| **单卡低算力与双架构可行性** | **成立** | 单卡 24GB 跑通 `Janus-Pro-1B`、`Janus-Pro-7B (4-bit, 8.14GB)`、`Show-o2-1.5B (6.2GB)`；`<1M` 选择器（`21,570` 参数）离线训练 ~10s |
| **Step 2（双层锚定 + 校准检测）** | **已验证有效** | 经验误报率 `0.0%`（$\le 1\%$）；非对称回退 `96%–100%`；同源 vs 拼接 `Splice AUROC = 0.93–0.95` |
| **Step 1 & Step 3（跨模态选择性 + MGDA）** | **物理信号成立，但训练目标需重构** | 真实读图时中层（layers 8–15）$A_{t\to v}$ 在数字上高出 `+45.6%`；但裸 KL 损失导致“KL 作弊悖论”（学反），且当前视觉推理存在简化 |

**一句话定性**：课题完全值得正式立项推进；工程底座与检测防拼接框架已就绪，下一阶段的核心攻坚点是**修复文本 KL 目标函数悖论、补齐真视觉空间选择性与公平基线/画质评测**。

---

## 2. 已完成的工程基建与代码资产

所有核心模块已实现并通过 7 项核心单元测试（`pytest -v` 全部通过）：

- **算法核心**（`src/cmltw/`）：
  - 选择器：`CrossModalSelector`（`21,570` 参数）、`SpatialMaskEstimator`（2D 高斯平滑）、`StochasticGate`
  - 密钥与注入：`DualLayerKeyManager`（HMAC-SHA256 独立基密钥 + 32-bit SimHash LSH 弱耦合）、`TextWatermarkInjector`、`VisualARInjector`（支持 `positional` 与 `contextual` 链式定种）、`VisualFMInjector`（Flow Matching 空间噪声/速度场调制）
  - 优化与检测：`GradientNormalizedMGDA`（cosine/L2 + Frank-Wolfe）、可微非对称掩码代理损失、`CalibratedMaxStoufferDetector`（Šidák / Bonferroni 校准）
- **双架构底座适配与本地攻击器**：
  - Track A：[janus_adapter.py](file:///c:/Users/Administrator/Desktop/CMT/src/cmltw/backbones/janus_adapter.py)（`Janus-Pro-1B` / `7B 4-bit` + VQ-VAE 重编码 + 批量 CFG 解码）
  - Track B：[showo2_adapter.py](file:///c:/Users/Administrator/Desktop/CMT/src/cmltw/backbones/showo2_adapter.py)（`Show-o2-1.5B` + `Wan2.1 VAE` + 10 步反向 Euler ODE 反演）
  - 本地攻击：[llm_paraphraser.py](file:///c:/Users/Administrator/Desktop/CMT/src/cmltw/attacks/llm_paraphraser.py)（`Qwen2.5-3B-Instruct` 批量黑盒改写）+ `JPEG-50` / `Crop-50`

---

## 3. 分阶段核心实测数据汇总

### 3.1 Phase 1：100 样本痛点验证（`Janus-Pro-1B` + `Qwen2.5-3B` + VQ-VAE 重编码）
来源：[phase1_full_summary.json](file:///c:/Users/Administrator/Desktop/CMT/outputs/phase1_full/phase1_full_summary.json)、[qualitative_cases.md](file:///c:/Users/Administrator/Desktop/CMT/outputs/phase1_full/qualitative_cases.md)

| 方法（100 样本：50 通用 + 50 科学） | 科学数值准确率 | `Z_text` Clean (TPR@1%FPR) | `Z_text` 改写后 (TPR@1%FPR) | `Z_vis` Clean | `Z_vis` JPEG-50 | `Z_vis` Crop-50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`no_wm`** | `0.420` | — | — | — | — | — |
| **`static`（静态拼接）** | **`0.333` (-8.7%)** | `5.318` (`95.0%`) | **`1.026` (`3.0%`)** | `23.951` | `5.964` (`27.0%`) | **`0.355` (`0.0%`)** |
| **`ltw_entropy`（硬阈值 0.35）** | `0.440` | **`0.717` (`3.0%`)** | `0.439` (`0.0%`) | `24.370` | `6.386` (`31.0%`) | `0.447` (`1.0%`) |

- **定性实锤**：`static` 在 `sci_023` 中将真值 `+1.30 C` 篡改为 `+0.30 C`；在 `sci_004` / `sci_024` 中丢失 `1.86 dB` / `1.42 dB` 并出现公式幻觉。
- **关键教训**：离散 AR 视觉水印在真实 `Crop-50` + VQ 重编码下即使使用 `contextual` 链式定种仍几乎归零（`Z_vis ≈ 0.36`），必须依靠文本端回退或 Track B 连续隐空间方案补充。

---

### 3.2 Phase 2 & Phase 3：CM-LTW 原型、消融与 1B → 7B Zero-Shot 迁移（Track A）
来源：[phase2_summary.json](file:///c:/Users/Administrator/Desktop/CMT/outputs/phase2/phase2_summary.json)、[ablation_summary.json](file:///c:/Users/Administrator/Desktop/CMT/outputs/phase3_ablations/ablation_summary.json)、[transfer_7b_summary.json](file:///c:/Users/Administrator/Desktop/CMT/outputs/phase3_transfer_7b/transfer_7b_summary.json)

#### (a) 消融对比（40 样本，`Janus-Pro-1B`，`delta_vis=2.5, coupling_ratio=0.15`）
| 变体 | 科学数值准确率 | `Z_text` | `Z_vis` | `Z_vis` (JPEG-50) | Šidák TPR (Clean / JPEG-50 / Rewrite) | `Splice AUROC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`full_cm_ltw_tuned`** | `0.383` | **`4.976`** | **`17.401`** | **`4.454`** | **`100%` / `90.0%` / `100%`** | **`0.9288`** |
| `abl_no_cross_signals` | `0.450` | `4.260` | `18.383` | `4.873` | `100%` / `90.0%` / `100%` | `0.9181` |
| `abl_fixed_weights` | `0.350` | `4.660` | `12.474` | `3.768` | `100%` / `92.5%` / `100%` | `0.8453` (-8.3%) |
| `abl_unnorm_mgda` | **`0.300`** | `4.530` | `12.012` | `3.354` | `100%` / `92.5%` / `100%` | `0.8369` (-9.2%) |
| `abl_no_asym_mask` | `0.400` | `4.524` | `11.454` | `3.255` | `100%` / `92.5%` / `100%` | `0.8200` (-10.9%) |

#### (b) 1B → 7B (4-bit NF4) Zero-Shot 迁移（20 样本，零微调）
- **峰值显存**：`8.14 GB`（加载仅 `5.16 GB`）
- **科学数值准确率**：`no_wm = 0.500` → `cm_ltw = 0.533`
- **检测与校准**：经验误报率 `0.0%`；Clean TPR `100%`（`Z_text=3.92`, `Z_vis=21.13`）；`JPEG-50` TPR `85.0%`（`Z_vis=4.75`）；洗文回退 TPR `100%`；跨源绑定 `Z_bind = 3.082` vs 拼接 `0.299`。

---

### 3.3 Track B：跨架构验证（`Show-o2-1.5B`: AR + Flow Matching，30 样本）
来源：[track_b_summary.json](file:///c:/Users/Administrator/Desktop/CMT/outputs/track_b_showo2/track_b_summary.json)

| 方法 | 经验 FPR | 科学数值准确率 | `Z_text` / `Z_vis` | `Z_vis` (JPEG-50 + 反向 ODE) | Šidák TPR (Clean / JPEG-50 / Rewrite) | `Splice AUROC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`no_wm`** | `0.0%` | `0.4667` | — | — | — | — |
| **`static`** | — | `0.4667` | `4.099` / `17.207` | `8.761` | `100%` / `86.7%` / `100%` | **`0.9589`** |
| **`cm_ltw`** | — | **`0.4889`** | `4.215` / `6.293` | `3.543` | `100%` / `83.3%` / `96.7%` | `0.7811` |

- **工程发现**：`Show-o2` 内置 `Qwen2SdpaAttention` 在回退 `output_attentions=True` 时有 KV Cache 退化 Bug，已改用 `output_hidden_states=True` 绕过；反向 10 步 Euler ODE 反演直接可用。

---

### 3.4 专项机理诊断：20 样本真实 Image-to-Text 跨模态选择性验证
来源：[summary.json](file:///c:/Users/Administrator/Desktop/CMT/outputs/verify_true_selectivity/summary.json)

1. **视觉注意力层位发现**：
   - **中层（layers 8–15）**：数字 token 的真实 Vision-to-Text 注意力 `A_t2v = 0.1698` vs 非数字 `0.1166`（**高出 `+45.6%`**），熵 `H_t = 0.0045` vs `0.0873`（低 **19.4 倍**）。
   - **末层（layers 20–23）**：数字 `0.0646` vs 非数字 `0.0806`（受 Attention Sink 干扰倒挂）。
2. **发现“KL 梯度作弊悖论”**：
   - 在严格锁定 60% 预算时，`entropy_iso`（避开低熵数字：`p_t_num=0.043` vs `p_t_non_num=0.746`）将 `Z_text` 从 `static_iso` 的 `2.115`（`40%` TPR）提升至 **`3.732`（`70%` TPR）**；
   - 而直接最小化裸 `A_t2v * KL` 的 `cm_ltw_iso` 因为低熵数字的原始 KL 天然趋近于 0，反而把 `96.9%` 预算塞进数字 token，导致 `Z_text` 跌至 `1.050`（`15%` TPR）。

---

## 4. 前期暴露的 5 个核心问题（下一阶段必须正面解决）

1. **文本损失函数存在 KL 悖论**：不能用裸 KL 做 $\mathcal{L}_{\text{text}}$，需改为**熵归一化 KL（$\mathrm{KL} / (H_t + \epsilon)$）**或**显式门控敏感度惩罚（$p_t \cdot A_{t\to v}$）**，并加入**显式总预算控制**，防止 `p_t_mean` 退化为 `0.98` 或学反。
2. **上下文需升级为真实多模态交错（Image-then-Text / Text-then-Image）**：前期 Phase 1–3 的文本生成没有图像 token 在 KV Cache 中，下一阶段需在真实看图写报告（如 `Janus-Pro-7B` 读科学图表）中提取**中层（middle layers）$A_{t\to v}$**。
3. **视觉端需实现真正的空间选择性**：
   - Track A（`Janus-Pro`）：取消 `step 0` 常数广播，改为逐格/分块利用实时 codebook 熵 $H_v$ 与 Prompt-to-Grid 注意力；
   - Track B（`Show-o2`）：将空间掩码提取与 Guidance 调制从纯白噪声 $z_0$ 移至**去噪中间步**（如 $t \in [0.3, 0.6]$），并调高安全区 `gamma_vis` 以修复 `Splice AUROC`。
4. **基线公平对齐（Iso-Detection / Iso-Budget）**：不再对比被饿死的硬阈值 `ltw_entropy (3%)`，改为在**相同检测率或相同预算**下公平对比 `Static`、`Calibrated LTW`、`UniMark` 与 `CM-LTW`。
5. **补齐完整保真度评测指标**：接入 `PPL`、`CLIPScore`、`LPIPS`、`FID` 与 `Chart OCR CER`（使用本地 `EasyOCR` / `PaddleOCR`），并用读图能力更强的 `Janus-Pro-7B` 测试图表数值准确率。

---

## 5. 建议的下一阶段讨论议题

在启动正式主实验前，我们可以先对齐以下 4 个决策点：
1. **主实验底座定位**：是否将 `Janus-Pro-7B (4-bit)` 作为读图科学摘要主测底座（解决 1B 模型本身读图 OCR 能力不足的问题），`Janus-Pro-1B` 与 `Show-o2-1.5B` 作为双架构轻量对照？
2. **$\mathcal{L}_{\text{text}}$ 修正方案**：优先采用“熵归一化 KL + 显式 $p_t \cdot A_{t\to v}$ 惩罚”还是直接将 LTW 原版期望漂移目标与 $A_{t\to v}$ 结合？
3. **Track B 视觉水印路线**：是在 `Show-o2` 去噪中间步做 **Guidance Watermarking（ICLR 2026）** 空间调制，还是保留初始噪声调制并结合空间高频先验？
4. **评测数据集选型**：是否引入真实公开数据集子集（如 `Uni-SciSum` / `PlotQA` / `ChartQA` + `MSCOCO`/`StoryStream`）替代当前的程序化合成 Prompt？
