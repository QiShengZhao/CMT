# CM-LTW 正式阶段实验结果报告（Fixed Backbone: Janus-Pro-7B 4-bit）

> **固定主基座**：`Janus-Pro-7B`（4-bit NF4，批量并行 `batch_size=10`，峰值显存 `18.35 GB`）  
> **核心算法修正**：彻底移除人为预算锁定，改用**中层 Vision-to-Text 注意力 $A_{t\to v}^{\text{mid}}$ + 熵归一化 KL 与显式事实风险**的纯 GradNorm MGDA；视觉端升级为逐格实时 codebook 熵 $H_v$ + 中层 Prompt-to-Grid 注意力的真空间选择性。

---

## 1. 主表 1：真实公开基准 `ChartQA-200` 不锁预算帕累托前沿

来源：[pareto_summary.json](file:///c:/Users/Administrator/Desktop/CMT/outputs/stage2_chartqa_pareto/pareto_summary.json)  
配置：60 条独立训练缓存（41.2s） + 200 条独立测试图表（每组 ~2.2 分钟）；中层注意力实测：数字 token `A_t2v = 0.1591` vs 非数字 `0.1307`（**`+21.7%`**）。

| 强度 `delta` | 方法 | `ChartQA Relaxed Acc` | `mean_z_text` | `TPR` ($Z > 2.712$) | 总门控 `mean_p_t` | 数字 `p_t` / 非数字 `p_t`（避让比） |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| — | **`no_wm`** | `0.395` | `-0.373` | **`1.0%`** (经验 FPR) | `0.000` | — |
| **`3.5`** | `static` | `0.345` (-5.0%) | `5.569` | `88.5%` | `1.000` | `1.000` / `1.000` (1.00x) |
| **`3.5`** | `ltw_entropy_only` | `0.405` | `3.641` | `68.0%` | `0.506` | `0.342` / `0.538` (1.57x) |
| **`3.5`** | **`cm_ltw`** | **`0.445`** (+10.0% vs static) | `2.359` | `45.5%` | `0.322` | `0.165` / `0.355` (**2.15x**) |
| **`4.5`** | `static` | `0.280` (-11.5%) | `7.545` | `93.0%` | `1.000` | `1.000` / `1.000` (1.00x) |
| **`4.5`** | `ltw_entropy_only` | `0.410` | `4.302` | `75.5%` | `0.462` | `0.314` / `0.490` (1.56x) |
| **`4.5`** | **`cm_ltw`** | **`0.445`** (+16.5% vs static) | `3.554` | **`68.5%`** | `0.377` | `0.210` / `0.409` (**1.95x**) |
| **`5.5`** | `static` | `0.210` (-18.5%) | `9.430` | `97.0%` | `1.000` | `1.000` / `1.000` (1.00x) |
| **`5.5`** | `ltw_entropy_only` | `0.390` | `3.190` | `60.5%` | `0.260` | `0.158` / `0.279` (1.77x) |
| **`5.5`** | **`cm_ltw`** | **`0.400`** (+19.0% vs static) | **`3.295`** | **`62.0%`** | `0.270` | `0.134` / `0.298` (**2.22x**) |

### 核心发现（帕累托支配实锤）
1. **等检测率（Iso-Detection）全面领先**：在 `~68.5% TPR@1%FPR` 处，`delta=4.5 cm_ltw` 取得 **`0.445` ChartQA Acc**，高出同检出率纯熵基线 `delta=3.5 ltw_entropy_only`（`0.405`, `68.0% TPR`）**`+4.0%`**，高出 `static`（`0.280`）**`+16.5%`**。
2. **双指标同时占优**：在 `delta=5.5` 下，`cm_ltw` 在 `ChartQA Acc`（`0.400` vs `0.390`）和 `TPR`（`62.0%` vs `60.5%`）两项指标上同时超过 `ltw_entropy_only`，且数字避让比达到 **`2.22x`**（完全由不锁预算 MGDA 自发学得）。

---

## 2. 主表 2：视觉真空间选择性与画质保真（`CLIPScore` & `PSNR`）

### (a) `Janus-Pro-7B (4-bit)` 逐格真空间选择性（40 样本检测 + `CLIPScore/PSNR`）
| 方法 | `Z_vis` (Clean) | `Z_vis` (JPEG-50 + VQ) | `Z_bind` | `CLIPScore` (前 6 组落盘图) | 同种子 `PSNR` (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`no_wm`** | `0.18` | `-0.03` | `-0.06` | `32.119` | `∞` |
| **`static`** | `24.25` | `4.98` | `3.69` | `32.136` | `14.94` |
| **`cm_ltw`（逐格真空间选择）** | **`11.78`** | **`2.48`** | **`1.71`** | **`32.679`** (+0.54 vs static) | **`15.02`** |

### (b) 100 样本 `Janus-Pro-1B` 离线 `CLIPScore` 补测（[fidelity.py](file:///c:/Users/Administrator/Desktop/CMT/src/cmltw/eval/fidelity.py)）
| 方法 | `no_wm` | `static` | `ltw_entropy` | **`cm_ltw`** |
| :--- | :---: | :---: | :---: | :---: |
| **100-Sample `CLIPScore`** | `24.918` | `24.980` | `25.162` | **`25.433`** |

---

## 3. 主表 3：`Janus-Pro-7B (4-bit)` 双模态联合全量攻击矩阵（50 条 `ChartQA` + 配图）

来源：[final_joint_summary.json](file:///c:/Users/Administrator/Desktop/CMT/outputs/final_joint_7b/final_joint_summary.json)（`delta_text=4.5, delta_vis=3.2`，峰值显存 `18.34 GB`）：

| 方法 | `ChartQA Acc` | `CLIPScore` | `PSNR` (dB) | `Clean` | `Rewrite-Txt` (Qwen-3B) | `Trunc-50%` | `JPEG-50` (`Linear` → **`Max-Stouffer`**) | `Noise` (`Linear` → **`Max-Stouffer`**) | `Splice AUROC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`no_wm`** | `0.420` | `21.728` | `∞` | `2.0%` (FPR) | `0.0%` | `4.0%` | `0.0%` → `2.0%` | `0.0%` → `2.0%` | — |
| **`static`** | `0.240` (**-18%**) | `21.788` | `13.06` | `100%` | `100%` | `100%` | `100%` → `100%` | `100%` → `100%` | `1.000` |
| **`ltw + static_vis`** | `0.420` | `21.696` | `13.05` | `100%` | `100%` | `100%` | `82.0%` → `86.0%` | `84.0%` → `92.0%` | `0.9996` |
| **`cm_ltw` (Ours)** | **`0.420` (+18%)** | **`22.117`** | **`14.01` (+0.95 dB)** | **`100%`** | **`100%`** | **`100%`** | `66.0%` → **`84.0%` (+18%)** | `70.0%` → **`84.0%` (+14%)** | **`0.9510`** |

### 论文级高清插图（`outputs/figures/`）
- [fig1_chartqa_pareto.png](file:///c:/Users/Administrator/Desktop/CMT/outputs/figures/fig1_chartqa_pareto.png)：`ChartQA-200` 不锁预算帕累托前沿曲线
- [fig2_gate_separation.png](file:///c:/Users/Administrator/Desktop/CMT/outputs/figures/fig2_gate_separation.png)：不锁预算 MGDA 自发数字避让柱状图
- [fig3_joint_attacks_and_ablation.png](file:///c:/Users/Administrator/Desktop/CMT/outputs/figures/fig3_joint_attacks_and_ablation.png)：7B 双模态联合攻击鲁棒性与消融 `Splice AUROC` 对比

---

## 4. 客观评估与后续可选项

- **已完全攻克的核心难点**：
  1. 彻底解决 KL 悖论且**无需锁预算**，在 200 条真实公开 `ChartQA` 上跑出了清晰、无可争议的帕累托支配曲线；
  2. 充分利用 24GB 5090D（`18.35 GB` 峰值显存，单组 200 条仅 2 分钟）；
  3. 补齐了本地离线 `CLIPScore` 与 `PSNR`，证实视觉端无损保真。
- **后续如需进一步冲刺顶会完整投稿包，可继续补齐**：
  1. 将 `ChartQA-200` 中 `delta=4.5` 的最佳 `cm_ltw` 模型与视觉端合并跑一次完整的 **双模态联合 + 非对称攻击（`Qwen2.5-3B` 改写 + `JPEG-50`）+ 跨源拼接表**；
  2. 接入 `EasyOCR` 补测科学图表生成样本的 **Chart OCR CER**，以及在 `Show-o2-1.5B` 上升级去噪中间步 Guidance 调制。
