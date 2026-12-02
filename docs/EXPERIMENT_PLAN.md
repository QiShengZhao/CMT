# CM-LTW 实验计划（Experiment Plan）

> **项目名称**：Cross-Modal Selective Watermarking for Unified Multimodal Generation (CM-LTW)  
> **参考提案**：[CM-LTW_Research_Proposal_EN.pdf](../CM-LTW_Research_Proposal_EN.pdf)  
> **算力约束**：单张消费级 GPU（16GB–24GB VRAM），全程本地开源模型，零付费 API 调用  
> **周期规划**：5 周（三阶段渐进验证）

---

## 1. 实验目标与核心研究问题（Research Questions）

本实验计划围绕四个核心研究问题展开，以系统验证 CM-LTW 相比单模态简单拼接方案的优越性与实用性：

| 编号 | 研究问题（RQ） | 核心验证指标 |
| :--- | :--- | :--- |
| **RQ1（痛点验证）** | 在原生统一多模态图文交错生成中，朴素拼接单模态水印（如 LTW + 独立图像水印）是否会显著损害敏感内容（数值、公式、图表文字）并在非对称“半洗白”攻击下失效？ | 数值事实准确率下降、Chart OCR CER 上升、非对称攻击下 TPR@1%FPR 骤降 |
| **RQ2（帕累托权衡）** | 引入跨模态敏感度选择器 $g_\theta$ 与三目标梯度归一化 MGDA 后，CM-LTW 能否在相同检测强度下显著提升文本保真度、图像质量与科学图表可读性？ | 固定 1% FPR 下的 TPR vs. PPL / FID / CLIPScore / Numerical Acc / OCR CER 帕累托曲线 |
| **RQ3（抗非对称与拼接）** | 双层密钥锚定（独立基密钥 + LSH 弱耦合）结合 Šidák/Bonferroni 校准的 Max-Stouffer 检测器，能否在单端洗白时实现无损回退，同时有效识别跨源图文拼接？ | 单端攻击 TPR@1%FPR、经验 FPR 校准误差（目标 $\le 1\%$）、拼接检测 $Z_{\text{bind}}$ AUROC |
| **RQ4（组件有效性与跨规模迁移）** | 跨模态信号（$A_{t\to v}, \hat{M}_v$）、梯度归一化 MGDA、Max-Stouffer、可微非对称掩码各自贡献如何？在 1B/1.5B 模型上训练的选择器能否 Zero-Shot 迁移至 7B 量化模型？ | 消融实验退化幅度；7B 4-bit 模型 Zero-Shot 迁移后的检测与保真度保持率 |

---

## 2. 硬件预算与本地开源模型清单

所有实验均在 **单卡 16GB–24GB VRAM** 环境下顺序执行，采用“**冻结底座 + 离线特征缓存 + 轻量选择器训练**”策略避免多模型同时常驻显存。

| 用途 | 模型名称 | 精度 / 显存占用 | 备注 |
| :--- | :--- | :--- | :--- |
| **Track A 底座（离散 AR）** | `Janus-Pro-1B` | FP16 / ~3–5 GB | 主实验与缓存提取 |
| **Track B 底座（AR + Flow Matching）** | `Show-o2-1.5B`（可选 `BLIP3-o-4B`） | FP16 / ~4–6 GB | 主实验与缓存提取 |
| **Zero-Shot 迁移底座（Phase 3）** | `Janus-Pro-7B` / `Show-o2-7B` | 4-bit (NF4) / ~8–12 GB | 仅推理，验证规模无关泛化 |
| **文本改写/截断攻击模型** | `Qwen2.5-3B-Instruct` | FP16 或 4-bit / ~3–6 GB | 本地黑盒攻击，推理前释放底座显存 |
| **句子级 LSH 编码器** | `all-MiniLM-L6-v2` / `bge-small-en-v1.5` | FP16 / <0.5 GB | 用于生成弱耦合语义哈希 |
| **质量评测模型** | `GPT-2` / `Llama-3.2-1B` (PPL)、`CLIP-ViT-L/14` (CLIPScore)、`InceptionV3` (FID)、`PaddleOCR` / `EasyOCR` (Chart OCR) | 独立后处理进程 / <4 GB | 离线批量评测 |

> **显存管理规范**：生成阶段、攻击阶段、评测阶段拆分为独立子进程或显式执行 `del model; torch.cuda.empty_cache()`，确保峰值显存严格低于 15GB（16GB 卡）或 22GB（24GB 卡）。

---

## 3. 实验场景与数据集构建

为避免全量生成耗时过长，实验按阶段采用 **100 / 300–500 / 500–1,000** 样本规模分层构建：

### 3.1 离线特征缓存集（选择器训练用）
- **规模**：500–1,000 条多模态交错 Prompt（覆盖一般图文故事、百科问答、科学图表说明三类，按 4:3:3 比例采样）。
- **划分**：训练集 80%（400–800 条）、验证集 20%（100–200 条）；额外预留 50–100 条用于轻量在线校准（Online Calibration）以修正自回归分布偏移。
- **缓存内容**：冻结底座单次前向推理产出的 token 熵 $H_t$、视觉到文本跨模态注意力 $A_{t\to v}$、文本到网格注意力与中间隐状态先验、视觉容忍度先验（Track A 的 $H_v$ / Track B 的局部隐空间方差与高频能量），以分片 `.pt` 文件落盘。

### 3.2 两大评测场景（测试集独立于缓存集）
1. **场景一：通用图文交错生成（General Interleaved Generation）**
   - **任务**：多轮图文故事续写（Storytelling）与百科图文问答（Encyclopedia Q&A），通过 `<begin_of_image>` 等模态控制符交替生成文本与配图。
   - **规模**：Phase 2 使用 150–250 条测试 Prompt；每条产出 1–2 段文本（150–300 tokens）+ 1–2 张配图。
   - **关注点**：流畅度（PPL）、视觉质量（FID）、图文语义一致性（CLIPScore）。
2. **场景二：科学多模态摘要与报告生成（Scientific Multimodal Generation）**
   - **任务**：对齐 **Uni-SciSum** 设定，给定科学论文摘要/实验数据表格/图表上下文，要求模型生成包含关键数值、公式与配图（如趋势图、柱状图、示意图）的图文报告。
   - **规模**：Phase 2 使用 150–250 条测试样本（含带真值数值与图表标签的参考基准）。
   - **关注点**：视觉锚定文本的数值事实准确率（Numerical Factual Accuracy）、生成图表的后置 OCR 字符错误率（Chart OCR CER）。

---

## 4. 基线方法对比矩阵（Baselines）

在 Track A（`Janus-Pro-1B`）和 Track B（`Show-o2-1.5B`）上分别对比以下基线，确保所有方法在 **相同全局假阳性率（FPR = 1%）** 下进行公平比较：

| 基线组 | 文本水印 | 图像水印 | 跨模态协同 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| **No-WM (Oracle)** | 无 | 无 | 无 | 质量与事实准确率上界 |
| **Baseline 1: Static Naive Union** | KGW / SynthID-Text | Track A: AR Image WM [8]<br>Track B: Guidance WM [7] | 无（静态独立拼接） | 衡量非选择性水印在交错场景的基线退化 |
| **Baseline 2: LTW + Single-Modal Image WM** | LTW（本组 NeurIPS 2025） | 同上（独立单模态图像水印） | 无（仅文本侧选择） | **核心内部基线**，用于剥离“跨模态协同”的净增益 |
| **Baseline 3: UniMark (Default)** | UniMark 默认文本配置 | UniMark 默认图像配置 | 无（工程封装独立运行） | 代表 2025/2026 多模态水印工具链基线 |
| **Ours: CM-LTW** | 跨模态选择器 + 双层锚定 | 跨模态选择器 + 双层锚定 | **完整三目标 MGDA + Max-Stouffer** | 本文完整方法 |

---

## 5. 黑盒攻击与非对称/拼接测试套件

所有攻击均使用本地开源工具实现，覆盖单模态常规攻击、非对称半洗白攻击和跨源拼接攻击：

| 攻击类别 | 具体攻击项 | 参数设置 | 预期检验能力 |
| :--- | :--- | :--- | :--- |
| **Clean（无攻击）** | 原始带水印交错输出 | — | 联合增益 $Z_{\text{joint}}$ 与保真度 |
| **单模态文本攻击** | 轻度/重度 LLM 改写 | 本地 `Qwen2.5-3B-Instruct`，改写强度 prompt（Preserve facts / Heavy rewrite） | 文本水印抗改写 + 视觉回退 |
| **单模态文本攻击** | 文本截断 / 片段抽取 | 保留前 50% / 随机抽取 100 tokens | 短文本预算分配与回退 |
| **单模态图像攻击** | JPEG 有损压缩 | `QF = 70`（中度）、`QF = 50`（重度） | 图像鲁棒性 + 文本回退 |
| **单模态图像攻击** | 随机裁剪 + 缩放 | 保留面积 75% / 50% 后 resize 回原尺寸 | 空间局部水印鲁棒性 |
| **单模态图像攻击** | 高斯噪声 | $\sigma \in \{0.02, 0.05\}$ | 视觉高频扰动容忍度 |
| **非对称攻击 A（保图洗文）** | 图像保持原样 + 文本重度改写 | Image Clean + `Qwen2.5-3B` Heavy Rewrite | 检验 Max-Stouffer 是否防止 $Z_{\text{text}}\approx 0$ 拖垮 $Z_{\text{vis}}$ |
| **非对称攻击 B（保文损图）** | 文本保持原样 + 图像强压缩/裁剪 | Text Clean + JPEG `QF=50` & 50% Crop | 检验 Max-Stouffer 无损回退至 $Z_{\text{text}}$ |
| **跨源拼接攻击（Splicing）** | AI 带水印图像 + 人类撰写文本（或反之） | 负样本配对（无同源生成关系） | 检验 $Z_{\text{bind}}$ 能否识别非同源拼接，同时独立检测单端 AI 来源 |

---

## 6. 评测指标体系与统计校准规范

### 6.1 水印检测与统计校准指标
- **AUROC**：正样本（带水印）与负样本（无水印人类/模型输出）的 ROC 曲线下面积。
- **TPR@1%FPR（核心指标）** 与 **TPR@0.1%FPR**：严格控制假阳性率下的真阳性率。
- **经验 FPR（Empirical FPR）**：在 500+ 无水印负样本上验证 Šidák / Bonferroni 校准后的实际误报率，要求满足 $\text{Empirical FPR} \le 1.0\% + 0.3\%$。
- **拼接判别指标（Splice AUROC / F1）**：使用 $Z_{\text{bind}}$ 区分“同源带水印图文对”与“跨源拼接图文对”。

### 6.2 内容保真度与科学敏感区域保护指标
- **文本流畅度**：Perplexity（PPL，使用独立参考 LLM 计算）。
- **视觉质量与一致性**：FID（相对无水印生成分布）、CLIPScore（图文对齐度）、LPIPS（同种子无水印对照）。
- **科学事实与图表可读性（核心差异化指标）**：
  - **Numerical Factual Accuracy**：从参考数据与生成文本中正则/规则抽取数值、百分比、公式关键项，计算精确匹配率（EM）与相对误差容忍准确率（$\le 1\%$）。
  - **Chart OCR CER（Character Error Rate）**：对生成图表/含文字图像运行本地 OCR（`PaddleOCR`），与 Prompt 中指定的坐标轴标签、图例、数值标注计算编辑距离归一化错误率。

### 6.3 预算分配与优化诊断指标
- **敏感区域避让率**：高 $A_{t\to v}$ token 与高 $\hat{M}_v$ 网格区域的平均门控值 $\bar{p}_{\text{sensitive}}$ vs. 非敏感区 $\bar{p}_{\text{safe}}$ 的比值。
- **MGDA 权重轨迹**：记录训练过程中三目标权重 $(\alpha_{\text{text}}, \alpha_{\text{vis}}, \alpha_{\text{det+rob}})$ 的演化曲线，验证梯度归一化后无单目标塌缩。

---

## 7. 五周分阶段执行计划与里程碑

```mermaid
gantt
    title CM-LTW 5周实验执行路线图
    dateFormat  YYYY-MM-DD
    section Phase 1: 痛点验证
    环境搭建与LTW/底座复现       :p1a, 2026-12-01, 3d
    100样本玩具实验与痛点定量报告  :p1b, after p1a, 4d
    section Phase 2: 原型与攻击矩阵
    离线特征缓存与选择器MGDA训练   :p2a, after p1b, 5d
    双层锚定与Max-Stouffer集成    :p2b, after p2a, 4d
    300-500样本全量评测与攻击矩阵  :p2c, after p2b, 5d
    section Phase 3: 消融与跨规模迁移
    四组核心消融实验              :p3a, after p2c, 6d
    7B 4-bit Zero-Shot迁移与总结   :p3b, after p3a, 8d
```

### Phase 1：痛点验证（第 1 周，100 样本 Toy Experiment）
- **目标**：复现基线并量化验证提案中的两大痛点，确认硬件与推理链路畅通。
- **任务清单**：
  1. 跑通 `Janus-Pro-1B`（Track A）与 `Show-o2-1.5B`（Track B）单卡 FP16 图文交错推理。
  2. 复现本组开源 **LTW** 文本水印，并接入静态单模态图像水印（AR Image WM / Guidance WM）。
  3. 在 100 条交错样本（50 通用 + 50 科学图表）上运行“保图洗文”与“保文损图”测试。
  4. 收集定量退化数据（AUROC / TPR@1%FPR 跌幅）以及 5–10 组定性失败案例（数字被篡改、图表坐标轴模糊）。
- **Go / No-Go 检查点**：确认单模态拼接在非对称攻击下出现明显检测率下降（预期 $\ge 15\%$ TPR@1%FPR 跌幅），且在科学样本中可观测到敏感内容退化。

### Phase 2：CM-LTW 原型实现与全量攻击矩阵（第 2–3 周，300–500 样本）
- **目标**：完成 CM-LTW 端到端原型，在双底座、双场景、全量基线与攻击矩阵上获得主实验结果。
- **任务清单**：
  1. **特征缓存**：在 500–1,000 条样本上提取并落盘 `.pt` 特征缓存（两套底座各一份）。
  2. **选择器训练**：在缓存上训练 `<1M` 参数的 `CrossModalSelector`，采用梯度归一化三目标 MGDA 与可微非对称掩码 $\tilde{\mathcal{A}}$；随后在 50–100 条样本上进行轻量在线校准。
  3. **检测校准**：在 500 条无水印负样本上验证 $Z_{\text{text}}, Z_{\text{vis}}, Z_{\text{bind}}$ 的零假设 $\mathcal{N}(0, 1)$ 分布拟合度，确认 Šidák 阈值将经验 FPR 严格控制在 1% 以内。
  4. **主实验矩阵**：在 300–500 条测试样本（通用 + 科学）上跑完 4 个对比组 × 9 类攻击 × 2 个底座。
- **阶段交付物**：主结果对比表（对应论文 Table 2/3）、帕累托前沿曲线图、跨模态预算热力图可视化（展示 $p_i$ 在文本 token 和图像网格上的分布）。

### Phase 3：系统消融与跨规模 Zero-Shot 迁移（第 4–5 周）
- **目标**：拆分验证每个设计模块的必要性，并测试选择器在不同模型规模间的泛化能力。
- **四组核心消融实验**（在 `Janus-Pro-1B` 与 `Show-o2-1.5B` 上至少完成一组全量 + 另一组关键项）：
  1. **消融 1（跨模态信号）**：Full vs. 去除 $A_{t\to v}$ vs. 去除 $\hat{M}_v$ vs. 两者全去（退化为纯局部熵选择器）。
  2. **消融 2（优化策略）**：固定线性加权 $(w_1, w_2, w_3)$ vs. 原始未归一化 MGDA vs. **梯度归一化 MGDA（GradNorm / Cosine Norm）**。
  3. **消融 3（检测融合）**：线性平均 Stouffer（无 Max 回退） vs. 未校准 Max-Stouffer vs. **Šidák 校准 Max-Stouffer**。
  4. **消融 4（训练鲁棒代理）**：无非对称掩码训练 vs. **可微非对称掩码 $\tilde{\mathcal{A}}$ 训练**；附加对比确定性门控 vs. 随机门控（Gumbel/温度）在自适应提取攻击下的抗逆向能力。
- **跨规模 Zero-Shot 迁移实验**：
  - 将 `Janus-Pro-1B` / `Show-o2-1.5B` 上训练好的选择器权重（输入维度归一化/跨尺度特征对齐），**零微调（Zero-Shot）** 直接挂载到 4-bit 量化的 `Janus-Pro-7B` 与 `Show-o2-7B` 上（单张 24GB GPU 仅推理），在 200 条测试样本上评估检测率与保真度保持情况。

---

## 8. 风险预案与实验复现规范

| 潜在风险 | 触发信号 | 应急缓解措施 |
| :--- | :--- | :--- |
| **三目标梯度尺度失衡** | MGDA 权重某一维长期 $< 0.05$ 或 $> 0.95$，导致某模态完全不打水印 | 切换 Cosine 归一化 + 强制权重下界平滑（如 $\alpha_k \ge 0.05$），检查 $\mathcal{L}_{\text{text}}$ 与 $\mathcal{L}_{\text{vis}}$ 量纲 |
| **生成期 $\hat{M}_v$ 噪声过大** | 视觉门控图杂乱，图表文字 CER 无明显改善 | 增大空间高斯平滑核 $\sigma$，对 Prompt-to-Grid 注意力做 top-k 锐化并仅对高置信度前景/文本格点施加软衰减 |
| **重度改写导致 LSH 漂移** | 改写后 $Z_{\text{bind}} \to 0$ 影响联合分数 | 依赖独立基密钥 + Max-Stouffer 架构自动回退至 $Z_{\text{vis}}$；同时测试扩大 LSH 桶宽/降低耦合权重 $\lambda$ |
| **16GB 显存 OOM（尤其 7B 阶段）** | `CUDA OutOfMemoryError` | 启用 `bitsandbytes` 4-bit NF4 + `max_new_tokens` 上限控制 + 逐样本流式保存注意力统计（不保留完整计算图） |

### 复现与日志规范
- 固定全局随机种子（`seed = 42, 1024, 2026`，主实验报告 3 个种子均值或标准误）。
- 所有实验均通过 YAML 配置文件驱动，并在输出目录自动保存 `config_snapshot.yaml`、`git_commit.txt`、指标汇总 `metrics.json` 与逐样本明细 `samples.jsonl`。
