# CM-LTW 开发文档（Development & Architecture Specification）

> **项目名称**：Cross-Modal Selective Watermarking for Unified Multimodal Generation (CM-LTW)  
> **参考提案**：[CM-LTW_Research_Proposal_EN.pdf](../CM-LTW_Research_Proposal_EN.pdf)  
> **配套文档**：[EXPERIMENT_PLAN.md](./EXPERIMENT_PLAN.md)  
> **目标平台**：Python 3.10+ / PyTorch 2.3+ / CUDA 12.x（单张 16GB–24GB GPU）

---

## 1. 系统总体架构

CM-LTW 采用**模块化、底座无关（Architecture-Agnostic）**的插件式设计。多模态大底座全程保持冻结（Frozen），通过标准化的适配层（Backbone Adapter）向轻量跨模态选择器暴露统一信号，再由双层锚定注入器在生成期执行选择性水印嵌入。

```mermaid
flowchart TD
    A[Interleaved Prompt / Context] --> B[UnifiedBackboneAdapter<br/>Frozen Janus-Pro / Show-o2]
    B -->|Text Stream: H_t, A_t2v, r_text, r_vis| C[CrossModalSelector g_theta<br/><1M Params + Stochastic Gating]
    B -->|Visual Stream: Prior, Prompt-to-Grid Attn -> M_hat_v| C
    C -->|Dynamic Budget p_t, p_v in 0..1| D[DualLayerKeyManager<br/>Base Keys k_text, k_vis + Sentence LSH]
    D --> E1[TextWatermarkInjector<br/>Selective Green-list Logit Bias]
    D --> E2[VisualWatermarkInjector<br/>Track A: Token Logit Bias / Track B: Spatial Noise & Guidance]
    E1 --> F[Watermarked Interleaved Output]
    E2 --> F

    subgraph Offline Training Path
        B -.->|Forward Cache| G[(Feature Cache .pt)]
        G --> C
        C --> H[Differentiable Surrogates<br/>L_text, L_vis, L_det+rob + Masking A_tilde]
        H --> I[GradNorm MGDA Solver<br/>Update theta Only]
        I -.-> C
    end

    subgraph Detection Path
        F --> J[Attack Suite / Channel]
        J --> K[CalibratedMaxStoufferDetector<br/>Z_text, Z_vis, Z_bind -> S_final]
    end
```

---

## 2. 推荐代码仓库目录结构

```text
CMT/
├── CM-LTW_Research_Proposal_EN.pdf
├── docs/
│   ├── EXPERIMENT_PLAN.md          # 实验计划
│   └── DEVELOPMENT_DOC.md          # 本文档
├── configs/
│   ├── base.yaml                   # 全局公共参数（种子、路径、FPR 目标）
│   ├── backbone/
│   │   ├── janus_pro_1b.yaml       # Track A: 离散 AR 配置
│   │   ├── show_o2_1_5b.yaml       # Track B: AR + Flow Matching 配置
│   │   └── transfer_7b_4bit.yaml   # Phase 3: 4-bit Zero-Shot 迁移配置
│   ├── selector_mgda.yaml          # 选择器结构与三目标 MGDA 超参
│   └── eval_attacks.yaml           # 攻击套件与评测配置
├── src/
│   └── cmltw/
│       ├── __init__.py
│       ├── types.py                # 核心 Dataclass 定义（Signals, WatermarkOutput, DetectionResult）
│       ├── backbones/
│       │   ├── base.py             # UnifiedBackboneAdapter 抽象基类
│       │   ├── janus_adapter.py    # Track A: Janus-Pro 适配与 Attention Hook
│       │   └── showo2_adapter.py   # Track B: Show-o2 适配与 Latent/Guidance Hook
│       ├── caching/
│       │   ├── schema.py           # 离线特征缓存数据结构与版本校验
│       │   └── extractor.py        # 冻结底座单次前向特征提取与分片落盘
│       ├── selector/
│       │   ├── spatial_mask.py     # 因果保真空间敏感度估计 M_hat_v（含高斯平滑）
│       │   ├── gating.py           # 温度 / Gumbel 随机门控模块
│       │   └── network.py          # CrossModalSelector (<1M 参数双分支轻量网络)
│       ├── watermark/
│       │   ├── key_manager.py      # DualLayerKeyManager（独立基密钥 + 句子级 LSH 弱耦合）
│       │   ├── text_injector.py    # 文本侧选择性水印注入器（兼容 LTW / KGW）
│       │   ├── vis_ar_injector.py  # Track A: 视觉离散 codebook token 绿名单偏置
│       │   └── vis_fm_injector.py  # Track B: 空间掩码初始噪声 / Flow Matching Guidance 调制
│       ├── training/
│       │   ├── surrogates.py       # 可微代理损失（L_text, L_vis, L_det+rob, 非对称掩码 A_tilde）
│       │   ├── mgda.py             # 梯度归一化 MGDA（GradNorm / Cosine + Frank-Wolfe）
│       │   └── trainer.py          # 离线缓存训练器 + 轻量在线校准器
│       ├── detection/
│       │   ├── stats.py            # Z_text, Z_vis, Z_bind 统计量计算
│       │   ├── calibration.py      # Šidák / Bonferroni 多重检验阈值校准
│       │   └── detector.py         # CalibratedMaxStoufferDetector（含单端回退与拼接判定）
│       ├── attacks/
│       │   ├── text_attacks.py     # 本地 Qwen2.5-3B 改写、截断、片段抽取
│       │   ├── image_attacks.py    # JPEG 压缩、裁剪、高斯噪声
│       │   └── composite.py        # 非对称半洗白与跨源拼接编排器
│       └── eval/
│           ├── fidelity.py         # PPL, FID, CLIPScore, LPIPS
│           ├── scientific.py       # Numerical Factual Acc & Chart OCR CER
│           └── metrics.py          # AUROC, TPR@1%FPR, Empirical FPR, 汇总报表
├── scripts/
│   ├── 01_extract_cache.py         # 提取离线特征缓存
│   ├── 02_train_selector.py        # 训练跨模态选择器（MGDA）
│   ├── 03_calibrate_online.py      # 可选：50-100 样本在线校准
│   ├── 04_generate_samples.py      # 批量生成带水印/无水印交错样本
│   ├── 05_run_attacks.py           # 执行黑盒攻击矩阵
│   └── 06_evaluate_all.py          # 检测 + 保真度 + 科学指标全量评测
└── tests/
    ├── test_selector_params.py     # 参数量 <1M 与梯度流校验
    ├── test_mgda_solver.py         # MGDA 权重和为 1、梯度归一化数值单测
    ├── test_max_stouffer_fpr.py    # 蒙特卡洛零假设模拟验证 Šidák FPR <= 1%
    └── test_key_anchoring.py       # 独立基密钥解耦与 LSH 改写稳定性单测
```

---

## 3. 环境依赖与安装规范

建议在独立的 Conda 虚拟环境中安装核心依赖：

```bash
conda create -n cmltw python=3.10 -y
conda activate cmltw

# PyTorch (CUDA 12.1 示例)
pip install torch>=2.3.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 模型、量化与科学计算
pip install transformers>=4.46.0 accelerate bitsandbytes>=0.44.0 safetensors
pip install scipy numpy pyyaml omegaconf tqdm einops

# 语义 LSH 与评测依赖
pip install sentence-transformers open-clip-torch torchmetrics lpips pillow
pip install easyocr  # 或 paddleocr（按本地 CUDA 兼容性二选一）
```

> **底座代码接入说明**：`Janus-Pro` 与 `Show-o2` 的官方建模代码建议通过 `third_party/`（git submodule 或 editable install）引入，`src/cmltw/backbones/` 仅保留轻量 Adapter 与 Hook 封装，避免污染上游源码。

---

## 4. 核心模块详细设计与接口规范

### 4.1 核心数据结构（`src/cmltw/types.py`）

```python
from dataclasses import dataclass
from typing import Optional, Dict, Any
import torch

@dataclass
class TextStepSignals:
    entropy: torch.Tensor          # [B, 1] 当前步 token 分布香农熵 H_t
    v2t_attention: torch.Tensor    # [B, 1] 聚合后的视觉到文本跨模态注意力 A_{t->v}
    r_text: torch.Tensor           # [B, 1] 文本侧累计水印预算使用率
    r_vis: torch.Tensor            # [B, 1] 视觉侧累计水印预算使用率
    step_ratio: torch.Tensor       # [B, 1] 归一化生成步进度

@dataclass
class VisualStepSignals:
    tolerance_prior: torch.Tensor  # [B, H, W] Track A: H_v; Track B: 局部方差 + 高频能量
    spatial_mask: torch.Tensor     # [B, H, W] 因果保真估计的敏感度掩码 M_hat_v in [0, 1]
    r_text: torch.Tensor           # [B, 1] 文本侧累计预算使用率
    r_vis: torch.Tensor            # [B, 1] 视觉侧累计预算使用率

@dataclass
class DetectionResult:
    z_text: float
    z_vis: float
    z_bind: float
    z_joint: float
    s_final: float
    is_watermarked: bool
    is_spliced: bool
    triggered_branch: str          # "text" | "vis" | "joint" | "none"
    metadata: Dict[str, Any]
```

---

### 4.2 统一底座适配层（`src/cmltw/backbones/`）

通过抽象基类 `UnifiedBackboneAdapter` 隔离两类统一架构差异：

- **`JanusProAdapter`（Track A: 离散 AR）**：
  - 文本阶段：在自回归解码每步挂载 `LogitsProcessor` 与 Attention Hook，提取当前 token 对历史视觉 token 区间 `[v_start:v_end]` 的最后 $K$ 层平均注意力最大值/均值作为 $A_{t\to v}$。
  - 视觉阶段：检测到 `<begin_of_image>` 后，在视觉 codebook token 生成步中计算离散 codebook 熵 $H_v = -\sum_c q_c \log q_c$；同时收集当前视觉网格位置对前置文本 Prompt 的交叉注意力以构建 $\hat{M}_v$。
- **`ShowO2Adapter`（Track B: AR + Flow Matching）**：
  - 文本阶段：与 Track A 一致，从共享 LLM 骨干提取 $H_t$ 与 $A_{t\to v}$。
  - 视觉阶段：在 Flow Matching / DiT 采样前与早期 ODE 步中，提取 Prompt-to-Grid 注意力图及隐空间特征的局部窗口方差（3×3 patch variance）与高频能量（Laplacian / Sobel 滤波幅值），构成空间容忍度先验；在初始噪声 $x_0$ 或 Guidance 步中按空间掩码 $p_v(h, w)$ 调制水印信号。

> **跨规模迁移兼容约定**：所有传入选择器的特征均需经过**无量纲标准化**（如熵除以 $\log |V|$、注意力按序列长度归一化、空间先验按单图 min-max / z-score 标准化），确保 1B/1.5B 训练的 `CrossModalSelector` 可 Zero-Shot 直接接入 7B 量化模型，不依赖底座隐层维度 $d_{\text{model}}$。

---

### 4.3 跨模态轻量选择器（`src/cmltw/selector/`）

严格控制总参数量 **`< 1M`（建议目标：150K–400K）**，包含两个共享跨模态上下文投影的轻量子头：

1. **文本门控头 `TextSelectorHead`**：
   - 输入：5 维标量特征 `[H_t_norm, A_t2v_norm, r_text, r_vis, step_ratio]` + 可选滑动窗口历史统计（近 8 步均值/方差，共 13 维）。
   - 结构：3 层轻量 MLP（`13 -> 128 -> 128 -> 1`，GELU + LayerNorm），参数量 ~20K。
2. **视觉空间门控头 `VisualSelectorHead`**：
   - 因果保真敏感度估计 `SpatialMaskEstimator`：
     - 输入 Prompt-to-Grid 注意力图 $A_{p\to g} \in \mathbb{R}^{B \times H \times W}$（可聚焦于 Prompt 中数字、引号、标签类实体对应的 attention slice）。
     - 施加 2D 高斯平滑 `GaussianBlur2d(kernel_size=5, sigma=1.2)` 抑制生成期噪声，再经 Sigmoid 软阈值化得到 $\hat{M}_v \in [0, 1]$（高值表示敏感前景/文字区域）。
   - 门控网络：轻量 3 层深度可分离卷积（`Conv2d 3x3` + 广播拼接的全局预算标量 `r_text, r_vis`），输出空间水印强度图 $p_v \in [0, 1]^{B \times H \times W}$，参数量 ~80K–150K。
3. **随机门控模块 `StochasticGate`**：
   - 训练期：使用连续可微的 Concrete / Gumbel-Sigmoid（带温度退火 $\tau: 1.0 \to 0.3$）或直接输出连续概率 $p_i$ 送入可微代理损失。
   - 推理期：注入温和 Gumbel 噪声或温度缩放 $\sigma((\text{logit}_i + \epsilon_i)/\tau_{\text{inf}})$，打破确定性熵阈值边界，防止攻击者逆向推断选点策略。

---

### 4.4 双层密钥锚定与水印注入（`src/cmltw/watermark/`）

#### 双层密钥管理（`DualLayerKeyManager`）
- **Layer 1（独立基密钥）**：主密钥 `master_key` 通过 HMAC-SHA256 派生出相互独立的 `k_text` 与 `k_vis`，保证任意单模态被彻底重写或删除后，另一模态仍可仅凭独立基密钥完成检测。
- **Layer 2（弱跨模态耦合）**：
  - 文本 $\to$ 图像：取图像生成前最近 $M$ 句文本，经本地轻量句子编码器（`all-MiniLM-L6-v2`）编码为单位向量 $e \in \mathbb{R}^d$，通过固定正交随机超平面投影得到 $b$-bit SimHash（LSH 签名 $h_{\text{LSH}}$，建议 $b=32$ 或分桶量化），以小权重软调制视觉水印的次级相位/子密钥种子（而非替换 `k_vis`）。
  - 图像 $\to$ 文本：同理可由图像低频感知哈希（pHash / 粗糙块均值哈希）软调制后续文本段的次级绿名单盐值。

#### 模态注入器
- **文本侧（`TextWatermarkInjector`）**：在采样 logits 上施加选择性偏置 $\ell'_t = \ell_t + p_t \cdot \delta_{\text{text}} \cdot \mathbf{1}_{\text{green}}(k_{\text{text}}, h_{\text{prev}})$，兼容 LTW 语义与绿名单实现。
- **视觉 Track A（`VisualARInjector`）**：在离散视觉 token logits 上施加选择性偏置 $\ell'_{h,w} = \ell_{h,w} + p_v(h,w) \cdot \delta_{\text{vis}} \cdot \mathbf{1}_{\text{green}}(k_{\text{vis}}, h_{\text{LSH}})$。
- **视觉 Track B（`VisualFMInjector`）**：在 Flow Matching 初始噪声或 Guidance 向量场中按 $p_v(h,w)$ 空间加权注入水印引导项 $\Delta v_t = p_v(h,w) \cdot \gamma_{\text{vis}} \cdot g_{\text{wm}}(x_t, k_{\text{vis}}, h_{\text{LSH}})$，仅在高容忍背景/高频纹理区域施加较强引导，避让高 $\hat{M}_v$ 的文字与曲线区域。

---

### 4.5 离线特征缓存与三目标 MGDA 训练（`src/cmltw/caching/`, `src/cmltw/training/`）

#### 离线缓存格式（`.pt` 分片，每 100 样本 1 片）
```python
# 单条样本缓存字典结构
{
    "sample_id": str,
    "backbone": "janus-pro-1b" | "show-o2-1.5b",
    "text_features": {
        "entropy": FloatTensor[T],          # H_t
        "v2t_attn": FloatTensor[T],         # A_{t->v}
        "topk_probs": FloatTensor[T, K],    # K=64 截断分布，用于可微 KL 代理计算
        "topk_is_green": BoolTensor[T, K],  # 绿名单掩码，用于可微期望 Z_text 计算
    },
    "visual_features": {
        "tolerance_prior": FloatTensor[H, W],
        "prompt2grid_attn": FloatTensor[H, W],
        "local_sensitivity_weight": FloatTensor[H, W], # 预计算平滑 M_hat_v
        "surrogate_snr": FloatTensor[H, W],            # 单位强度下的局部检测信噪比估计
    },
}
```
> **存储估算**：单样本约 1–3 MB，1,000 样本总磁盘占用仅 1–3 GB，训练时可全量载入内存或按分片流式加载，单 Epoch 在消费级 GPU 上耗时约 10–30 秒。

#### 可微代理损失（`src/cmltw/training/surrogates.py`）
1. **文本保真损失 $\mathcal{L}_{\text{text}}(\theta)$**：
   - 基于缓存的 top-$K$ 概率分布与连续门控 $p_t \in [0, 1]$，计算施加软偏置 $p_t \delta_{\text{text}}$ 后的可微 KL 散度，并以视觉锚定注意力加权：
     $$\mathcal{L}_{\text{text}}(\theta) = \frac{1}{T} \sum_{t=1}^T \bigl(1 + \beta_t A_{t\to v}\bigr)\, \mathrm{KL}\bigl(P_t \,\|\, P_t^{\text{wm}}(p_t)\bigr)$$
2. **视觉保真损失 $\mathcal{L}_{\text{vis}}(\theta)$**：
   - 以估计的空间敏感度掩码 $\hat{M}_v$ 加权视觉分布/隐空间漂移（Track A 为视觉 token KL；Track B 为调制幅值平方 $\|p_v \odot \Delta v\|^2$）：
     $$\mathcal{L}_{\text{vis}}(\theta) = \frac{1}{HW} \sum_{h,w} \bigl(1 + \beta_v \hat{M}_v(h,w)\bigr)\, D_{\text{vis}}\bigl(p_v(h,w)\bigr)$$
3. **可微非对称鲁棒检测损失 $\mathcal{L}_{\text{det+rob}}(\theta)$**：
   - 从连续门控概率计算期望代理检测统计量 $\tilde{Z}_{\text{text}}(p_t)$、$\tilde{Z}_{\text{vis}}(p_v)$ 与 $\tilde{Z}_{\text{joint}}$。
   - 在每个训练 batch 中施加**可微非对称掩码 $\tilde{\mathcal{A}}$**：以一定概率随机采样三种攻击视图（Clean / 文本权重衰减或置零模拟重度改写 / 视觉网格随机块遮挡与高频衰减模拟裁剪与 JPEG 压缩）。
   - 使用光滑最大近似（LogSumExp / SoftMax-Max）最大化最坏/期望攻击视图下的检测统计量：
     $$\mathcal{L}_{\text{det+rob}}(\theta) = -\mathbb{E}_{\tilde{\mathcal{A}}}\Bigl[\operatorname{SoftMax}_\eta\bigl(\tilde{Z}_{\text{text}}^{\tilde{\mathcal{A}}}, \tilde{Z}_{\text{vis}}^{\tilde{\mathcal{A}}}, \tilde{Z}_{\text{joint}}^{\tilde{\mathcal{A}}}\bigr)\Bigr]$$

#### 梯度归一化 MGDA 求解器（`src/cmltw/training/mgda.py`）
为解决文本 KL 与视觉隐空间漂移的梯度量纲差异，采用 **GradNorm / Cosine Normalization + Frank-Wolfe 最小范数点求解**：
1. 分别反向传播得到三目标关于选择器参数 $\theta$ 的梯度向量 $g_1, g_2, g_3$。
2. 归一化：$\hat{g}_k = g_k / (\|g_k\|_2 + \epsilon)$（支持配置为纯 L2 归一化或 loss-scale 归一化）。
3. 求解单纯形最小范数凸组合：
   $$\alpha^* = \arg\min_{\alpha \in \Delta^2} \Bigl\|\sum_{k=1}^3 \alpha_k \hat{g}_k\Bigr\|_2^2$$
   使用 20 步 Frank-Wolfe（3 维问题耗时 <0.2ms）。
4. 更新步合成梯度 $g_{\text{total}} = \sum_{k=1}^3 \alpha_k^* \hat{g}_k$，并记录每步 $(\alpha_1^*, \alpha_2^*, \alpha_3^*)$ 至训练日志。

---

### 4.6 统计检测与校准模块（`src/cmltw/detection/`）

1. **三路标准化统计量**（零假设 $H_0$ 下均渐近服从 $\mathcal{N}(0, 1)$）：
   - $Z_{\text{text}}$：基于独立基密钥 `k_text` 计算的文本绿名单 z-score。
   - $Z_{\text{vis}}$：基于独立基密钥 `k_vis` 计算的视觉 token（Track A）或逆向/引导相关（Track B）z-score。
   - $Z_{\text{bind}}$：基于前置文本 LSH 签名与视觉次级种子的跨模态绑定相关性 z-score（用于判别图文是否同源）。
2. **方差归一化 Stouffer 融合与 Max-Stouffer 决策**：
   $$Z_{\text{joint}} = \frac{w_t Z_{\text{text}} + w_v Z_{\text{vis}} + \lambda Z_{\text{bind}}}{\sqrt{w_t^2 + w_v^2 + \lambda^2}}, \qquad S_{\text{final}} = \max\bigl(Z_{\text{text}}, Z_{\text{vis}}, Z_{\text{joint}}\bigr)$$
3. **Šidák / Bonferroni 多重检验校准（`calibration.py`）**：
   - 给定目标全局假阳性率 $\alpha_{\text{global}}$（如 `0.01`），对 $m=3$ 个检验统计量计算单分支校正显著性水平：
     - Šidák（推荐）：$\alpha_{\text{ind}} = 1 - (1 - \alpha_{\text{global}})^{1/3}$，临界阈值 $\tau = \Phi^{-1}(1 - \alpha_{\text{ind}})$（$\alpha_{\text{global}}=0.01$ 时 $\tau \approx 2.712$）。
     - Bonferroni（保守上界）：$\alpha_{\text{ind}} = \alpha_{\text{global}} / 3$（$\tau \approx 2.713$）。
   - 同时支持在 500 条无水印负样本上进行经验分位数校验，确保实际误报率不超标。
4. **拼接判定规则**：当 $S_{\text{final}} > \tau$（判定含 AI 水印）且至少一端显著，但 $Z_{\text{bind}} < \tau_{\text{bind}}$（且单端另一模态无水印或绑定得分落入零假设区间）时，标记 `is_spliced = True` 并输出触发分支 `triggered_branch`。

---

## 5. 配置文件示例与标准 CLI 工作流

### 5.1 核心配置示例（`configs/selector_mgda.yaml`）

```yaml
seed: 42
backbone_config: configs/backbone/janus_pro_1b.yaml

selector:
  text_hidden_dim: 128
  vis_channels: 32
  spatial_blur_kernel: 5
  spatial_blur_sigma: 1.2
  inference_temperature: 0.7
  use_gumbel_inference: true

training:
  cache_dir: outputs/cache/janus_pro_1b
  epochs: 30
  batch_size: 32
  lr: 1.0e-3
  grad_norm_mode: cosine          # cosine | l2 | none
  mgda_fw_steps: 20
  asymmetric_mask_probs:
    clean: 0.34
    drop_text: 0.33
    degrade_vis: 0.33
  soft_max_eta: 2.0

detection:
  target_fpr: 0.01
  correction: sidak               # sidak | bonferroni
  stouffer_weights: [1.0, 1.0, 0.5]  # w_t, w_v, lambda
```

### 5.2 端到端命令行流水线

```bash
# 1. 提取离线特征缓存（冻结底座，单卡 FP16）
python scripts/01_extract_cache.py --config configs/backbone/janus_pro_1b.yaml --num-samples 800

# 2. 离线训练跨模态选择器（分钟级完成）
python scripts/02_train_selector.py --config configs/selector_mgda.yaml

# 3. 可选：50-100 样本在线校准（缓解自回归偏移）
python scripts/03_calibrate_online.py --config configs/selector_mgda.yaml --num-samples 64

# 4. 批量生成测试集图文交错样本（含无水印对照组与基线组）
python scripts/04_generate_samples.py --config configs/eval_attacks.yaml --method cm_ltw

# 5. 执行本地黑盒攻击矩阵（含 Qwen2.5-3B 改写、JPEG/裁剪、非对称与拼接）
python scripts/05_run_attacks.py --config configs/eval_attacks.yaml --input outputs/gen/cm_ltw

# 6. 全量评测（检测统计、校准 FPR、PPL/FID/CLIPScore、数值准确率、Chart OCR CER）
python scripts/06_evaluate_all.py --config configs/eval_attacks.yaml --run-dir outputs/gen/cm_ltw
```

---

## 6. 测试策略与质量门禁

在进入 Phase 2 大规模生成实验前，所有单元测试必须通过（`pytest tests/`）：

| 测试文件 | 验证内容 | 通过标准 |
| :--- | :--- | :--- |
| `tests/test_selector_params.py` | 统计 `CrossModalSelector` 总参数量并检查前向/反向梯度 | 参数量严格 `< 1,000,000`；无 `NaN`/`Inf` 梯度 |
| `tests/test_mgda_solver.py` | 构造量纲相差 $10^4\times$ 的合成梯度测试 GradNorm MGDA | $\sum \alpha_k = 1, \alpha_k \ge 0$；权重不受梯度尺度放大影响 |
| `tests/test_max_stouffer_fpr.py` | 生成 $10^5$ 组标准正态 $(Z_t, Z_v, Z_b)$ 蒙特卡洛仿真 | Šidák 阈值下经验 FPR $\in [0.0085, 0.0110]$ |
| `tests/test_key_anchoring.py` | 模拟彻底删除文本或图像、以及同义改写测试 LSH 与回退 | 单端删除后另一端基密钥检测不受影响；轻度改写后 LSH 汉明相似度显著高于随机基线 |
| **单卡显存 Smoke Test** | 对 `Janus-Pro-1B` / `Show-o2-1.5B` 执行 2 样本端到端生成 + 检测 | 峰值显存 `< 14 GB`，无 OOM，输出图像与文本完整可解析 |
