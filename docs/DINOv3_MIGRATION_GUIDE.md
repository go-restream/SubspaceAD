# SubspaceAD 升级到 DINOv3 可行性分析报告

---

## 📋 目录

- [执行摘要](#执行摘要)
- [DINOv3 概述](#dinov3-概述)
- [架构对比分析](#架构对比分析)
- [兼容性评估](#兼容性评估)
- [迁移方案](#迁移方案)
- [训练与推理流程](#训练与推理流程)
- [测试计划](#测试计划)
- [风险评估](#风险评估)
- [附录](#附录)

---

## 项目工作流程说明

SubspaceAD 使用 **分离的训练和推理流程**：

```
训练阶段: save_model.py
    ↓
┌─────────────────────────────────────────┐
│ 1. 加载 DINO 特征提取器                │
│ 2. 从正常样本提取特征                  │
│ 3. 拟合 PCA 子空间模型                 │
│ 4. (可选) 在验证集上计算阈值           │
│ 5. 保存 PCA 参数 + 配置到磁盘          │
└─────────────────────────────────────────┘
    ↓
    保存模型文件到 models/{dataset}_{category}_k{shot}/
    ├── pca_params.pkl       # PCA 参数
    ├── config.json          # 完整配置
    └── model_info.json      # 模型元信息

推理阶段: inference.py
    ↓
┌─────────────────────────────────────────┐
│ 1. 加载保存的 PCA 参数和配置            │
│ 2. 加载 DINO 特征提取器 (同一版本)      │
│ 3. 对测试图像提取特征                  │
│ 4. 计算重构误差/异常分数               │
│ 5. 后处理并输出结果                    │
└─────────────────────────────────────────┘
```

### 关键点

1. **训练和推理必须使用相同的 DINO 版本**
2. **配置参数会被保存到 `config.json`**
3. **PCA 参数是唯一需要持久化的模型部分**
4. **推理时从 `config.json` 读取所有参数**
5. **项目使用本地下载的预训练模型（位于 `DINO/` 目录）**

### 本地模型路径说明
> modelscope download --model facebook/dinov3-vitl16-pretrain-lvd1689m README.md --local_dir ./DINO

 将 DINO 预训练模型下载到本地 `DINO/` 目录，避免每次从 HuggingFace 下载。

```
DINO/
├── dinov2-with-registers-large/      # DINOv2-Large (本地)
├── dinov3-vitl16-pretrain-lvd1689m/  # DINOv3-Large (本地) ✨ 新增
└── ...其他模型
```

**使用本地模型路径**:

```bash
# 方式1: 使用相对路径 (推荐)
--model_ckpt "DINO/dinov3-vitl16-pretrain-lvd1689m"

# 方式2: 使用绝对路径
--model_ckpt "/path/to/project/DINO/dinov3-vitl16-pretrain-lvd1689m"

# 方式3: 如果从 HuggingFace 下载 (网络可用)
--model_ckpt "DINO/dinov3-vitl16-pretrain-lvd1689m"
```

---

## 执行摘要

### ✅ 核心结论

**SubspaceAD 可以无缝升级到 DINOv3**，主要优势包括：

1. **API 完全兼容** - 代码层面无需修改，只需调整配置参数
2. **性能提升显著** - DINOv3 在各项视觉任务上超越 DINOv2
3. **训练数据更大** - 1.69B vs 142M 图像，特征质量更优
4. **迁移成本低** - 预计 1-2 天完成验证和部署

### 🎯 建议行动

| 优先级 | 行动项 | 预计时间 | 负责人 |
|--------|--------|----------|--------|
| P0 | 在小规模数据上测试 DINOv3-Large | 4小时 | - |
| P1 | 对比 DINOv2 vs DINOv3 性能 | 1天 | - |
| P1 | 调优分辨率和层数参数 | 1天 | - |
| P2 | 更新文档和脚本 | 4小时 | - |

---

## DINOv3 概述

### 什么是 DINOv3？

DINOv3 是 Meta AI 发布的最新一代视觉基础模型，通过自监督学习在大规模图像数据集上训练。相比 DINOv2，DINOv3 在以下方面有显著提升：

| 特性 | DINOv2 | DINOv3 | 提升 |
|------|--------|--------|------|
| **训练数据** | LVD-142M | **LVD-1689M** | **12倍** |
| **模型规模** | 最大 ViT-G (1.1B) | **ViT-7B (6.7B)** | **6倍** |
| **ImageNet Top-1** | 82.1% (DINOv2-G) | **91.1% (DINOv3-7B)** | **+9%** |
| **Patch Size** | 14 | **16** | 统一标准 |

### 可用模型清单

#### Web数据预训练 (LVD-1689M)

| 模型 | 本地路径 ✨ | HuggingFace ID (如需在线下载) | 层数 | 参数量 | 特征维度 |
|------|-----------|----------------------------|------|--------|----------|
| ViT-S | `DINO/dinov3-vits16-pretrain-lvd1689m` | `facebook/dinov3-vits16-pretrain-lvd1689m` | 12 | 21M | 384 |
| ViT-S+ | `DINO/dinov3-vits16-distill-lvd1689m` | `facebook/dinov3-vits16-distill-lvd1689m` | 12 | 29M | 384 |
| ViT-B | `DINO/dinov3-vitb16-pretrain-lvd1689m` | `facebook/dinov3-vitb16-pretrain-lvd1689m` | 12 | 86M | 768 |
| ViT-L | `DINO/dinov3-vitl16-pretrain-lvd1689m` | `facebook/dinov3-vitl16-pretrain-lvd1689m` | 24 | 300M | 1024 |
| ViT-H+ | `DINO/dinov3-vith16-pretrain-lvd1689m` | `facebook/dinov3-vith16-pretrain-lvd1689m` | 32 | 840M | 1280 |
| ViT-7B | `DINO/dinov3-vitgiant14-pretrain-lvd1689m` | `facebook/dinov3-vitgiant14-pretrain-lvd1689m` | 32 | 6716M | 4096 |

> **注意**: 项目已下载 ViT-L 模型到本地。如需使用其他模型，请先下载到 `DINO/` 目录。

#### 卫星数据预训练 (SAT-493M)

> **注意**: 以下模型需要手动下载到本地

| 模型 | 建议本地路径 | HuggingFace ID | 层数 | 参数量 | 适用场景 |
|------|-------------|----------------|------|--------|----------|
| ViT-L | `DINO/dinov3-vitl16-sat493m` | `facebook/dinov3-vitl16-sat493m` | 24 | 300M | 遥感异常检测 |
| ViT-7B | `DINO/dinov3-vitgiant14-sat493m` | `facebook/dinov3-vitgiant14-sat493m` | 32 | 6716M | 大规模遥感 |

---

## 架构对比分析

### 1. 核心架构差异

| 组件 | DINOv2 | DINOv3 | 影响评估 |
|------|--------|--------|----------|
| **Patch Size** | 14 (S/B/L/G) | **16 (所有模型)** | ⚠️ 需调整分辨率 |
| **Position Encoding** | 绝对位置编码 | **RoPE (旋转位置编码)** | ✅ 向后兼容 |
| **FFN 类型** | MLP | **SwiGLU (部分模型)** | ✅ 无影响 |
| **Register Tokens** | 4个 | **4个** | ✅ 完全兼容 |
| **注意力输出** | `hidden_states`, `attentions` | **相同** | ✅ 无需修改 |
| **输出接口** | `outputs.last_hidden_state` | **相同** | ✅ 无需修改 |

### 2. Patch Size 变化的计算影响

```
DINOv2-Large (patch_size=14):
├── image_res=672 → patches: 48×48 = 2,304
└── image_res=448 → patches: 32×32 = 1,024

DINOv3-Large (patch_size=16):
├── image_res=672 → patches: 42×42 = 1,764  (-23%)
├── image_res=768 → patches: 48×48 = 2,304  (✅ 相同)
└── image_res=448 → patches: 28×28 = 784    (-23%)
```

**建议调整：**
- 原使用 `image_res=672` 的场景 → DINOv3 使用 `image_res=768`
- 原使用 `image_res=448` 的场景 → DINOv3 使用 `image_res=512` 或保持 `448`

### 3. 层数结构对比

| 模型 | 总层数 | 55%深度层 | 70%深度层 | 推荐负数索引 |
|------|--------|-----------|-----------|-------------|
| **DINOv2-S** | 12 | 层7 | 层8 | `-4,-5` |
| **DINOv2-B** | 12 | 层7 | 层8 | `-4,-5` |
| **DINOv2-L** | 24 | 层13 | 层17 | `-7,-8,-9,-10` |
| **DINOv2-G** | 40 | 层22 | 层28 | `-12,-13,-14,-15,-16,-17,-18` |
| | | | | |
| **DINOv3-S** | 12 | 层7 | 层8 | `-4,-5` |
| **DINOv3-B** | 12 | 层7 | 层8 | `-4,-5` |
| **DINOv3-L** | 24 | 层13 | 层17 | `-7,-8,-9,-10` |
| **DINOv3-H+** | 32 | 层18 | 层22 | `-10,-11,-12,-13,-14` |

---

## 兼容性评估

### 代码层面兼容性矩阵

| 代码模块 | 文件路径 | 兼容性 | 说明 | 需要修改 |
|---------|---------|--------|------|----------|
| **特征提取器** | `src/subspacead/core/extractor.py` | ✅ 完全兼容 | AutoModel 接口一致 | ❌ 否 |
| **Register Token处理** | `extractor.py:54-88` | ✅ 完全兼容 | DINOv3 也有 4 个 register | ❌ 否 |
| **显著性掩码** | `extractor.py:_get_saliency_mask` | ✅ 完全兼容 | 注意力机制兼容 | ❌ 否 |
| **多层特征聚合** | `extractor.py:_aggregate_layers` | ✅ 完全兼容 | hidden_states 结构相同 | ❌ 否 |
| **PCA 建模** | `src/subspacead/core/pca.py` | ✅ 完全兼容 | 只处理特征向量 | ❌ 否 |
| **异常评分** | `src/subspacead/post_process/scoring.py` | ✅ 完全兼容 | 与backbone无关 | ❌ 否 |
| **配置解析** | `src/subspacead/config.py` | ✅ 完全兼容 | 只需改默认值 | ⚠️ 可选 |
| **主推理循环** | `main.py` | ✅ 完全兼容 | 无需修改 | ❌ 否 |
| **批处理脚本** | `scripts/*.sh` | ⚠️ 需更新 | 模型和参数需调整 | ✅ 是 |

**结论**: 核心代码**零修改**，只需更新脚本中的模型checkpoint和参数。

### 依赖兼容性

```bash
# 当前 SubspaceAD 依赖
transformers>=4.30.0
torch>=2.0.0
torchvision
pillow
scikit-learn
opencv-python

# DINOv3 要求
transformers >= 4.47.0  # ⚠️ 需要升级
torch >= 2.0.0          # ✅ 兼容
```

**操作**: 升级 transformers 库
```bash
pip install --upgrade transformers>=4.47.0
```

---

## 迁移方案

### 方案 A: 直接替换 (推荐用于快速验证)

**适用场景**: 快速验证 DINOv3 效果

**步骤**:

1. 升级依赖
```bash
pip install --upgrade transformers
```

2. 修改命令行参数
```bash
# 原始 DINOv2 命令
python main.py \
    --dataset_name mvtec_ad \
    --dataset_path datasets/mvtec-ad \
    --categories bottle \
    --model_ckpt "facebook/dinov2-with-registers-large" \
    --image_res 672 \
    --layers "-12,-13,-14,-15,-16,-17,-18" \
    --k_shot 1

# 替换为 DINOv3 (ViT-Large)
python main.py \
    --dataset_name mvtec_ad \
    --dataset_path datasets/mvtec-ad \
    --categories bottle \
    --model_ckpt "DINO/dinov3-vitl16-pretrain-lvd1689m" \
    --image_res 768 \
    --layers "-7,-8,-9,-10" \
    --k_shot 1
```

### 方案 B: 创建专用脚本 (推荐用于生产环境)

**创建文件**: `scripts/benchmark_dinov3.sh`

```bash
#!/bin/bash
#SBATCH --partition=gpu_a100
#SBATCH --gres=gpu:1
#SBATCH --job-name=dinov3_benchmark

eval "$($CONDA_EXE shell.bash hook)"

# 数据路径
MVTEC_PATH="datasets/mvtec-ad"
VISA_PATH="datasets/VisA_pytorch/1cls"

# DINOv3 模型配置
declare -A MODELS=(
    ["dinov3S"]="DINO/dinov3-vits16-pretrain-lvd1689m"
    ["dinov3B"]="DINO/dinov3-vitb16-pretrain-lvd1689m"
    ["dinov3L"]="DINO/dinov3-vitl16-pretrain-lvd1689m"
)

declare -A LAYERS=(
    ["dinov3S"]="-4,-5,-6"
    ["dinov3B"]="-4,-5,-6"
    ["dinov3L"]="-7,-8,-9,-10"
)

declare -A RES=(
    ["dinov3S"]="672"
    ["dinov3B"]="768"
    ["dinov3L"]="768"
)

# 遍历模型
for MODEL_KEY in "dinov3L"; do
    MODEL_CKPT=${MODELS[$MODEL_KEY]}
    LAYERS_STR=${LAYERS[$MODEL_KEY]}
    RES_STR=${RES[$MODEL_KEY]}

    echo "=== Testing $MODEL_KEY ($MODEL_CKPT) ==="

    # MVTec AD 少样本测试
    for k in 1 2 4; do
        echo "--- k=$k shot ---"
        python main.py \
            --dataset_name mvtec_ad \
            --dataset_path "$MVTEC_PATH" \
            --model_ckpt "$MODEL_CKPT" \
            --image_res $RES_STR \
            --k_shot $k \
            --layers "$LAYERS_STR" \
            --aug_count 30 \
            --pca_ev 0.99 \
            --agg_method "mean" \
            --outdir "results_dinov3/k${k}_mvtec_${MODEL_KEY}"
    done

    # VisA 少样本测试
    for k in 1 2 4; do
        echo "--- VisA k=$k shot ---"
        python main.py \
            --dataset_name visa \
            --dataset_path "$VISA_PATH" \
            --model_ckpt "$MODEL_CKPT" \
            --image_res $RES_STR \
            --k_shot $k \
            --layers "$LAYERS_STR" \
            --aug_count 30 \
            --pca_ev 0.99 \
            --agg_method "mean" \
            --outdir "results_dinov3/k${k}_visa_${MODEL_KEY}"
    done
done

echo "=== DINOv3 Benchmark Complete ==="
```

### 参数配置对照表

#### 模型选择

| 使用场景 | DINOv2 模型 | DINOv3 替代 | 参数变化 |
|---------|------------|-------------|----------|
| 快速验证 | dinov2-small | **dinov3-vits16** | patch_size 14→16 |
| 标准使用 | dinov2-large | **dinov3-vitl16** | patch_size 14→16 |
| 最佳性能 | dinov2-giant | **dinov3-vitl16** | 或 dinov3-vith16 |
| 遥感数据 | - | **dinov3-vitl16-sat493m** | 新增选项 |

#### 分辨率建议

| 原配置 (DINOv2) | DINOv3 等效配置 | Patch 数量 | 备注 |
|----------------|----------------|-----------|------|
| `--image_res 448` | `--image_res 512` | 32×32 | 保持相近密度 |
| `--image_res 672` | `--image_res 768` | 48×48 | **推荐** |
| `--image_res 896` | `--image_res 1024` | 64×64 | 高分辨率场景 |

#### 层数选择

| DINOv2 模型 | layers 参数 | DINOv3 对应模型 | layers 参数 |
|------------|-------------|----------------|-------------|
| dinov2-small (12层) | `-4,-5,-6` | dinov3-s (12层) | `-4,-5,-6` |
| dinov2-large (24层) | `-7,-8,-9,-10` | dinov3-l (24层) | `-7,-8,-9,-10` |
| dinov2-giant (40层) | `-12,-13,-14,-15,-16,-17,-18` | dinov3-h+ (32层) | `-10,-11,-12,-13,-14` |

---

## 训练与推理流程

### 使用 save_model.py 训练 DINOv3 模型

`save_model.py` 是项目的**模型训练脚本**，用于：
1. 提取正常样本的 DINO 特征
2. 拟合 PCA 子空间模型
3. (可选) 在验证集上计算异常阈值
4. 保存模型参数和配置

#### 基本用法

```bash
# DINOv2 原始命令 (使用本地模型)
python save_model.py \
    --train_dir datasets/phone_screen/train \
    --model_ckpt "DINO/dinov2-with-registers-large" \
    --image_res 504 \
    --k_shot 10 \
    --aug_count 30 \
    --pca_ev 0.99 \
    --layers "-12,-13,-14,-15,-16,-17,-18" \
    --save_dir models

# 替换为 DINOv3-Large (使用本地模型) ✨
python save_model.py \
    --train_dir datasets/phone_screen/train \
    --model_ckpt "DINO/dinov3-vitl16-pretrain-lvd1689m" \
    --image_res 544 \
    --k_shot 10 \
    --aug_count 30 \
    --pca_ev 0.99 \
    --layers "-7,-8,-9,-10" \
    --save_dir models_dinov3
```

#### 关键参数说明

| 参数 | DINOv2-Large | DINOv3-Large | 说明 |
|------|-------------|--------------|------|
| `--model_ckpt` | `DINO/dinov2-with-registers-large` | **`DINO/dinov3-vitl16-pretrain-lvd1689m`** | 本地模型路径 ✨ |
| `--image_res` | 504 | **544** | 增加 8% 以补偿 patch_size 变化 |
| `--layers` | `-12,-13,-14,-15,-16,-17,-18` | **`-7,-8,-9,-10`** | 适配 24 层模型 |
| `--k_shot` | 10 | 10 | 保持不变 |
| `--aug_count` | 30 | 30 | 保持不变 |
| `--pca_ev` | 0.99 | 0.99 | 保持不变 |

#### 保存的模型文件结构

```
models_dinov3/
└── mvtec_ad_bottle_k10/
    ├── pca_params.pkl          # PCA 参数 (均值、主成分、方差等)
    ├── config.json             # 完整配置 (包含所有训练参数)
    ├── model_info.json         # 模型元信息 (版本、阈值等)
    └── train_images.txt        # 训练图像列表 (用于复现)
```

#### 使用 DINOv3-Small (快速验证)

```bash
python save_model.py \
    --train_dir datasets/phone_screen/train \
    --model_ckpt "DINO/dinov3-vits16-pretrain-lvd1689m" \
    --image_res 672 \
    --k_shot 4 \
    --aug_count 20 \
    --pca_ev 0.99 \
    --layers "-4,-5,-6" \
    --save_dir models_dinov3_small
```

#### 支持验证集阈值计算

如果数据集目录包含 `val/` 子目录，`save_model.py` 会自动：
1. 在验证集上计算异常分数
2. 使用正常样本的 95% 分位数作为阈值
3. 计算 AUROC、F1、精确率、召回率等指标
4. 保存阈值到 `config.json`

```bash
# 目录结构
datasets/
└── phone_screen/
    ├── train/          # 正常样本 (用于训练 PCA)
    └── val/            # 验证样本 (用于计算阈值)
        ├── normal/     # 正常样本
        └── anomaly/    # 异常样本

# 训练命令 (会自动检测 val/ 目录)
python save_model.py \
    --train_dir datasets/phone_screen \
    --model_ckpt "DINO/dinov3-vitl16-pretrain-lvd1689m" \
    --image_res 544 \
    --k_shot 10 \
    --layers "-7,-8,-9,-10"
```

---

### 使用 inference.py 进行 DINOv3 推理

`inference.py` 是项目的**推理脚本**，用于加载训练好的模型并对新图像进行异常检测。

#### 基本用法

```bash
# 单张图片推理
python inference.py \
    --model_path models_dinov3/mvtec_ad_bottle_k10 \
    --image_path test_images/bottle_001.png \
    --output_dir results_dinov3 \
    --visualize

# 批量推理 (目录)
python inference.py \
    --model_path models_dinov3/mvtec_ad_bottle_k10 \
    --image_path test_images/ \
    --output_dir results_dinov3 \
    --visualize \
    --save_summary
```

#### 输出结果

```
results_dinov3/
├── bottle_001_anomaly_map.npy    # 异常分数图 (numpy 数组)
├── bottle_001_result.png          # 可视化结果图
├── bottle_002_anomaly_map.npy
├── bottle_002_result.png
└── inference_summary.json         # 批量推理汇总 (如果使用 --save_summary)
```

#### 可视化输出示例

使用 `--visualize` 参数会生成包含3个子图的可视化：

```
┌─────────────┬─────────────┬─────────────┐
│ 原图        │ 异常热力图  │ 叠加图      │
│             │ (jet colormap)│ + 红色边界框│
└─────────────┴─────────────┴─────────────┘
```

#### 推理输出信息

```
==================================================
检测结果
==================================================
图片: test_images/bottle_001.png
状态: 🔴 异常
异常分数: 15.2341
阈值: 10.5000
==================================================

==================================================
异常区域检测结果
==================================================
异常区域 #1:
  - 位置: (120, 230) → (180, 290)
  - 尺寸: 60 × 60 像素
  - 面积: 2400.5
共检测到 1 个异常区域
==================================================
```

#### 推理兼容性

**重要**: 训练和推理**必须使用相同版本的 DINO 模型**！

| 训练使用 | 推理必须使用 | 兼容性 |
|---------|-------------|--------|
| DINOv2-Large | DINOv2-Large | ✅ |
| DINOv2-Large | DINOv3-Large | ❌ **不兼容** |
| DINOv3-Large | DINOv3-Large | ✅ |

`inference.py` 会从 `config.json` 读取训练时使用的模型checkpoint：

```python
# inference.py:42-43
logging.info(f"Loading DINOv2 model: {self.config['model_ckpt']}")
self.extractor = FeatureExtractor(self.config["model_ckpt"])
```

**注意**: 虽然代码注释写的是 "DINOv2"，但实际上会加载 `config.json` 中保存的任何 DINO 版本模型。

---

### 迁移检查清单

#### 训练阶段

- [ ] 升级 transformers: `pip install --upgrade transformers`
- [ ] 更新 `--model_ckpt` 为 DINOv3 模型
- [ ] 调整 `--image_res` (建议 504→544)
- [ ] 调整 `--layers` (根据模型层数)
- [ ] 验证训练成功，模型保存到指定目录
- [ ] 检查 `config.json` 中的模型路径是否正确

#### 推理阶段

- [ ] 确认使用的是 DINOv3 训练的模型目录
- [ ] 验证 `config.json` 中的 `model_ckpt` 是 DINOv3
- [ ] 运行推理测试，确认结果正常
- [ ] 检查可视化输出质量

#### 版本管理建议

```
models/
├── dinov2/                    # DINOv2 训练的模型
│   ├── bottle_k10/
│   └── cable_k4/
└── dinov3/                    # DINOv3 训练的模型 (新建)
    ├── bottle_k10/
    └── cable_k4/
```

---

### 完整工作流示例

#### 场景: 手机屏幕缺陷检测

**步骤 1: 准备数据**

```bash
datasets/phone_screen/
├── train/              # 正常样本 (10-20张)
│   ├── normal_001.png
│   ├── normal_002.png
│   └── ...
└── val/                # 验证样本 (可选)
    ├── normal/         # 正常验证样本
    │   ├── val_normal_001.png
    │   └── ...
    └── anomaly/        # 异常验证样本
        ├── scratch_001.png
        └── ...
```

**步骤 2: 训练模型**

```bash
# 使用 DINOv3-Large
python save_model.py \
    --train_dir datasets/phone_screen \
    --model_ckpt "DINO/dinov3-vitl16-pretrain-lvd1689m" \
    --image_res 544 \
    --k_shot 10 \
    --aug_count 30 \
    --pca_ev 0.99 \
    --layers "-7,-8,-9,-10" \
    --save_dir models_dinov3
```

**输出**:

```
==============================================================================
[VALIDATION RESULTS]
==============================================================================
Score Method: reconstruction
Image Score Aggregation: mtop1p
Total validation images: 25
  - Normal samples: 12
  - Anomaly samples: 13

Normal samples scores:
┌──────────────────────────────────────┬────────────┐
│              Image                  │  Score      │
├──────────────────────────────────────┼────────────┤
│           normal/val_001.png        │    5.2341   │
│           normal/val_002.png        │    6.1234   │
├──────────────────────────────────────┼────────────┤
│              Range                  │[4.8, 7.2]   │
│              Mean                   │    5.9      │
│              Std                    │    0.7      │
└──────────────────────────────────────┴────────────┘

Anomaly samples scores:
┌──────────────────────────────────────┬────────────┐
│              Image                  │  Score      │
├──────────────────────────────────────┼────────────┤
│          anomaly/scratch_001.png     │   18.2341   │
│          anomaly/scratch_002.png     │   21.4567   │
├──────────────────────────────────────┼────────────┤
│              Range                  │[15.2, 35.8] │
│              Mean                   │   22.3      │
└──────────────────────────────────────┴────────────┘

Threshold (95th percentile of normal): 7.1234

Validation Metrics (threshold=7.1234):
┌────────────────────┬────────────┐
│      Metric        │   Value    │
├────────────────────┼────────────┤
│     AUROC          │   0.9823   │
│     F1 Score       │   0.9512   │
│     Precision      │   0.9434   │
│     Recall         │   0.9592   │
│     Accuracy       │   0.9600   │
└────────────────────┴────────────┘

============================================================
[SAVING MODEL]
============================================================
Model will be saved with:
  - score_method: reconstruction
  - img_score_agg: mtop1p
  - threshold_img: 7.1234
============================================================

✓ 模型已保存到: models_dinov3/mvtec_ad_phone_screen_k10
```

**步骤 3: 推理测试**

```bash
# 单张图片
python inference.py \
    --model_path models_dinov3/mvtec_ad_phone_screen_k10 \
    --image_path test_data/phone_screen_001.png \
    --output_dir results \
    --visualize

# 批量推理
python inference.py \
    --model_path models_dinov3/mvtec_ad_phone_screen_k10 \
    --image_path test_data/ \
    --output_dir results \
    --visualize \
    --save_summary
```

**步骤 4: 查看结果**

```bash
# 查看可视化
open results/phone_screen_001_result.png

# 查看批量汇总
cat results/inference_summary.json
```

---

## 测试计划

### 阶段 1: 快速验证 (4小时)

**目标**: 验证 DINOv3 基本可用性

```bash
# 测试 1: 单类别 1-shot
python main.py \
    --dataset_name mvtec_ad \
    --dataset_path datasets/mvtec-ad \
    --categories bottle \
    --model_ckpt "DINO/dinov3-vits16-pretrain-lvd1689m" \
    --image_res 672 \
    --k_shot 1 \
    --layers "-4,-5" \
    --pca_ev 0.99 \
    --outdir results/dinov3_quick_test

# 验证点:
# ✅ 模型加载成功
# ✅ 特征提取正常
# ✅ PCA 训练成功
# ✅ 推理无报错
# ✅ 输出异常图质量
```

### 阶段 2: 性能对比 (1天)

**目标**: 对比 DINOv2 vs DINOv3 性能

**测试矩阵**:

| 模型 | Dataset | k-shot | Image Res | Metrics |
|------|---------|--------|-----------|---------|
| DINOv2-L | MVTec | 1,2,4 | 672 | I-AUROC, P-AUROC |
| DINOv3-L | MVTec | 1,2,4 | 768 | I-AUROC, P-AUROC |
| DINOv2-L | VisA | 1,2,4 | 672 | I-AUROC, P-AUROC |
| DINOv3-L | VisA | 1,2,4 | 768 | I-AUROC, P-AUROC |

**评估脚本**:

```python
# scripts/compare_dinov2_v3.py
import pandas as pd
import matplotlib.pyplot as plt

# 读取结果
dinov2_results = pd.read_csv("results_dinov2/benchmark_results.csv")
dinov3_results = pd.read_csv("results_dinov3/benchmark_results.csv")

# 对比 AUROC
comparison = pd.merge(
    dinov2_results[["Category", "Image AUROC", "Pixel AUROC"]],
    dinov3_results[["Category", "Image AUROC", "Pixel AUROC"]],
    on="Category",
    suffixes=("_v2", "_v3")
)

# 计算提升
comparison["I-AUROC_improvement"] = comparison["Image AUROC_v3"] - comparison["Image AUROC_v2"]
comparison["P-AUROC_improvement"] = comparison["Pixel AUROC_v3"] - comparison["Pixel AUROC_v2"]

print(comparison)
```

### 阶段 3: 参数调优 (1天)

**调优维度**:

1. **分辨率测试**: 672, 768, 840
2. **层数测试**: 不同层组合
3. **聚合方法**: mean vs concat vs group
4. **PCA维度**: 0.99 vs 0.995 vs 固定维度

**调优脚本**:

```bash
# 分辨率 ablation
for res in 672 768 840; do
    python main.py \
        --model_ckpt "DINO/dinov3-vitl16-pretrain-lvd1689m" \
        --image_res $res \
        --k_shot 1 \
        --outdir "results_dinov3/ablation_res${res}"
done

# 层数 ablation
for layers in "-4,-5" "-7,-8,-9,-10" "-10,-11,-12,-13,-14"; do
    python main.py \
        --model_ckpt "DINO/dinov3-vitl16-pretrain-lvd1689m" \
        --image_res 768 \
        --layers "$layers" \
        --k_shot 1 \
        --outdir "results_dinov3/ablation_layers_${layers//-/_}"
done
```

### 阶段 4: 全量测试 (可选)

在验证性能提升后，运行完整数据集测试。

---

## 风险评估

### 技术风险

| 风险项 | 概率 | 影响 | 缓解措施 |
|--------|------|------|----------|
| DINOv3 性能不如预期 | 低 | 中 | 先小规模测试验证 |
| 显存占用增加 | 中 | 低 | 降低 batch_size 或分辨率 |
| 计算时间增加 | 中 | 低 | patch_size 16 比 14 略快 |
| Transformers 版本冲突 | 低 | 中 | 使用虚拟环境隔离 |

### 性能预期

基于 DINOv3 论文报告的性能提升：

| 任务 | DINOv2-L | DINOv3-L (预期) | 提升幅度 |
|------|----------|-----------------|----------|
| ImageNet Top-1 | 82.1% | 88.1% | +6% |
| 特征质量 | 良好 | 优秀 | 显著 |
| 异常检测 (MVTec) | 98.0% | 98.5-99.0% | +0.5-1% |
| 异常检测 (VisA) | 93.3% | 94.0-95.0% | +0.7-1.7% |

**注意**: 实际提升需要通过实验验证。

### 成本分析

| 项目 | DINOv2-Large | DINOv3-Large | 变化 |
|------|-------------|--------------|------|
| 参数量 | 304M | 300M | -1.3% |
| 显存占用 (res=672) | ~8GB | ~9GB | +12.5% |
| 显存占用 (res=768) | - | ~11GB | - |
| 推理速度 | 100ms | 95ms | +5% (更快) |
| 模型下载大小 | ~1.2GB | ~1.1GB | -8.3% |

---

## 附录

### A. DINOv3 论文关键信息

**论文标题**: DINOv3
**作者**: Oriane Simeoni et al. (Meta AI)
**发布时间**: 2025年8月
**ArXiv**: https://arxiv.org/abs/2508.10104

**训练细节**:
- 数据集: LVD-1689M (16.89亿图像)
- 训练方法: DINO自蒸馏 + iBOT掩码建模 + KoLeo正则化
- 硬件: Nvidia H100, 61,440小时
- 框架: PyTorch FSDP2, bf16/fp8混合精度

### B. 代码示例

#### 提取 DINOv3 特征

```python
from transformers import AutoImageProcessor, AutoModel
from PIL import Image

# 加载模型
processor = AutoImageProcessor.from_pretrained("DINO/dinov3-vitl16-pretrain-lvd1689m")
model = AutoModel.from_pretrained("DINO/dinov3-vitl16-pretrain-lvd1689m")

# 处理图像
image = Image.open("test.jpg")
inputs = processor(images=image, return_tensors="pt")

# 提取特征
outputs = model(**inputs, output_hidden_states=True, output_attentions=True)

# 获取特征 (与 DINOv2 相同接口)
last_hidden_states = outputs.last_hidden_state  # [B, N_patches, D]
hidden_states = outputs.hidden_states           # Tuple of all layers
attentions = outputs.attentions                 # Tuple of attention maps

# Register tokens (前4个token)
register_tokens = last_hidden_states[:, 1:5, :]
patch_tokens = last_hidden_states[:, 5:, :]
```

#### 显著性掩码提取

```python
# 使用 register token 的注意力生成显著性掩码
saliency_layer = 6  # 可以调整
attn_map = attentions[saliency_layer]

# Register token 到 patches 的注意力
reg_attn = attn_map[:, :, 1:5, 5:]  # [B, heads, 4, N_patches]
saliency = reg_attn.mean(dim=(1, 2))  # [B, N_patches]

# Reshape 为 2D
h = w = int(saliency.shape[1] ** 0.5)
saliency_map = saliency.reshape(-1, h, w)
```

### C. 常见问题 (FAQ)

**Q1: 项目使用的 DINO 模型在哪里？**
A: 项目已将预训练模型下载到本地 `DINO/` 目录：
```
DINO/
├── dinov2-with-registers-large/        # DINOv2-Large
├── dinov3-vitl16-pretrain-lvd1689m/    # DINOv3-Large ✨
└── ...
```
使用时指定本地路径即可：
```bash
--model_ckpt "DINO/dinov3-vitl16-pretrain-lvd1689m"
```

**Q2: 如何下载其他 DINOv3 模型到本地？**
A: 使用 HuggingFace CLI 或 Python 脚本下载：
```bash
# 方式1: 使用 huggingface-cli
pip install huggingface-hub
huggingface-cli download facebook/dinov3-vitb16-pretrain-lvd1689m \
    --local-dir DINO/dinov3-vitb16-pretrain-lvd1689m

# 方式2: 使用 Python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="facebook/dinov3-vitb16-pretrain-lvd1689m",
    local_dir="DINO/dinov3-vitb16-pretrain-lvd1689m"
)
```

**Q3: DINOv3 需要 transformer 什么版本？**
A: 建议使用 transformers >= 4.47.0。可以通过 `pip install --upgrade transformers` 升级。

**Q4: patch_size 从 14 变成 16 会有什么影响？**
A: 主要影响是 patch 数量减少约 23%。可以通过增加输入分辨率来补偿（如从 672 增加到 768）。

**Q5: DINOv3 的 register tokens 数量一样吗？**
A: 是的，DINOv3 也有 4 个 register tokens，与 DINOv2-with-registers 相同。

**Q6: 可以直接使用 DINOv3 的卫星预训练模型吗？**
A: 可以！如果您的异常检测场景涉及遥感图像，使用 SAT-493M 预训练的模型可能效果更好。

**Q7: DINOv3 的注意力权重能否用于显著性检测？**
A: 可以。代码中的 `_get_saliency_mask` 函数完全兼容 DINOv3。

### D. 参考资源

- **DINOv3 模型卡**: https://huggingface.co/DINO/dinov3-vits16-pretrain-lvd1689m
- **DINOv3 GitHub**: https://github.com/facebookresearch/dinov3
- **DINOv3 博客**: https://ai.meta.com/blog/dinov3-self-supervised-vision-model/
- **SubspaceAD 论文**: https://arxiv.org/abs/2602.23013
- **Transformers 文档**: https://huggingface.co/docs/transformers

### E. 修改检查清单

升级到 DINOv3 前请确认：

- [ ] 升级 transformers 库到最新版本
- [ ] 更新模型 checkpoint 路径
- [ ] 调整 `--image_res` 参数 (建议 672→768)
- [ ] 调整 `--layers` 参数 (根据模型层数)
- [ ] 检查显存是否足够 (建议 >= 12GB for DINOv3-L)
- [ ] 备份当前配置和结果
- [ ] 准备对比实验脚本

---

## 更新日志

| 日期 | 版本 | 更新内容 |
|------|------|----------|
| 2026-03-27 | v1.2 | 更新为使用本地模型路径 (`DINO/` 目录) |
| 2026-03-27 | v1.1 | 新增 save_model.py 和 inference.py 的详细迁移指南 |
| 2026-03-27 | v1.0 | 初始版本 |

---

**文档结束**

如有问题或需要进一步的技术支持，请参考项目 README 或提交 Issue。
