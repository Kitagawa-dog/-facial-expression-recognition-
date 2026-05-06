# Facial Expression Recognition with Pruning & Camera Deployment

基于 ResNet-18 的人脸表情识别系统，支持模型结构化剪枝和摄像头实时推理。

## 项目简介

本项目实现了完整的人脸表情识别流水线：

1. **训练阶段** — 使用预训练 ResNet-18 在 7 类表情数据集上微调
2. **剪枝阶段** — 基于 Network Slimming（BN-scale）进行结构化剪枝，模型体积压缩约 75%
3. **部署阶段** — 加载剪枝后模型，通过摄像头实时检测人脸并识别表情

### 支持的表情类别

| 标签 | 表情 |
|------|------|
| 0 | Anger（愤怒） |
| 1 | Disgust（厌恶） |
| 2 | Fear（恐惧） |
| 3 | Happiness（高兴） |
| 4 | Neutral（中性） |
| 5 | Sadness（悲伤） |
| 6 | Surprise（惊讶） |

## 数据集

数据集存放在 `CH6/` 目录下，按类别分文件夹组织，图片为已对齐的人脸图像。

### 目录结构

```
CH6/
├── train/                  # 训练集
│   ├── Anger/
│   ├── Disgust/
│   ├── Fear/
│   ├── Happiness/
│   ├── Neutral/
│   ├── Sadness/
│   └── Surprise/
└── val/                    # 验证集
    ├── Anger/
    ├── Disgust/
    ├── Fear/
    ├── Happiness/
    ├── Neutral/
    ├── Sadness/
    └── Surprise/
```

### 数据分布

| 类别 | 训练集 | 验证集 | 合计 |
|------|--------|--------|------|
| Anger（愤怒） | 161 | 33 | 194 |
| Disgust（厌恶） | 168 | 49 | 217 |
| Fear（恐惧） | 68 | 22 | 90 |
| Happiness（高兴） | 1151 | 298 | 1449 |
| Neutral（中性） | 650 | 164 | 814 |
| Sadness（悲伤） | 522 | 132 | 654 |
| Surprise（惊讶） | 314 | 81 | 395 |
| **合计** | **3034** | **779** | **3813** |

> **注意**：数据集存在明显的类别不平衡，Happiness 类样本数远多于 Fear 类。这可能导致模型在少数类别上的识别精度较低。

## 项目结构

```
.
├── main.py              # 主入口：训练 + 剪枝流水线
├── model.py             # 模型定义（ResNet-18, 7类输出）
├── dataset.py           # 数据集加载与 PyTorch Dataset
├── utils.py             # 训练/评估/可视化/剪枝工具函数
├── deploy.py            # 摄像头实时推理
├── config.json          # 超参数配置
├── CH6/                 # 数据集
│   ├── train/           # 训练集（约 3034 张）
│   └── val/             # 验证集（约 779 张）
└── save_path/           # 模型与可视化输出
    ├── model.pth                # 原始模型
    ├── model_pruned.pth         # 剪枝后模型
    ├── training_history.png     # 训练曲线
    ├── predictions.png          # 预测可视化
    └── prune_/                  # 剪枝后结果
        ├── training_history.png
        └── predictions.png
```

## 环境依赖

- Python >= 3.8
- CUDA（推荐，支持 CPU 回退）

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 准备数据集

将表情图片按类别放入 `CH6/train/` 和 `CH6/val/` 目录下，每个类别一个子文件夹：

```
CH6/
├── train/
│   ├── Anger/
│   ├── Disgust/
│   ├── Fear/
│   ├── Happiness/
│   ├── Neutral/
│   ├── Sadness/
│   └── Surprise/
└── val/
    ├── ...
```

### 2. 修改配置

编辑 [config.json](config.json) 中的路径和其他超参数：

```json
{
  "model_config": {
    "train_data_root": "CH6/train",
    "test_data_root": "CH6/val",
    "num_class": 7,
    "device": "cuda:0",
    "seed": 0,
    "save_path": "save_path/",
    "batch_size": 8,
    "epochs": 5,
    "img_size": 224,
    "learning_rate": 0.0001,
    "optimizer": "Adam"
  }
}
```

### 3. 训练与剪枝

```bash
python main.py
```

训练完成后，`save_path/` 下会生成原始模型和剪枝后模型，以及训练曲线和预测可视化图片。

### 4. 摄像头实时推理

```bash
python deploy.py
```

程序会打开摄像头，实时检测人脸并叠加表情识别结果。按 `q` 退出。

## 核心设计

### 模型结构

使用 `torchvision.models.resnet18`（ImageNet 预训练），将最后的全连接层从 1000 类替换为 7 类输出。

### 剪枝策略

采用 **Network Slimming** 方法：

- 以 BatchNorm 层的缩放因子（gamma）作为通道重要性指标
- 使用 `torch_pruning` 库进行迭代式结构化剪枝
- 每轮剪枝后重新训练，迭代 `epochs` 轮
- 最终全连接输出层（7 类）不参与剪枝
- 目标稀疏度：50%

### 剪枝效果

| 指标 | 剪枝前 | 剪枝后 |
|------|--------|--------|
| 模型大小 | ~44.8 MB | ~11.3 MB |
| 参数量 | ~11.2 M | ~2.8 M |

## 参考

- [torch_pruning](https://github.com/VainF/Torch-Pruning) — 结构化剪枝库
- [Network Slimming](https://arxiv.org/abs/1708.06659) — Learning Efficient Convolutional Networks through Network Slimming
