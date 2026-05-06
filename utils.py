"""
工具函数模块

包含训练流水线中所需的各类工具函数和类：
  - read_config()           读取 config.json 配置文件
  - set_seed()              设置全局随机种子，保证可复现
  - trainer()               训练一个 epoch
  - evaluator()             在验证集上评估一个 epoch
  - plot_training_history() 绘制并保存训练曲线（loss + accuracy）
  - plot_predictions()      绘制并保存预测结果可视化网格图
  - MySlimmingImportance    自定义通道重要性评估（基于 BN gamma 绝对值）
  - MySlimmingPruner        自定义剪枝器（对 BN 权重施加 L1 正则化）
"""

import json
import torch
from tqdm import tqdm
import sys
import torch.nn as nn
import random
import numpy as np
import os
import matplotlib.pyplot as plt
import torch_pruning as tp


def read_config():
    """
    读取 config.json 中的超参数配置。

    Returns:
        dict: 包含所有超参数的字典（对应 config.json 中的 "model_config" 字段）
    """
    with open("config.json", encoding="utf-8") as f:
        config = json.load(f)
    return config['model_config']


def set_seed(seed=0):
    """
    设置全局随机种子，确保实验可复现。

    同时设置 Python random、NumPy、PyTorch CPU 和 CUDA 的随机种子。

    Args:
        seed (int): 随机种子值，默认为 0
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def trainer(model, optimizer, data_loader, config, epoch):
    """
    训练模型一个 epoch。

    流程：遍历所有 batch -> 前向传播 -> 计算 loss -> 反向传播 -> 更新权重

    Args:
        model: PyTorch 模型
        optimizer: 优化器（如 Adam）
        data_loader: 训练数据的 DataLoader
        config: 超参数配置字典
        epoch (int): 当前 epoch 编号（仅用于 tqdm 显示）

    Returns:
        tuple: (平均训练 loss, 训练准确率)
    """
    device = config['device']
    model.train()  # 切换到训练模式（启用 Dropout 和 BatchNorm 的训练行为）

    loss_function = nn.CrossEntropyLoss()  # 交叉熵损失函数（分类任务标准损失）

    total_loss = 0
    correct = 0
    total = 0

    # 用 tqdm 包装 DataLoader，显示训练进度条
    data_loader = tqdm(data_loader)

    for images, labels in data_loader:
        # 将数据移到 GPU（或 CPU）
        images, labels = images.to(device), labels.to(device)

        # 前向传播：输入图片 -> 模型输出 logits
        outputs = model(images)
        # 计算损失
        loss = loss_function(outputs, labels)

        # 反向传播 + 参数更新
        optimizer.zero_grad()  # 清除上一步的梯度
        loss.backward()         # 计算梯度
        optimizer.step()        # 更新模型参数

        # 统计累计 loss 和正确预测数
        total_loss += loss.item()
        _, preds = torch.max(outputs, 1)  # 取概率最大的类别作为预测结果
        correct += torch.sum(preds == labels)
        total += labels.size(0)

    # 返回平均 loss 和准确率
    return total_loss / len(data_loader), correct.item() / total


@torch.no_grad()  # 禁用梯度计算，节省内存，加速推理
def evaluator(model, data_loader, config):
    """
    在验证集上评估模型性能。

    与 trainer 类似，但不进行反向传播和参数更新。

    Args:
        model: PyTorch 模型
        data_loader: 验证数据的 DataLoader
        config: 超参数配置字典

    Returns:
        tuple: (平均验证 loss, 验证准确率)
    """
    device = config['device']
    model.eval()  # 切换到评估模式（关闭 Dropout，BatchNorm 使用全局统计量）

    loss_function = nn.CrossEntropyLoss()

    total_loss = 0
    correct = 0
    total = 0

    for images, labels in data_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = loss_function(outputs, labels)

        total_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels)
        total += labels.size(0)

    return total_loss / len(data_loader), correct.item() / total


def plot_training_history(train_losses, train_accs, test_losses, test_accs, save_path):
    """
    绘制训练过程的 loss 和 accuracy 曲线，并保存为图片。

    左图：训练集和验证集的 loss 随 epoch 变化曲线
    右图：训练集和验证集的 accuracy 随 epoch 变化曲线

    Args:
        train_losses (list[float]): 每个 epoch 的训练 loss
        train_accs (list[float]): 每个 epoch 的训练准确率
        test_losses (list[float]): 每个 epoch 的验证 loss
        test_accs (list[float]): 每个 epoch 的验证准确率
        save_path (str): 图片保存目录
    """
    epochs = range(1, len(train_losses) + 1)

    # 创建 1 行 2 列的子图布局
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 左图：Loss 曲线
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss')
    ax1.plot(epochs, test_losses, 'r-', label='Test Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Test Loss')
    ax1.legend()

    # 右图：Accuracy 曲线
    ax2.plot(epochs, train_accs, 'b-', label='Train Acc')
    ax2.plot(epochs, test_accs, 'r-', label='Test Acc')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Training and Test Accuracy')
    ax2.legend()

    plt.tight_layout()
    # 确保保存目录存在
    os.makedirs(save_path, exist_ok=True)
    plt.savefig(os.path.join(save_path, 'training_history.png'), dpi=150)
    plt.close()
    print(f"Training history saved to {save_path}training_history.png")


@torch.no_grad()
def plot_predictions(model, data_loader, config, class_names, save_path, num_images=16):
    """
    绘制模型预测结果的可视化网格图。

    从验证集中取一个 batch 的图片，用模型进行预测，
    然后以网格形式展示：预测正确显示绿色标题，预测错误显示红色标题。

    Args:
        model: PyTorch 模型
        data_loader: 验证数据的 DataLoader
        config: 超参数配置字典
        class_names (list[str]): 类别名称列表（按字母序排列）
        save_path (str): 图片保存目录
        num_images (int): 展示的图片数量，默认 16
    """
    device = config['device']
    model.eval()

    # 取一个 batch 的数据
    images, labels = next(iter(data_loader))
    images_gpu = images.to(device)

    # 模型推理
    outputs = model(images_gpu)
    _, preds = torch.max(outputs, 1)  # 取最大 logit 对应的类别
    preds = preds.cpu().numpy()
    labels = labels.numpy()

    # 计算网格布局：4 列，行数根据图片数量自动计算
    n = min(num_images, len(images))
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = axes.flatten()

    # 逐张绘制图片和预测结果
    for i in range(n):
        img = images[i].permute(1, 2, 0).numpy()  # (C,H,W) -> (H,W,C) 用于 matplotlib 显示
        axes[i].imshow(img)
        # 预测正确显示绿色，错误显示红色
        color = 'green' if preds[i] == labels[i] else 'red'
        axes[i].set_title(f"Pred: {class_names[preds[i]]}\nTrue: {class_names[labels[i]]}", color=color, fontsize=10)
        axes[i].axis('off')

    # 隐藏多余的子图
    for i in range(n, len(axes)):
        axes[i].axis('off')

    plt.tight_layout()
    os.makedirs(save_path, exist_ok=True)
    plt.savefig(os.path.join(save_path, 'predictions.png'), dpi=150)
    plt.close()
    print(f"Predictions saved to {save_path}predictions.png")


class MySlimmingImportance(tp.importance.Importance):
    """
    自定义通道重要性评估策略（Network Slimming）。

    原理：BatchNorm 层的 gamma（缩放因子）权重的绝对值越大，
    说明对应的特征通道越重要。因此用 |gamma| 作为通道重要性的度量。

    继承自 torch_pruning 的 Importance 基类，重写 __call__ 方法。
    """

    def __call__(self, group, **kwargs):
        """
        计算一个剪枝分组中各通道的重要性分数。

        剪枝分组（group）是一组相互关联的层，剪掉某一层的某个通道时，
        分组内所有层的对应通道都需要同步剪掉。

        Args:
            group: torch_pruning 的剪枝分组，每个元素为 (dep, idxs) 元组
                   dep.target.module: 实际的 nn.Module 层
                   dep.handler: 剪枝函数

        Returns:
            torch.Tensor: 每个通道的重要性分数，形状 (num_channels,)
                         如果分组内没有 BN 层则返回 None（跳过该分组）
        """
        group_imp = []  # 存储分组内各 BN 层的通道重要性

        for dep, idxs in group:
            layer = dep.target.module   # 获取实际的 nn.Module
            prune_fn = dep.handler      # 获取剪枝函数

            # 仅对 BatchNorm 层计算重要性（需要有可学习的 affine 参数）
            if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) and layer.affine:
                # Network Slimming 核心：用 BN 的 gamma 权重绝对值作为重要性
                local_imp = torch.abs(layer.weight.data)
                group_imp.append(local_imp)

        if len(group_imp) == 0:
            return None  # 该分组没有 BN 层，跳过

        # 如果分组内有多个 BN 层，取它们重要性的平均值
        group_imp = torch.stack(group_imp, dim=0).mean(dim=0)
        return group_imp


class MySlimmingPruner(tp.pruner.MetaPruner):
    """
    自定义结构化剪枝器，继承自 torch_pruning 的 MetaPruner。

    在标准剪枝的基础上，对 BatchNorm 的 gamma 权重施加 L1 正则化，
    促使更多 gamma 趋近于零，从而在后续剪枝中更容易被移除。
    """

    def regularize(self, model, reg):
        """
        对模型的 BatchNorm gamma 权重施加 L1 正则化。

        L1 正则化项为 reg * sign(w)，会在梯度中加入一个与权重符号相反的力，
        推动权重向零收缩。这样不重要的通道（gamma 值小的）会更快趋近于零，
        方便后续剪枝时识别和移除。

        Args:
            model: PyTorch 模型
            reg (float): 正则化强度系数
        """
        for m in model.modules():
            # 对所有 BatchNorm 层的 gamma（weight）施加 L1 正则化
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) and m.affine == True:
                # 在梯度上叠加 L1 正则项：grad += reg * sign(weight)
                m.weight.grad.data.add_(reg * torch.sign(m.weight.data))
