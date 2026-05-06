"""
模型定义模块

基于 torchvision 的 ResNet-18，使用 ImageNet 预训练权重，
将最后的全连接层替换为 7 类输出（对应 7 种表情类别）。
"""

import torch
import torch.nn as nn
import torchvision.models as models


class my_model(nn.Module):
    """
    表情识别模型：ResNet-18 迁移学习

    原始 ResNet-18 的最后一层全连接层输出 1000 类（ImageNet 分类数），
    这里替换为输出 7 类（7 种表情），其余层保持 ImageNet 预训练权重不变。

    Args:
        num_classes (int): 分类类别数，默认 7
    """

    def __init__(self, num_classes=7):
        super(my_model, self).__init__()

        # 加载 ResNet-18，使用 ImageNet 预训练权重（V1 版本）
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # 获取原全连接层的输入特征数（ResNet-18 为 512）
        in_features = self.model.fc.in_features

        # 将全连接层替换为输出维度为 num_classes 的新层
        # 新层的权重会随机初始化，其余层保持预训练权重
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入张量，形状 (batch_size, 3, 224, 224)

        Returns:
            输出张量，形状 (batch_size, num_classes)，每行为各类别的 logits
        """
        return self.model(x)
