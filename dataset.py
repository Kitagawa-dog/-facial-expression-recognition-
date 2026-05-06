"""
数据集模块

提供两个功能：
  1. read_split_data() —— 扫描数据集目录，收集所有图片路径和对应标签
  2. MyDataSet —— PyTorch Dataset 子类，负责按索引加载单张图片并应用预处理
"""

import os
import json
import random
import torch
from PIL import Image
from torch.utils.data import Dataset


def read_split_data(root, val_rate=0.0):
    """
    扫描数据集目录，收集图片路径和标签。

    目录结构要求：
        root/
        ├── class_0/    (如 Anger/)
        │   ├── img1.jpg
        │   └── img2.jpg
        ├── class_1/    (如 Disgust/)
        │   └── ...
        └── ...

    每个子文件夹的名称即为类别名，类别按字母排序后映射为整数标签（0, 1, 2, ...）。

    Args:
        root (str): 数据集根目录路径
        val_rate (float): 验证集划分比例（本项目未使用，数据集已预先划分好 train/val）

    Returns:
        tuple: (图片路径列表, 标签列表, [], [])
               后两个空列表保留用于兼容，本项目中不使用
    """
    random.seed(0)

    # 检查数据集路径是否存在
    assert os.path.exists(root), "dataset root not found"

    # 获取所有子文件夹名（即类别名），并按字母序排列
    classes = [cla for cla in os.listdir(root) if os.path.isdir(os.path.join(root, cla))]
    classes.sort()

    # 建立 类别名 -> 整数标签 的映射字典
    # 例如: {'Anger': 0, 'Disgust': 1, 'Fear': 2, ...}
    class_indices = dict((k, v) for v, k in enumerate(classes))

    train_images_path = []  # 所有图片的完整路径
    train_images_label = []  # 对应的整数标签

    # 遍历每个类别文件夹，收集图片路径和标签
    for cla in classes:
        cla_path = os.path.join(root, cla)
        images = os.listdir(cla_path)

        for img in images:
            img_path = os.path.join(cla_path, img)
            train_images_path.append(img_path)
            train_images_label.append(class_indices[cla])

    return train_images_path, train_images_label, [], []


class MyDataSet(Dataset):
    """
    自定义 PyTorch Dataset，用于加载表情图片数据。

    每次通过 __getitem__ 获取一张图片时：
      1. 从磁盘读取图片文件
      2. 转换为 RGB 格式（统一通道数）
      3. 应用预处理变换（Resize + ToTensor）
      4. 返回 (图片张量, 标签) 的元组

    Args:
        images_path (list[str]): 图片文件路径列表
        images_class (list[int]): 对应的整数标签列表
        transform: torchvision.transforms 预处理流水线
    """

    def __init__(self, images_path, images_class, transform=None):
        self.images_path = images_path
        self.images_class = images_class
        self.transform = transform

    def __len__(self):
        """返回数据集的总样本数"""
        return len(self.images_path)

    def __getitem__(self, item):
        """
        获取第 item 个样本。

        Args:
            item (int): 样本索引

        Returns:
            tuple: (图片张量, 标签整数)
        """
        # 以 RGB 模式打开图片（统一为 3 通道）
        img = Image.open(self.images_path[item]).convert('RGB')
        label = self.images_class[item]

        # 应用预处理变换（Resize -> ToTensor）
        if self.transform:
            img = self.transform(img)

        return img, label

    @staticmethod
    def collate_fn(batch):
        """
        自定义批处理函数（当前未在 DataLoader 中显式使用）。

        将一个 batch 的 (图片, 标签) 元组列表拆分并堆叠为批次张量。

        Args:
            batch: list of (img_tensor, label_int) 元组

        Returns:
            tuple: (batch_images: Tensor[B,C,H,W], batch_labels: Tensor[B])
        """
        images, labels = tuple(zip(*batch))
        return torch.stack(images, dim=0), torch.tensor(labels)
