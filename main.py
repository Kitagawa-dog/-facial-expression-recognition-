"""
主入口模块：表情识别训练 + 模型剪枝流水线

本脚本完成两个阶段的工作：
  阶段一：正常训练 —— 使用预训练 ResNet-18 在 7 类表情数据集上微调，并保存训练曲线和预测可视化
  阶段二：模型剪枝 —— 基于 Network Slimming 进行迭代式结构化剪枝，每轮剪枝后重新训练，
          最终得到体积更小、速度更快的模型
"""

import torch
import utils
import os
import torch_pruning as tp
from dataset import MyDataSet, read_split_data
from torchvision import transforms
from model import my_model

# ==================== 初始化 ====================

# 从 config.json 读取所有超参数（路径、设备、学习率等）
config = utils.read_config()

# 设置全局随机种子，保证实验可复现
utils.set_seed(config['seed'])

# 选择计算设备：优先使用 GPU（cuda:0），不可用时回退到 CPU
device = torch.device(config['device'] if torch.cuda.is_available() else "cpu")

# ==================== 数据准备 ====================

# 读取训练集和验证集的图片路径及对应标签
# 返回值：(图片路径列表, 标签列表, [], [])
train_path, train_label, _, _ = read_split_data(config['train_data_root'])
test_path, test_label, _, _ = read_split_data(config['test_data_root'])

# 定义数据预处理流水线
# 训练集和验证集统一 Resize 到 224x224（ResNet-18 的标准输入尺寸）并转为 Tensor
data_transform = {
    "train": transforms.Compose([
        transforms.Resize((224, 224)),  # 缩放到统一尺寸
        transforms.ToTensor()           # 转为 [0,1] 范围的 Tensor，通道维度前置 (C, H, W)
    ]),
    "test": transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
}

# 构建 PyTorch Dataset 对象
train_dataset = MyDataSet(train_path, train_label, transform=data_transform["train"])
test_dataset = MyDataSet(test_path, test_label, transform=data_transform["test"])

# 构建 DataLoader：batch_size=8，训练集打乱顺序，验证集不打乱
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=8, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=8)

# ==================== 模型构建 ====================

# 创建 ResNet-18 模型（ImageNet 预训练，最后一层替换为 7 类输出），并移到目标设备
model = my_model().to(device)

# 使用 Adam 优化器，学习率从 config 中读取
optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])

# ==================== 阶段一：正常训练 ====================

# 用于记录每个 epoch 的训练/验证 loss 和 accuracy
train_losses, train_accs = [], []
test_losses, test_accs = [], []

for epoch in range(config['epochs']):
    # 训练一个 epoch，返回平均 loss 和准确率
    train_loss, train_acc = utils.trainer(model, optimizer, train_loader, config, epoch)
    # 在验证集上评估，返回平均 loss 和准确率
    test_loss, test_acc = utils.evaluator(model, test_loader, config)

    train_losses.append(train_loss)
    train_accs.append(train_acc)
    test_losses.append(test_loss)
    test_accs.append(test_acc)

    print(f"Epoch {epoch}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.3f}, Test Loss={test_loss:.4f}, Test Acc={test_acc:.3f}")

# 绘制并保存训练过程的 loss/accuracy 曲线图
utils.plot_training_history(train_losses, train_accs, test_losses, test_accs, config['save_path'])

# 从训练集目录名获取类别名列表（按字母序排列，与标签索引 0-6 对应）
class_names = sorted(os.listdir(config['train_data_root']))

# 绘制并保存一批预测结果的可视化网格图（绿色=正确，红色=错误）
utils.plot_predictions(model, test_loader, config, class_names, config['save_path'])

# 保存原始模型的权重（仅保存 state_dict，体积较小）
torch.save(model.state_dict(), config['save_path'] + "model.pth")

# ==================== 阶段二：模型剪枝 ====================
print("\n========== 开始模型剪枝 ==========")

# 构建忽略层列表：最后的全连接输出层（输出维度=7）不参与剪枝
# 因为剪枝会改变通道数，如果剪掉输出层会改变分类数量
ignored_layers = []
for m in model.modules():
    if isinstance(m, torch.nn.Linear) and m.out_features == config['num_class']:
        ignored_layers.append(m)

# 定义一个 dummy 输入，用于统计模型的计算量（MACs）和参数量
example_inputs = torch.randn(1, 3, 224, 224).to(device)

# 使用自定义的 Network Slimming 重要性评估策略
# 以 BatchNorm 层的 gamma（缩放因子）绝对值作为通道重要性指标
imp = utils.MySlimmingImportance()

# 迭代剪枝轮数 = 训练轮数（每轮剪掉一部分，然后重新训练恢复精度）
iterative_steps = config['epochs']

# 初始化剪枝器
# - model: 待剪枝的模型
# - example_inputs: 用于追踪计算图的 dummy 输入
# - importance: 通道重要性评估策略
# - iterative_steps: 迭代剪枝的总步数
# - pruning_ratio: 目标剪枝比例（剪掉 50% 的参数）
# - ignored_layers: 不参与剪枝的层列表
pruner = utils.MySlimmingPruner(
    model,
    example_inputs,
    importance=imp,
    iterative_steps=iterative_steps,
    pruning_ratio=0.5,  # 目标稀疏性：剪掉 50% 的参数
    ignored_layers=ignored_layers,
)

# 统计并打印剪枝前的参数量和计算量
base_macs, base_nparams = tp.utils.count_ops_and_params(model, example_inputs)
print(f"剪枝前 - Params: {base_nparams / 1e6:.2f} M, MACs: {base_macs / 1e9:.2f} G")

# 记录剪枝+再训练过程中的指标
prune_train_losses, prune_train_accs = [], []
prune_test_losses, prune_test_accs = [], []

for epoch in range(config['epochs']):
    # 执行一步剪枝：按照重要性排序，剪掉最不重要的通道
    pruner.step()

    # 统计并打印剪枝后的参数量和计算量变化
    macs, nparams = tp.utils.count_ops_and_params(model, example_inputs)
    print(f"Epoch {epoch} 剪枝后 - Params: {base_nparams / 1e6:.2f} M => {nparams / 1e6:.2f} M, "
          f"MACs: {base_macs / 1e9:.2f} G => {macs / 1e9:.2f} G")

    # 剪枝后重新创建优化器（因为模型结构变了，需要新的优化器状态）
    prune_optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])

    # 在剪枝后的模型上重新训练一个 epoch，恢复因剪枝损失的精度
    train_loss, train_acc = utils.trainer(model, prune_optimizer, train_loader, config, epoch)
    test_loss, test_acc = utils.evaluator(model, test_loader, config)

    prune_train_losses.append(train_loss)
    prune_train_accs.append(train_acc)
    prune_test_losses.append(test_loss)
    prune_test_accs.append(test_acc)

    print(f"Prune Epoch {epoch}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.3f}, "
          f"Test Loss={test_loss:.4f}, Test Acc={test_acc:.3f}")

# 绘制并保存剪枝后训练过程的 loss/accuracy 曲线图
utils.plot_training_history(prune_train_losses, prune_train_accs, prune_test_losses, prune_test_accs,
                            config['save_path'] + "prune_")

# 绘制并保存剪枝后模型的预测结果可视化
utils.plot_predictions(model, test_loader, config, class_names, config['save_path'] + "prune_")

# 保存剪枝后的完整模型对象（包含剪枝后的网络结构，deploy.py 加载时需要）
torch.save(model, config['save_path'] + "model_pruned.pth")

# 打印最终的剪枝效果对比
final_macs, final_nparams = tp.utils.count_ops_and_params(model, example_inputs)
print(f"\n========== 剪枝完成 ==========")
print(f"Params: {base_nparams / 1e6:.2f} M => {final_nparams / 1e6:.2f} M")
print(f"MACs:   {base_macs / 1e9:.2f} G => {final_macs / 1e9:.2f} G")
