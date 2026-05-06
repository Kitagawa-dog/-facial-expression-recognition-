"""
摄像头实时推理模块

加载剪枝后的模型，通过 OpenCV 打开摄像头，实时检测人脸并识别表情。

流程：
  1. 加载剪枝后的完整模型（model_pruned.pth）
  2. 打开摄像头，逐帧读取画面
  3. 使用 Haar Cascade 检测人脸区域
  4. 对每张人脸：裁剪 -> 灰度转 3 通道 -> 预处理 -> 模型推理 -> 显示结果
  5. 按 'q' 键退出
"""

import torch
import utils
import cv2
import numpy as np
from torchvision import transforms
from PIL import Image

# ==================== 初始化 ====================

# 读取配置
config = utils.read_config()

# 加载剪枝后的完整模型对象（包含网络结构和权重）
# weights_only=False 因为保存的是整个模型对象而非仅 state_dict
device = config['device']
model = torch.load(config['save_path'] + "model_pruned.pth", map_location=device, weights_only=False)
model.eval()  # 切换到评估模式

# 定义输入预处理流水线：与训练时保持一致（Resize 到 224x224 + 转 Tensor）
data_trans = transforms.Compose([
    transforms.Resize([224, 224]),
    transforms.ToTensor()
])

# 表情类别名称列表
# 顺序必须与训练时 sorted(os.listdir()) 的字母序一致（索引 0-6 对应）
label_name = ['Anger', 'Disgust', 'Fear', 'Happiness', 'Neutral', 'Sadness', 'Surprise']

# ==================== 摄像头与人脸检测设置 ====================

# 打开默认摄像头（设备编号 0）
cap = cv2.VideoCapture(0)

# 加载 OpenCV 内置的 Haar Cascade 人脸检测器
# 该分类器通过级联的 Haar 特征快速检测正面人脸
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# ==================== 主循环：逐帧处理 ====================

while True:
    # 读取一帧画面
    ret, frame = cap.read()
    if not ret:
        break

    # 转为灰度图（Haar Cascade 要求灰度输入）
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 检测人脸，返回每个人脸的矩形框 (x, y, w, h)
    # scaleFactor=1.1: 每次缩放 10%，控制检测粒度
    # minNeighbors=5: 候选框至少被检测到 5 次才认为是人脸，越高越严格
    faces_rects = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces_rects:
        # 在原图上绘制绿色矩形框标注人脸位置
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # ---- 人脸区域预处理 ----
        # 1. 从灰度图中裁剪人脸区域
        face_img = gray[y: y + h, x: x + w]
        # 2. 灰度图单通道 -> 复制为 3 通道（模型输入要求 3 通道）
        face_img = np.stack([face_img] * 3, axis=-1)  # 形状: (h, w, 3)
        # 3. 转为 PIL Image，再应用预处理（Resize + ToTensor）
        face_img = Image.fromarray(face_img)
        face_img = data_trans(face_img).unsqueeze(0).to(device)  # 增加 batch 维度: (1, 3, 224, 224)

        # ---- 模型推理 ----
        with torch.no_grad():  # 禁用梯度计算，节省内存
            label_pd = model(face_img)  # 前向传播，输出 7 个类别的 logits
        predict_np = np.argmax(label_pd.cpu().numpy(), axis=1)  # 取最大值对应的类别索引
        fer_text = label_name[predict_np[0]]  # 将索引映射为表情名称

        # ---- 在画面上叠加文字标注 ----
        # 红色文字，显示在人脸框上方
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, fer_text, (x, y), font, 1.5, (0, 0, 255), 2, cv2.LINE_AA)

    # 显示处理后的画面
    cv2.imshow('Face Detection', frame)

    # 按 'q' 键退出循环
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ==================== 清理资源 ====================
cap.release()           # 释放摄像头
cv2.destroyAllWindows() # 关闭所有 OpenCV 窗口
