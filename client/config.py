# -*- coding: utf-8 -*-
"""
客户端配置文件
集中管理所有可调参数，方便修改
"""

import os

# ============ 机械臂（服务端）连接配置 ============
# 机械臂的 IP 地址，需要改成实际值
# 提示：可在机械臂上用 ifconfig 查看，或看扩展板 OLED 显示的 IP
SERVER_HOST = "192.168.1.11"
# TCP 端口，必须与服务端程序保持一致
# 与服务端 arm_server.py 中的 bind(('0.0.0.0', 1234)) 保持一致
# 注意：不要用 8888，那是机械臂上 JupyterLab 的端口，
#       连上去 TCP 握手会成功但永远收不到视频（假连接）
SERVER_PORT = 1234

# ============ Yolov5 检测配置 ============
# YOLOv5 官方源码目录（可通过环境变量 YOLOV5_DIR 覆盖）
YOLOV5_DIR = os.environ.get("YOLOV5_DIR", "./yolov5")
# 模型权重文件路径（可通过环境变量 MODEL_PATH 覆盖）
# 手势动作需使用自训练的 5 类手势权重 best.pt（避免使用 COCO 预训练权重误映射类别）
MODEL_PATH = os.environ.get("MODEL_PATH", "./weights/best.pt")
# 置信度阈值，低于该值的检测框会被过滤
# 实测正样本 conf 几乎都在 0.86 以上（5% 分位 0.79），负样本 83% 低于 0.6，
# 所以取 0.6 基本不漏检、又能挡掉大部分误检。
# 想更保守可以调到 0.7（误检更少，但 ok/heart_single 会开始漏）
CONF_THRESH = 0.6
# 是否使用 GPU（有 CUDA 则自动使用）
DEVICE = ""  # 空字符串表示自动选择（有 CUDA 用 GPU，否则用 CPU）

# ============ 视频流配置 ============
# 接收到的视频帧显示尺寸（宽 x 高）
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
# 视频帧编码格式（与服务端保持一致）
FRAME_ENCODING = ".jpg"

# ============ 坐标回传配置 ============
# 坐标发送格式，可选择 "json" 或 "csv"
# json: {"targets": [{"x": 320, "y": 240, "conf": 0.9, "cls": 0}, ...]}
# csv : "320,240,0.90,0; ..."
COORD_FORMAT = "json"

# ============ 手动控制配置 ============
# 手动控制面板上每点一次方向按钮，舵机转动的角度
MANUAL_STEP = 10
