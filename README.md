# 基于 Jetson Nano 与 YOLOv5 的手势识别机械臂控制系统

面向 **Jetson Nano (Dofbot 六自由度机械臂)** 的远程视觉识别与运动控制系统：服务端实时采集摄像头画面并通过自定义 TCP 二进制协议推流，上位机（PyQt5）完成 YOLOv5s 五类手势推理、可视化展示与指令下发，实现手势触发动作与手动关节微调双模式控制。

---

## 系统架构与核心亮点

- **可靠 TCP 自定义分帧协议**：视频下行采用 **4 字节大端长度头 + JPEG 魔数分流**，指令上行采用 **累积缓冲增量 JSON 解码**，彻底解决 TCP 粘包与半包问题。
- **双锁并发与无死锁设计**：服务端按共享资源拆分发送锁与舵机锁，上位机采用 `QThread` + Qt 信号槽异步解耦网络收发、目标检测与界面刷新。
- **防抖与关节安全保护**：手势触发需满足连续 3 帧类别一致确认；所有舵机控制指令均经过各关节物理角度限幅校验（ID1–4/6: `0–180°`，ID5: `0–270°`）。
- **手势检测模型优化**：采集 687 张手势图像，借助 MediaPipe 自动初标 + 人工复核构建 5 类手势数据集（点赞 / OK / 祈祷 / 单手比心 / 数字 5），补充 78 张无关手势负样本重训 YOLOv5s 后，验证集 **mAP@0.5 达 0.9949**，无关手势误检率由 **46% 降至 17%**。

---

## 目录结构

```text
├── client/                    # Windows / PC 端 PyQt5 上位机
│   ├── main.py                # 主界面、手动控制与状态监控入口
│   ├── tcp_client.py          # TCP 异步收发线程与二进制/JSON 协议拆包
│   ├── yolo_detector.py       # YOLOv5s 推理封装
│   ├── config.py              # IP/端口、模型路径与阈值配置
│   └── capture_arm.py         # 从机械臂摄像头远程采集训练图像工具
├── server/                    # Jetson Nano 机械臂服务端
│   └── arm_server.py          # 摄像头推流、增量指令解析与 Dofbot 舵机控制
├── gesture/                   # 数据采集与半自动标注工具链
│   ├── capture.py             # 本地摄像头图像采集
│   ├── auto_label.py          # MediaPipe 辅助自动初标脚本
│   └── montage.py             # 标注结果拼图人工复核脚本
└── requirements.txt
```

---

## 快速开始

### 1. 服务端（Jetson Nano）

确保已安装 `OpenCV` 与 Dofbot `Arm_Lib`，运行服务端监听 TCP 端口 `1234`：

```bash
python3 server/arm_server.py
```

### 2. 上位机（PC / Windows）

1. 安装依赖并准备官方 [ultralytics/yolov5](https://github.com/ultralytics/yolov5) 源码及训练好的权重 `best.pt`（模型权重与数据集不包含在本仓库中）：

```bash
pip install -r requirements.txt
```

2. 在 `client/config.py` 中配置机械臂局域网 `SERVER_HOST`，或通过环境变量指定路径：

```bash
set YOLOV5_DIR=./yolov5
set MODEL_PATH=./weights/best.pt
python client/main.py
```
