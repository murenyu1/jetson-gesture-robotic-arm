# -*- coding: utf-8 -*-
"""
Yolov5 目标检测模块
加载本地 yolov5 模型，对视频帧做推理，输出目标坐标
"""

import cv2
import torch


class YoloDetector:
    """Yolov5 检测器"""

    def __init__(self, yolov5_dir, model_path, conf_thres=0.25, device=""):
        """
        参数：
            yolov5_dir: yolov5 源码目录（本地路径）
            model_path: 模型权重 .pt 文件路径
            conf_thres: 置信度阈值
            device:     "cuda" / "cpu" / ""（空串自动选择）
        """
        # 从本地源码加载模型
        self.model = torch.hub.load(
            yolov5_dir,
            "custom",
            path=model_path,
            source="local",
            force_reload=False,
        )
        # 设置置信度阈值
        self.model.conf = conf_thres
        # 指定设备
        if device:
            self.model = self.model.to(device)

    def detect(self, frame):
        """
        对一帧图像做目标检测
        参数：
            frame: numpy 数组，BGR 格式图像（OpenCV 读取的那种）
        返回：
            numpy 数组，每行 [x1, y1, x2, y2, confidence, class_id]
        """
        # yolov5 训练时喂给网络的是 RGB，而本仓库的 AutoShape 不会做 BGR->RGB 转换。
        # 直接把 OpenCV 的 BGR 帧送进去会导致置信度整体塌陷（只有 five 能勉强检出），
        # 所以这里必须先转成 RGB。
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.model(rgb)
        # xyxy[0] 是当前这帧的检测框列表
        return results.xyxy[0].cpu().numpy()

    def get_targets(self, frame):
        """
        获取检测到的目标中心点坐标
        返回：
            list，每个元素是 dict：
            {"x": 中心x, "y": 中心y, "conf": 置信度, "cls": 类别id}
        """
        return self.to_targets(self.detect(frame))

    @staticmethod
    def to_targets(dets):
        """
        把 detect() 返回的检测框转成中心点列表。
        单独拆出来是为了让调用方只推理一次，既能回传坐标、又能拿框去画界面
        """
        targets = []
        for det in dets:
            x1, y1, x2, y2, conf, cls = det
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            targets.append(
                {
                    "x": round(float(cx), 1),
                    "y": round(float(cy), 1),
                    "conf": round(float(conf), 3),
                    "cls": int(cls),
                }
            )
        return targets
