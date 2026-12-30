# -*- coding: utf-8 -*-
"""
手势数据集采集脚本（用机械臂上的摄像头）

为什么要有这个脚本：
    gesture/capture.py 是从电脑摄像头取的帧，而实际运行时模型看到的是
    机械臂摄像头的画面。两者相机、分辨率、背景完全不同，模型在电脑摄像头
    上 mAP 0.99，换到机械臂画面上却一个框都出不来。
    所以必须用「模型运行时真正看到的那个相机」重新采数据。

用法：
    1. 先在机械臂上跑 server/arm_server.py（把 ENABLE_GESTURE_ACTION 改成 False，
       采集期间机械臂不会动）
    2. 本地执行：python capture_arm.py

按键：
    1        切换到「点赞 thumbs_up」
    2        切换到「OK ok」
    3        切换到「祈祷 pray」
    4        切换到「单手比心 heart_single」
    5        切换到「数字5 five」
    0 / n    切换到「无手势 none」（负样本）
    空格     抓拍一帧
    a        开关自动连拍（每 0.35 秒一张，适合手缓慢变换姿势时用）
    q / ESC  退出

采集到的图片存到 gesture/dataset_arm/，按类别自动分到 train / val
（每 5 张抽 1 张进 val）。「none」类会自动生成空标签文件，标注时不用管它。

注意：这里故意不做镜像翻转。旧 capture.py 存的是镜像图，
      「看到的」和「模型运行时收到的」不是同一张，等于多引入一层偏差。
      本脚本保证 看到 = 存下 = 运行时输入。
"""

import os
import time

import cv2
import numpy as np

from config import FRAME_WIDTH, FRAME_HEIGHT, SERVER_HOST, SERVER_PORT
from tcp_client import TcpClient

# 本文件在 d:\PythonProject\client 下，数据集放到 d:\PythonProject\gesture\dataset_arm
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "gesture", "dataset_arm")

# 类别名和顺序必须和 gesture/dataset/data.yaml 完全一致，
# 否则重训出来的 best.pt 类别号会和服务端 GESTURE_NAMES 对不上。
CLASSES = [
    ("thumbs_up", "点赞"),
    ("ok", "OK"),
    ("pray", "祈祷"),
    ("heart_single", "单手比心"),
    ("five", "数字5"),
]
NEGATIVE = ("none", "无手势(负样本)")
CHOICES = CLASSES + [NEGATIVE]      # 数字键 1~5 对应前 5 项，0/n 对应最后一项

CAPTURE_W = FRAME_WIDTH             # 与客户端 config.py 保持一致
CAPTURE_H = FRAME_HEIGHT
AUTO_INTERVAL = 0.35                # 自动连拍间隔（秒）
VAL_EVERY = 5                       # 每采集 5 张，抽 1 张进验证集
JPEG_MAGIC = b"\xff\xd8"            # 服务端可能混发文本消息，用它区分


def ensure_dirs():
    """建好数据集目录结构"""
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            os.makedirs(os.path.join(DATASET_DIR, kind, split), exist_ok=True)


def count_existing(cls_name):
    """统计某个类别已经采了多少张（train + val 一起算）"""
    n = 0
    for split in ("train", "val"):
        d = os.path.join(DATASET_DIR, "images", split)
        if os.path.isdir(d):
            n += sum(1 for f in os.listdir(d) if f.startswith(cls_name + "_"))
    return n


def save_frame(frame, cls_name, index, split):
    """保存一帧图片。none 类顺手写一个空标签文件，表示这张图里没有目标"""
    stem = "%s_%04d" % (cls_name, index)
    cv2.imwrite(os.path.join(DATASET_DIR, "images", split, stem + ".jpg"), frame)
    if cls_name == "none":
        open(os.path.join(DATASET_DIR, "labels", split, stem + ".txt"), "w").close()
    return stem


def draw_hud(frame, name, cn, count, auto):
    """在预览画面上叠字。注意 cv2 不支持中文，所以这里只用英文"""
    h, w = frame.shape[:2]
    # 取景框：把手放在这个框里，保证目标在画面中占的比例合适
    cv2.rectangle(frame, (int(w * 0.25), int(h * 0.15)),
                  (int(w * 0.75), int(h * 0.85)), (0, 255, 0), 2)

    cv2.putText(frame, "class: %s (%s)" % (name, cn), (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, "count: %d" % count, (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, "AUTO: %s" % ("ON" if auto else "OFF"), (10, 88),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 255) if auto else (180, 180, 180), 2)
    cv2.putText(frame, "space=shot  a=auto  q=quit", (10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)


def main():
    ensure_dirs()

    client = TcpClient(SERVER_HOST, SERVER_PORT)
    print("正在连接机械臂 %s:%d ..." % (SERVER_HOST, SERVER_PORT))
    try:
        client.connect()
    except Exception as e:
        print("连接失败：%s" % e)
        print("请确认：机械臂已开机、arm_server.py 已在跑、IP 和端口填对了")
        return

    # 视频是连续流，用阻塞读；服务端断开时 recv 返回空，会抛 ConnectionError
    client.sock.settimeout(None)
    print("已连接，开始收帧（画面没出来时检查机械臂摄像头有没有被占用）")

    cls_idx = 0
    auto = False
    last_auto = 0.0
    total = {name: count_existing(name) for name, _ in CHOICES}
    session = 0     # 本次运行新拍的张数
    got_frame = False

    print("=" * 56)
    print("   ".join("%d=%s" % (i + 1, cn) for i, (_, cn) in enumerate(CLASSES)))
    print("   0/n=%s" % NEGATIVE[1])
    print("空格=抓拍   a=自动连拍   q=退出")
    print("已有数据：%s" % total)
    print("=" * 56)

    try:
        while True:
            try:
                payload = client.recv_frame()
            except ConnectionError:
                print("连接已断开（服务端停了？）")
                break

            # 服务端除了视频帧还会发文本消息（MOVING|... / DONE / IDLE），跳过
            if not payload.startswith(JPEG_MAGIC):
                continue

            frame = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue

            # 缩放到和运行时同样的尺寸，保证训练输入分布一致
            frame = cv2.resize(frame, (CAPTURE_W, CAPTURE_H))
            if not got_frame:
                got_frame = True
                print("收到第一帧，图像尺寸 %dx%d" % (frame.shape[1], frame.shape[0]))

            clean = frame.copy()        # 存档要用没画过字的干净图

            name, cn = CHOICES[cls_idx]
            draw_hud(frame, name, cn, total[name], auto)
            cv2.imshow("gesture capture (arm camera)", frame)

            key = cv2.waitKey(1) & 0xFF
            now = time.time()
            shoot = False

            digit = key - ord("1")
            switched = False
            if 0 <= digit < len(CLASSES):
                cls_idx = digit
                switched = True
            elif key in (ord("0"), ord("n")):
                cls_idx = len(CLASSES)
                switched = True
            elif key == ord(" "):
                shoot = True
            elif key == ord("a"):
                auto = not auto
                print(">> 自动连拍：%s" % ("开" if auto else "关"))
            elif key in (ord("q"), 27):
                break

            if switched:
                name, cn = CHOICES[cls_idx]
                print(">> 当前类别：%s（%s），已有 %d 张" % (cn, name, total[name]))

            # 自动连拍模式下按固定间隔抓
            if auto and now - last_auto >= AUTO_INTERVAL:
                shoot = True

            if shoot:
                total[name] += 1
                session += 1
                # 每 VAL_EVERY 张抽一张进验证集
                split = "val" if total[name] % VAL_EVERY == 0 else "train"
                save_frame(clean, name, total[name], split)
                last_auto = now
    finally:
        client.close()
        cv2.destroyAllWindows()

    print("=" * 56)
    print("本次新拍 %d 张，各类别累计：" % session)
    for n, c in CHOICES:
        print("  %-14s %s 张" % (n, total[n]))
    print("图片在 %s" % os.path.join(DATASET_DIR, "images"))
    print("下一步：用 labelImg 标注图片 -> gesture/dataset_arm/data_arm.yaml -> 重训")


if __name__ == "__main__":
    main()
