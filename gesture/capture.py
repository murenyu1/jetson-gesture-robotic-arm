# -*- coding: utf-8 -*-
"""
手势数据集采集脚本（用电脑本地摄像头）

用法：
    python capture.py            # 用 0 号摄像头
    python capture.py --cam 1    # 用 1 号摄像头

按键：
    1        切换到「点赞 thumbs_up」
    2        切换到「OK ok」
    3        切换到「无手势 none」（负样本）
    4        切换到「祈祷 pray」
    5        切换到「单手比心 heart_single」
    6        切换到「数字5 five」
    空格     抓拍一帧
    a        开关自动连拍（每 0.35 秒一张，适合手缓慢变换姿势时用）
    q / ESC  退出

采集到的图片会按类别自动分到 train / val 两个目录（每 5 张抽 1 张进 val）。
「none」类会在采集时自动生成空标签文件，标注时不用管它。

为什么要采「无手势」这一类：
    如果数据集里只有手势图片，模型会把桌子、脸、衣服都当成手势乱框。
    采几十张画面里没有手势的图，能明显压住误检。
"""

import os
import time
import argparse

import cv2

# 本文件所在目录（d:\PythonProject\gesture）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# 键盘数字 = 下标 + 1。新增类别只能往后追加，插在中间会让已有标签的类别编号错位。
# 注意 none 只是负样本，不写进 data.yaml，采集时自动生成空标签文件。
CLASSES = [
    ("thumbs_up", "点赞"),
    ("ok", "OK"),
    ("none", "无手势(负样本)"),
    ("pray", "祈祷"),
    ("heart_single", "单手比心"),
    ("five", "数字5"),
]

CAPTURE_W = 640          # 与客户端 config.py 的 FRAME_WIDTH 保持一致
CAPTURE_H = 480
AUTO_INTERVAL = 0.35     # 自动连拍间隔（秒）
VAL_EVERY = 5            # 每采集 5 张，抽 1 张进验证集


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam", type=int, default=0, help="摄像头序号，默认 0")
    args = parser.parse_args()

    ensure_dirs()

    cap = cv2.VideoCapture(args.cam, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("打不开 %d 号摄像头，换个序号试试：python capture.py --cam 1" % args.cam)
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_H)

    cls_idx = 0
    auto = False
    last_auto = 0.0
    total = {name: count_existing(name) for name, _ in CLASSES}
    session = 0     # 本次运行新拍的张数

    print("=" * 50)
    print("   ".join("%d=%s" % (i + 1, cn) for i, (_, cn) in enumerate(CLASSES)))
    print("空格=抓拍   a=自动连拍   q=退出")
    print("已有数据：%s" % total)
    print("=" * 50)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("读不到画面，摄像头可能被其他程序占用了")
            break

        frame = cv2.flip(frame, 1)      # 镜像显示，像照镜子一样，手移动方向更自然
        clean = frame.copy()            # 存档要用没画过字的干净图

        name, cn = CLASSES[cls_idx]
        draw_hud(frame, name, cn, total[name], auto)
        cv2.imshow("gesture capture", frame)

        key = cv2.waitKey(1) & 0xFF
        now = time.time()
        shoot = False

        digit = key - ord("1")
        if 0 <= digit < len(CLASSES):
            cls_idx = digit
            name, cn = CLASSES[cls_idx]
            print(">> 当前类别：%s（%s），已有 %d 张" % (cn, name, total[name]))
        elif key == ord(" "):
            shoot = True
        elif key == ord("a"):
            auto = not auto
            print(">> 自动连拍：%s" % ("开" if auto else "关"))
        elif key in (ord("q"), 27):
            break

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

    cap.release()
    cv2.destroyAllWindows()

    print("=" * 50)
    print("本次新拍 %d 张，各类别累计：" % session)
    for n, c in CLASSES:
        print("  %-10s %s 张" % (n, total[n]))
    print("图片在 %s" % os.path.join(DATASET_DIR, "images"))


if __name__ == "__main__":
    main()
