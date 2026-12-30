# -*- coding: utf-8 -*-
"""
自动标注：用 MediaPipe 手部关键点给机械臂摄像头数据集生成 YOLO 标签

为什么这么做：
    gesture/dataset_arm 里的 547 张手势图是手工拍的，一个框都没有。
    在 labelImg 里手画 547 个框太慢，先用 MediaPipe 把手检测出来自动生成
    标签，再人工在 labelImg 里过一遍（补漏检、修错框）。

依赖（只需要 cv2 / numpy / mediapipe，不用 torch）：
    pip install mediapipe
    模型文件 gesture/models/hand_landmarker.task（已下载）

用法（在 d:\\PythonProject\\gesture 下执行）：
    python auto_label.py                # 只填还没有标签的图
    python auto_label.py --limit 20     # 只跑前 20 张，先看看效果
    python auto_label.py --overwrite    # 覆盖已有标签（会丢掉人工改过的框）

输出：
    dataset_arm/labels/{train,val}/<同名>.txt
    每行 <cls_id> <cx> <cy> <w> <h>，全部归一化到 0~1
    检测不到手的图不写标签，最后汇总打印并存入 dataset_arm/unlabeled.txt

注意：
    只处理 5 个手势类；none_*.jpg 是负样本，采集时已写好空标签，这里跳过。

生成完请务必用 labelImg 过一遍：
    labelImg 会直接读脚本写好的 .txt 把框显示出来，重点看「漏检」和「框歪」。
"""

import os
import argparse

import cv2
import numpy as np
import mediapipe as mp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset_arm")
MODEL_PATH = os.path.join(BASE_DIR, "models", "hand_landmarker.task")

# 顺序与 dataset_arm/data_arm.yaml 的 names、客户端 GESTURE_NAMES 一致
CLASS_NAMES = ["thumbs_up", "ok", "pray", "heart_single", "five"]

PAD = 0.10              # 关键点外接框再往外扩 10%，把手掌/手腕边缘也包进来
MIN_CONF = 0.5          # 手部检测置信度下限


def make_landmarker(min_conf):
    """创建 MediaPipe 手部关键点检测器（Tasks API，IMAGE 模式）"""
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=min_conf,
        min_hand_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def box_from_landmarks(landmarks, w, h):
    """
    把 21 个归一化关键点转成像素坐标的最小外接框 (x1, y1, x2, y2)，并裁剪到图内。
    关键点有时会预测到画面外（手腕出画），所以必须裁剪。
    """
    xs = [lm.x * w for lm in landmarks]
    ys = [lm.y * h for lm in landmarks]
    x1, x2 = min(xs), max(xs)
    y1, y2 = min(ys), max(ys)

    bw, bh = x2 - x1, y2 - y1
    x1 -= bw * PAD
    x2 += bw * PAD
    y1 -= bh * PAD
    y2 += bh * PAD

    x1 = max(0.0, min(x1, w - 1.0))
    y1 = max(0.0, min(y1, h - 1.0))
    x2 = max(0.0, min(x2, w - 1.0))
    y2 = max(0.0, min(y2, h - 1.0))
    return x1, y1, x2, y2


def to_yolo_line(cls_id, box, w, h):
    """转成 YOLO 标签行：<cls_id> <cx> <cy> <w> <h>（归一化）"""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0 / w
    cy = (y1 + y2) / 2.0 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return "%d %.6f %.6f %.6f %.6f" % (cls_id, cx, cy, bw, bh)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖已存在的标签文件（会丢掉人工改过的框）")
    parser.add_argument("--limit", type=int, default=0,
                        help="每个 split 最多处理多少张，0 表示不限制（调试用）")
    parser.add_argument("--min-conf", type=float, default=MIN_CONF,
                        help="手部检测置信度下限，默认 %s" % MIN_CONF)
    args = parser.parse_args()

    if not os.path.isfile(MODEL_PATH):
        print("找不到模型文件：%s" % MODEL_PATH)
        print("下载地址：https://storage.googleapis.com/mediapipe-models/"
              "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
        return

    landmarker = make_landmarker(args.min_conf)

    ok_cnt = 0
    skip_cnt = 0
    fail = []       # 检测不到手的图
    per_cls = {n: [0, 0] for n in CLASS_NAMES}   # 类别 -> [成功, 失败]

    for split in ("train", "val"):
        img_dir = os.path.join(DATASET_DIR, "images", split)
        lbl_dir = os.path.join(DATASET_DIR, "labels", split)
        if not os.path.isdir(img_dir):
            continue
        os.makedirs(lbl_dir, exist_ok=True)

        done = 0
        for fn in sorted(os.listdir(img_dir)):
            if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            stem = os.path.splitext(fn)[0]
            cls_name = stem.rsplit("_", 1)[0]
            # 只处理 5 个手势类；none_* 是负样本，采集时已写好空标签
            if cls_name not in CLASS_NAMES:
                continue

            out_path = os.path.join(lbl_dir, stem + ".txt")
            if os.path.exists(out_path) and not args.overwrite:
                skip_cnt += 1
                per_cls[cls_name][0] += 1
                continue

            if args.limit and done >= args.limit:
                break

            cls_id = CLASS_NAMES.index(cls_name)
            img = cv2.imread(os.path.join(img_dir, fn))
            if img is None:
                fail.append((split, fn, "读图失败"))
                per_cls[cls_name][1] += 1
                continue
            h, w = img.shape[:2]

            rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            result = landmarker.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

            if not result.hand_landmarks:
                fail.append((split, fn, "没检测到手"))
                per_cls[cls_name][1] += 1
                done += 1
                continue

            # 偶尔会把手和别的东西都当成手，取外接框面积最大的那只
            best, best_area = None, -1.0
            for lms in result.hand_landmarks:
                box = box_from_landmarks(lms, w, h)
                area = (box[2] - box[0]) * (box[3] - box[1])
                if area > best_area:
                    best, best_area = box, area

            with open(out_path, "w") as f:
                f.write(to_yolo_line(cls_id, best, w, h) + "\n")

            ok_cnt += 1
            per_cls[cls_name][0] += 1
            done += 1

    landmarker.close()

    print("=" * 58)
    print("自动标注完成：成功 %d 张，跳过（已有标签）%d 张，没检测到 %d 张"
          % (ok_cnt, skip_cnt, len(fail)))
    print("-" * 58)
    for n in CLASS_NAMES:
        s, f = per_cls[n]
        print("  %-14s 成功 %3d / 失败 %3d" % (n, s, f))
    print("标签目录：%s" % os.path.join(DATASET_DIR, "labels"))

    if fail:
        print("-" * 58)
        print("下面这些图没自动画上框，需要你在 labelImg 里手工补：")
        for split, fn, why in fail:
            print("  [%s] %s  (%s)" % (split, fn, why))

        list_path = os.path.join(DATASET_DIR, "unlabeled.txt")
        with open(list_path, "w") as f:
            for split, fn, why in fail:
                f.write("%s/%s\t%s\n" % (split, fn, why))
        print("清单已存到 %s" % list_path)


if __name__ == "__main__":
    main()
