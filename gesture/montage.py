# -*- coding: utf-8 -*-
"""
把某一类的全部图片拼成整页缩略图，便于人工快速复核有没有贴错标签。
用法：python montage.py ok heart_single ...
输出：gesture/_review/<类名>_<序号>.jpg
"""
import os
import re
import sys
import cv2
import numpy as np

DATA = r"D:\PythonProject\gesture\dataset_arm\images"
OUT = r"D:\PythonProject\gesture\_review"
CELL_W, CELL_H = 320, 240
COLS, ROWS = 6, 6
PER = COLS * ROWS


def collect(cls):
    items = []
    for split in ("train", "val"):
        d = os.path.join(DATA, split)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            m = re.match(r"^%s_(\d+)\.jpg$" % cls, f)
            if m:
                items.append((int(m.group(1)), split, os.path.join(d, f)))
    items.sort()
    return items


def make_sheets(cls, items):
    os.makedirs(OUT, exist_ok=True)
    n = 0
    for s in range(0, len(items), PER):
        chunk = items[s:s + PER]
        sheet = np.full((ROWS * CELL_H, COLS * CELL_W, 3), 32, np.uint8)
        for k, (idx, split, path) in enumerate(chunk):
            img = cv2.imread(path)
            if img is None:
                continue
            img = cv2.resize(img, (CELL_W, CELL_H))
            r, c = divmod(k, COLS)
            y, x = r * CELL_H, c * CELL_W
            sheet[y:y + CELL_H, x:x + CELL_W] = img
            # 绿框=train 蓝框=val，左上角写编号
            color = (0, 200, 0) if split == "train" else (255, 120, 0)
            cv2.rectangle(sheet, (x, y), (x + CELL_W - 1, y + CELL_H - 1), color, 3)
            cv2.putText(sheet, "%04d" % idx, (x + 6, y + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(sheet, "%04d" % idx, (x + 6, y + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        n += 1
        p = os.path.join(OUT, "%s_%d.jpg" % (cls, n))
        cv2.imwrite(p, sheet)
        print("%s : %d 张 -> %s (%d/%d)" % (cls, len(chunk), p, n,
                                            (len(items) + PER - 1) // PER))


for cls in sys.argv[1:]:
    it = collect(cls)
    print("%s 共 %d 张（train %d / val %d）"
          % (cls, len(it), sum(1 for i in it if i[1] == "train"),
             sum(1 for i in it if i[1] == "val")))
    make_sheets(cls, it)
