"""表格检测：PNG → COCO 格式 bbox + score（企业赛任务 3）。

官方要求（README_版面.md）：
- 5 类：1=table, 2=row, 3=cell, 4=header, 5=column
- bbox = [x, y, width, height]（原图像素坐标）
- 每个预测框必须带 score (0-1)
- 按 image_id + category_id 分组，IoU 匹配，AP50/AP75

方法（无训练数据时）：
1. 形态学检测长横线/长竖线
2. 交叉点 = 单元格角点
3. 网格 → table / row / column / cell
4. 表头 = 第一行（启发式）

用法：
    python3 src/infer_table.py --dir <dev目录> --outdir results_table
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

CATEGORIES = [
    {"id": 1, "name": "table", "supercategory": ""},
    {"id": 2, "name": "row", "supercategory": ""},
    {"id": 3, "name": "cell", "supercategory": ""},
    {"id": 4, "name": "header", "supercategory": ""},
    {"id": 5, "name": "column", "supercategory": ""},
]


def detect_lines(gray, min_len_ratio=0.15):
    """用形态学检测长横线/长竖线。

    关键（2026-11-20 修正）：原 kernel 用 W//30 / H//30，
    对大图（2480×3509）来说 116px 太长，表格竖线只有几百像素高，
    实测竖线检出 0 条。改成 //60 后横 49 竖 47。
    """
    h, w = gray.shape
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 15, 10)
    # 横线
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 60), 1))
    horiz = cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk)
    # 竖线
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, h // 60)))
    vert = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk)
    return horiz, vert


def line_positions(mask, axis):
    """从线掩码提取线坐标（横线取 y，竖线取 x）。"""
    proj = mask.sum(axis=axis)
    thresh = max(proj.max() * 0.2, 1) if proj.max() > 0 else 1
    idx = np.where(proj > thresh)[0]
    # 聚类相邻坐标
    groups = []
    if len(idx) == 0:
        return []
    start = prev = idx[0]
    for v in idx[1:]:
        if v - prev <= 3:
            prev = v
        else:
            groups.append(int((start + prev) / 2))
            start = prev = v
    groups.append(int((start + prev) / 2))
    return groups


def infer_one(png: Path):
    img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {"categories": CATEGORIES, "annotations": []}
    H, W = img.shape
    horiz, vert = detect_lines(img)
    ys = line_positions(horiz, 1)   # 横线的 y
    xs = line_positions(vert, 0)    # 竖线的 x

    annotations = []
    aid = 1
    img_id = png.name

    # 没有足够网格 → 整图当 table
    if len(ys) < 2 or len(xs) < 2:
        annotations.append({
            "id": aid, "image_id": img_id, "category_id": 1,
            "bbox": [0.0, 0.0, float(W), float(H)], "score": 0.3})
        return {"categories": CATEGORIES, "annotations": annotations}

    # 交叉支持定位（GPT 2026-11-20 建议）：
    # 每条横线与多少竖线相交、每条竖线与多少横线相交，
    # 只保留被足够多对向线段支持的线段，排除孤立标题线/页框。
    cross = cv2.dilate(horiz, np.ones((3, 15), np.uint8)) & \
            cv2.dilate(vert, np.ones((15, 3), np.uint8))
    h_support = (cross.sum(axis=1) > 0)   # 每行是否有交叉点
    v_support = (cross.sum(axis=0) > 0)   # 每列是否有交叉点
    # 每条横线 y 必须有交叉支持，否则丢弃
    ys_sup = [y for y in ys if y < len(h_support) and h_support[y]]
    xs_sup = [x for x in xs if x < len(v_support) and v_support[x]]
    if len(ys_sup) >= 2 and len(xs_sup) >= 2:
        ys, xs = ys_sup, xs_sup
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    tw, th = x1 - x0, y1 - y0

    # table（整张表格）
    annotations.append({
        "id": aid, "image_id": img_id, "category_id": 1,
        "bbox": [float(x0), float(y0), float(tw), float(th)], "score": 0.6})
    aid += 1

    # column（每列）
    for i in range(len(xs) - 1):
        annotations.append({
            "id": aid, "image_id": img_id, "category_id": 5,
            "bbox": [float(xs[i]), float(y0), float(xs[i+1] - xs[i]), float(th)],
            "score": 0.5})
        aid += 1

    # row（每行）
    for j in range(len(ys) - 1):
        annotations.append({
            "id": aid, "image_id": img_id, "category_id": 2,
            "bbox": [float(x0), float(ys[j]), float(tw), float(ys[j+1] - ys[j])],
            "score": 0.5})
        aid += 1

    # cell（交叉网格）——限制数量，避免爆炸
    max_cells = 500
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            if aid > max_cells:
                break
            annotations.append({
                "id": aid, "image_id": img_id, "category_id": 3,
                "bbox": [float(xs[i]), float(ys[j]),
                         float(xs[i+1] - xs[i]), float(ys[j+1] - ys[j])],
                "score": 0.4})
            aid += 1

    # header（多候选，GPT 2026-11-20 建议）
    # GT 显示：header 91.8% 在 table 顶部三成内，但可能多级（最多 3 行）。
    # 输出前 3 行作为 header 候选，按距顶部距离递减 score。
    n_hdr = min(3, len(ys) - 1)
    for k in range(n_hdr):
        hh = ys[k+1] - ys[k]
        annotations.append({
            "id": aid, "image_id": img_id, "category_id": 4,
            "bbox": [float(x0), float(ys[k]), float(tw), float(hh)],
            "score": round(0.6 - 0.15*k, 2)})
        aid += 1

    return {"categories": CATEGORIES, "annotations": annotations}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    src, out = Path(args.dir), Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    pngs = sorted(src.glob("*.png"))
    print(f"输入 {len(pngs)} 张 PNG", flush=True)

    for i, png in enumerate(pngs, 1):
        data = infer_one(png)
        (out / f"{png.stem}.json").write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8")
        if i % 20 == 0:
            print(f"  {i}/{len(pngs)}", flush=True)

    print(f"完成 -> {out}")


if __name__ == "__main__":
    main()
