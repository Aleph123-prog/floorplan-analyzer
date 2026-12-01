"""PNG -> 矢量线段（矢量化）。

输入：1000x1000 RGBA 平面图（透明背景，彩色线条）
输出：线段列表 [(x1,y1,x2,y2, (r,g,b)), ...]

流程：
  1. alpha>0 的像素 = 线条
  2. 骨架化（skimage.skeletonize）得到 1px 中心线
  3. 概率霍夫（cv2.HoughLinesP）检测线段
  4. 每条线段的中点取原图颜色

用法：
    python3 src/vectorize.py --png ../datasets/test_final/xxxx.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import math
from PIL import Image
from skimage.morphology import skeletonize


def load_alpha_mask(png_path: str) -> tuple[np.ndarray, np.ndarray]:
    im = Image.open(png_path).convert("RGBA")
    arr = np.array(im)
    alpha = arr[:, :, 3] > 30           # 不透明像素
    rgb = arr[:, :, :3]
    return alpha, rgb


def vectorize(png_path: str, min_len: int = 12, max_gap: int = 3) -> list[dict]:
    alpha, rgb = load_alpha_mask(png_path)
    if not alpha.any():
        return []

    # 骨架化：把宽度 2-3px 的线压成 1px 中心线
    skel = skeletonize(alpha).astype(np.uint8) * 255

    # 概率霍夫
    lines = cv2.HoughLinesP(
        skel, rho=1, theta=np.pi / 360,
        threshold=10, minLineLength=min_len, maxLineGap=max_gap,
    )
    if lines is None:
        return []

    # cv2 不同版本返回 (N,1,4) 或 (N,4)
    lines = np.asarray(lines).reshape(-1, 4)
    segs = []
    for ln in lines:
        x1, y1, x2, y2 = [int(v) for v in ln]
        if (x2 - x1) ** 2 + (y2 - y1) ** 2 < min_len ** 2:
            continue
        # 线段中点附近取颜色
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2
        color = _sample_color(rgb, alpha, mx, my)
        segs.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "rgb": color})

    return segs


def _sample_color(rgb, alpha, x, y, rad=4) -> tuple[int, int, int]:
    """在中点周围小窗口里找不透明像素，取中位色。"""
    h, w = alpha.shape
    xs = slice(max(0, x - rad), min(w, x + rad + 1))
    ys = slice(max(0, y - rad), min(h, y + rad + 1))
    a = alpha[ys, xs]
    if not a.any():
        return (0, 0, 0)
    px = rgb[ys, xs][a]
    med = np.median(px, axis=0).astype(int)
    return tuple(int(v) for v in med)


def parallel_feature(alpha: np.ndarray, seg: dict, dist: int = 8) -> float:
    """线段中点沿垂直方向 dist 像素处是否有其他不透明像素（判断是否双线）。

    墙是双线（有厚度），尺寸线是单线 —— 这是区分它们的关键。
    """
    h, w = alpha.shape
    x1, y1, x2, y2 = seg["x1"], seg["y1"], seg["x2"], seg["y2"]
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    dx, dy = x2 - x1, y2 - y1
    L = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / L, dx / L          # 单位法向量
    hits = 0
    for sign in (1, -1):
        for d in range(3, dist + 1):
            px, py = int(mx + sign * nx * d), int(my + sign * ny * d)
            if 0 <= px < w and 0 <= py < h and alpha[py, px]:
                hits += 1
                break
    return hits / 2.0


def merge_collinear(segs: list[dict], angle_tol: float = 3.0, dist_tol: float = 4.0) -> list[dict]:
    """把同色、共线的相邻线段合并（霍夫容易把一条线切碎）。"""
    import math
    used = [False] * len(segs)
    out = []
    for i, s in enumerate(segs):
        if used[i]:
            continue
        used[i] = True
        ax1, ay1, ax2, ay2 = s["x1"], s["y1"], s["x2"], s["y2"]
        ang = math.atan2(ay2 - ay1, ax2 - ax1)
        for j in range(i + 1, len(segs)):
            if used[j]:
                continue
            t = segs[j]
            if t["rgb"] != s["rgb"]:
                continue
            ang2 = math.atan2(t["y2"] - t["y1"], t["x2"] - t["x1"])
            d = abs((ang - ang2 + math.pi) % (2 * math.pi) - math.pi)
            if d > math.radians(angle_tol):
                continue
            # 端点距离近
            close = min(
                math.hypot(ax2 - t["x1"], ay2 - t["y1"]),
                math.hypot(ax2 - t["x2"], ay2 - t["y2"]),
                math.hypot(ax1 - t["x1"], ay1 - t["y1"]),
                math.hypot(ax1 - t["x2"], ay1 - t["y2"]),
            )
            if close > dist_tol * 3:
                continue
            # 合并：取最远两点
            pts = [(ax1, ay1), (ax2, ay2), (t["x1"], t["y1"]), (t["x2"], t["y2"])]
            dmax, pair = 0, None
            for a in range(4):
                for b in range(a + 1, 4):
                    dd = math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1])
                    if dd > dmax:
                        dmax, pair = dd, (pts[a], pts[b])
            (ax1, ay1), (ax2, ay2) = pair
            used[j] = True
        out.append({"x1": ax1, "y1": ay1, "x2": ax2, "y2": ay2, "rgb": s["rgb"]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", required=True)
    ap.add_argument("--merge", action="store_true", help="合并共线碎线")
    args = ap.parse_args()

    segs = vectorize(args.png)
    print(f"原始线段: {len(segs)}")
    if args.merge:
        segs = merge_collinear(segs)
        print(f"合并后: {len(segs)}")
    for s in segs[:5]:
        print(s)


if __name__ == "__main__":
    main()
