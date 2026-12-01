"""局部图像上下文特征（2026-11-14 新增）。

GPT 判断「现有 13 个手工特征不足以稳定区分评分线/非评分线」。
这里补两类局部上下文：

  1. 局部线密度：候选线周围 N 像素内有多少骨架像素
     （区分孤立的评分图元 vs 密集的填充/网格）
  2. 线宽：垂直方向 alpha 分布的有效宽度
     （区分图形线 vs 文字笔画）

用法：
    from local_feat import local_features
    f = local_features(alpha, skel_density, cand)
"""
from __future__ import annotations

import math

import numpy as np


def skeleton_density(alpha: np.ndarray, win: int = 15) -> np.ndarray:
    """预计算骨架的局部密度图（滑动窗口内骨架像素占比）。"""
    from skimage.morphology import skeletonize
    from scipy.ndimage import uniform_filter
    sk = skeletonize(alpha.astype(bool)).astype(np.float32)
    return uniform_filter(sk, size=win, mode="constant", cval=0.0)


def sample_along(x1, y1, x2, y2, n=9):
    pts = []
    for i in range(n):
        t = i / (n - 1)
        pts.append((x1 + (x2 - x1) * t, y1 + (y2 - y1) * t))
    return pts


def local_features(alpha: np.ndarray, dens: np.ndarray, cand: dict) -> list:
    """返回 4 维局部上下文特征。

    [0] 平均局部骨架密度（沿线采样）
    [1] 最大局部骨架密度
    [2] 平均线宽（垂直方向 alpha 覆盖的像素数）
    [3] 沿线 alpha 连续度（有多少采样点落在不透明区域）
    """
    H, W = alpha.shape
    pts = sample_along(cand["x1"], cand["y1"], cand["x2"], cand["y2"], n=9)

    d_vals = []
    opaque = 0
    widths = []
    # 线的法向
    dx, dy = cand["x2"] - cand["x1"], cand["y2"] - cand["y1"]
    ln = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / ln, dx / ln

    for (x, y) in pts:
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= yi < H and 0 <= xi < W):
            continue
        d_vals.append(float(dens[yi, xi]))
        if alpha[yi, xi]:
            opaque += 1
        # 沿法向量测线宽（最多 ±4px）
        w = 0
        for k in range(-4, 5):
            xk = int(round(x + nx * k))
            yk = int(round(y + ny * k))
            if 0 <= yk < H and 0 <= xk < W and alpha[yk, xk]:
                w += 1
        widths.append(w)

    d_mean = float(np.mean(d_vals)) if d_vals else 0.0
    d_max = float(np.max(d_vals)) if d_vals else 0.0
    w_mean = float(np.mean(widths)) if widths else 0.0
    cont = opaque / len(pts) if pts else 0.0

    return [d_mean, d_max, w_mean, cont]


FEATURE_NAMES = ["局部密度均值", "局部密度峰值", "线宽", "连续度"]
