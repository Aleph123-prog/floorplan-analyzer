"""hatch（填充图案）检测与排除。

CAD 图里的填充（hatch）是密集平行线，间距均匀（5-12px）。它们和墙线在几何上相似，
但局部密度远高于真实图元。

方法：
  1. 整图骨架化 -> 骨架像素
  2. 滑动窗口算局部密度（骨架像素占比）
  3. 密度 > 阈值 的区域标为 hatch
  4. 预测线段若有 >60% 的采样点落在 hatch 区域，则丢弃
"""
from __future__ import annotations

import numpy as np
from skimage.morphology import skeletonize
from scipy.ndimage import uniform_filter


def hatch_mask(alpha: np.ndarray, win: int = 21, thr: float = 0.12) -> np.ndarray:
    """返回 hatch 区域的布尔掩码（True = 填充图案）。"""
    if not alpha.any():
        return np.zeros_like(alpha, dtype=bool)
    sk = skeletonize(alpha.astype(bool)).astype(np.float32)
    # 局部密度：窗口内骨架像素占比
    dens = uniform_filter(sk, size=win, mode="constant", cval=0.0)
    return dens > thr


def is_hatch_segment(x1, y1, x2, y2, hmask, n=9, frac=0.6) -> bool:
    """线段是否大部分落在 hatch 区域。"""
    H, W = hmask.shape
    hits = 0
    tot = 0
    for i in range(n):
        t = i / (n - 1)
        x = int(round(x1 + (x2 - x1) * t))
        y = int(round(y1 + (y2 - y1) * t))
        if 0 <= y < H and 0 <= x < W:
            tot += 1
            if hmask[y, x]:
                hits += 1
    return tot > 0 and hits / tot >= frac


if __name__ == "__main__":
    import sys
    from PIL import Image
    from pathlib import Path
    png = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home()/"Desktop/datasets/test_final/f4wN2.png"
    arr = np.array(Image.open(png).convert("RGBA"))
    alpha = arr[:, :, 3] > 30
    hm = hatch_mask(alpha)
    print(f"{png.name}: 不透明像素 {alpha.sum()}, hatch 区域 {hm.sum()} ({hm.mean():.1%})")
    # 可视化
    out = np.zeros((*alpha.shape, 3), dtype=np.uint8) + 255
    out[alpha] = [200, 200, 200]
    out[hm] = [255, 0, 0]
    Image.fromarray(out).save("/tmp/hatch_vis.png")
    print("-> /tmp/hatch_vis.png")
