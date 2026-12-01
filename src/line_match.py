"""候选线对齐工具（修正版）：用像素距离场匹配，不用中点距离。

GPT 指出的 bug：
  旧版用「候选中点 vs GT 中点」的距离做硬门槛。
  当 GT 是长线、候选是它上面的一小段时，中点相距很远，正确的候选被误删。

正确做法：
  - 把 GT 栅格化成掩码
  - 用 distance_transform_edt 算每个像素到最近 GT 线的距离
  - 候选线沿路径采样，统计有多少采样点落在 GT 的 1-2px 邻域内
  - 同时统计候选长度中被 GT 覆盖的比例

这样长 GT + 短候选也能正确匹配。
"""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import distance_transform_edt
from PIL import Image, ImageDraw

SIZE = 1000


def rasterize_segments(segs, size=SIZE, width=1):
    """线段列表 -> 布尔掩码。"""
    img = Image.new("1", (size, size), 0)
    d = ImageDraw.Draw(img)
    for s in segs:
        if isinstance(s, dict):
            pts = [(s["x1"], s["y1"]), (s["x2"], s["y2"])]
        else:
            pts = [(s[0], s[1]), (s[2], s[3])]
        d.line(pts, fill=1, width=width)
    return np.asarray(img, dtype=bool)


def gt_distance_field(gt_segs, size=SIZE, width=1):
    """GT 线段的距离场（每个像素到最近 GT 线的欧氏距离）。"""
    mask = rasterize_segments(gt_segs, size, width)
    # distance_transform_edt 返回「到最近零元素的距离」，所以传 ~mask
    return distance_transform_edt(~mask)


def sample_line(x1, y1, x2, y2, step=1.0):
    """沿线段按固定步长采样（像素坐标）。"""
    ln = math.hypot(x2 - x1, y2 - y1)
    if ln < 1e-6:
        return [(x1, y1)]
    n = max(2, int(ln / step) + 1)
    return [(x1 + (x2 - x1) * i / (n - 1), y1 + (y2 - y1) * i / (n - 1)) for i in range(n)]


def coverage_stats(cand, dist_field, tol=2.0, step=1.0):
    """候选线有多少比例落在 GT 的 tol 像素内。

    返回 (覆盖率, 采样点数)。
    """
    pts = sample_line(cand["x1"], cand["y1"], cand["x2"], cand["y2"], step)
    H, W = dist_field.shape
    hit = 0
    tot = 0
    for (x, y) in pts:
        xi, yi = int(round(x)), int(round(y))
        if 0 <= yi < H and 0 <= xi < W:
            tot += 1
            if dist_field[yi, xi] <= tol:
                hit += 1
    return (hit / tot if tot else 0.0), tot


def is_positive(cand, dist_field, min_cov=0.7, tol=2.0):
    """候选是否为「评分图元」：大部分采样点在 GT 邻域内。"""
    cov, n = coverage_stats(cand, dist_field, tol)
    return cov >= min_cov and n >= 3


class GTIndex:
    """预栅格化所有 GT 图元，避免每条候选重复栅格化（性能关键）。"""

    def __init__(self, gts, size=SIZE, width=5):
        self.size = size
        self.items = []
        for g in gts:
            m = rasterize_segments([g], size, width)
            ys, xs = np.nonzero(m)
            # 存成 set，O(1) 查找
            bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else (0, 0, 0, 0)
            self.items.append({
                "pix": set(zip(ys.tolist(), xs.tolist())),
                "bbox": bbox,
                "sem": g["sem"], "inst": g["inst"],
            })

    def classify(self, cand, min_hit=2, tol=2.0):
        """沿候选采样，统计命中各 GT 图元的次数，取最多的那个类别。

        容差与 is_positive 一致（tol=2px）：栅格用 5px 宽，覆盖 2px 容差。
        优化：先用 GT 的包围盒快速筛，只检查候选附近的 GT。
        """
        from collections import Counter
        pts = sample_line(cand["x1"], cand["y1"], cand["x2"], cand["y2"], 4.0)
        need = max(min_hit, len(pts) // 2)
        # 候选的包围盒（放宽 5px）
        cx0, cx1 = min(p[0] for p in pts) - 5, max(p[0] for p in pts) + 5
        cy0, cy1 = min(p[1] for p in pts) - 5, max(p[1] for p in pts) + 5
        votes = Counter()
        for it in self.items:
            b = it["bbox"]
            if b[2] < cx0 or b[0] > cx1 or b[3] < cy0 or b[1] > cy1:
                continue          # 包围盒不重叠，跳过（快筛）
            pix = it["pix"]
            hit = 0
            for (x, y) in pts:
                if (int(round(y)), int(round(x))) in pix:
                    hit += 1
            if hit >= need:
                votes[(it["sem"], it["inst"])] += 1
        return votes.most_common(1)[0][0] if votes else None


def nearest_gt_class(cand, gt_segs_with_sem):
    """兼容旧接口（慢，仅小规模用）。"""
    idx = GTIndex(gt_segs_with_sem)
    return idx.classify(cand)


if __name__ == "__main__":
    # 自测：长 GT + 它的短候选片段
    gt = [{"x1": 0, "y1": 0, "x2": 100, "y2": 0}]
    cand = {"x1": 0, "y1": 0, "x2": 10, "y2": 0}
    df = gt_distance_field(gt)
    cov, n = coverage_stats(cand, df)
    print(f"长GT+短候选: 覆盖率 {cov:.2f}（旧算法中点距离 45px 会误删，新算法正确）")
    print("is_positive:", is_positive(cand, df))

    far = {"x1": 0, "y1": 50, "x2": 10, "y2": 50}
    cov2, _ = coverage_stats(far, df)
    print(f"远处的线: 覆盖率 {cov2:.2f} → is_positive {is_positive(far, df)}")
