"""图元关系图构建 —— L1 的前置。

L0 只用了每个图元自己的几何特征，丢掉了「图元之间的关系」。
但图纸里一个门 = 门框三根线 + 门扇弧，它们的关系（相接、平行、共线）
本身就是最强的信号。这里把图元建成图：

    节点 = 图元
    边   = 两种关系
         1) 几何相接（端点距离 / 端点到线段距离 < eps）
         2) 空间近邻（kNN，捕捉"虽然没接触但属于同一物件"的情况）

输出 edge_index (2, E)，可直接喂给 GAT/GCN。
"""
from __future__ import annotations

import numpy as np


def _endpoints(prim):
    return prim.points[0], prim.points[-1]


def _seg_dist(p, a, b):
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return float(np.linalg.norm(p - a))
    t = max(0.0, min(1.0, float((p - a) @ ab) / denom))
    return float(np.linalg.norm(p - (a + t * ab)))


def build_edges(prims, eps: float = 3.0, knn: int = 4, spatial_weight: float = 1.0):
    """返回 (edge_index, edge_attr)。

    edge_attr 每行 3 维：[是否相接, 端点距离归一化, bbox 中心距离归一化]
    """
    n = len(prims)
    if n == 0:
        return np.zeros((2, 0), np.int64), np.zeros((0, 3), np.float32)

    centers = np.array([p.points.mean(axis=0) for p in prims])
    diag = float(np.linalg.norm(np.ptp(np.vstack([p.points for p in prims]), axis=0))) or 1.0

    edges: dict[tuple[int, int], np.ndarray] = {}

    def add(i, j, touch, gap: float = 0.0):
        if i == j:
            return
        c = float(np.linalg.norm(centers[i] - centers[j]) / diag)
        g = float(min(gap / diag, 1.0))
        a = np.array([float(touch), g, c], np.float32)
        edges[(i, j)] = a
        edges[(j, i)] = a

    # 1) 几何相接
    for i in range(n):
        a0, a1 = _endpoints(prims[i])
        for j in range(i + 1, n):
            b0, b1 = _endpoints(prims[j])
            gap = min(np.linalg.norm(a0 - b0), np.linalg.norm(a0 - b1),
                      np.linalg.norm(a1 - b0), np.linalg.norm(a1 - b1))
            touch = gap <= eps
            if not touch:
                for p in (a0, a1):
                    if _seg_dist(p, b0, b1) <= eps:
                        touch = True
                        break
            if not touch:
                for p in (b0, b1):
                    if _seg_dist(p, a0, a1) <= eps:
                        touch = True
                        break
            if touch:
                add(i, j, True, float(gap))

    # 2) 空间 kNN（补上没接触但相邻的图元）
    if knn > 0 and n > 1:
        d = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        for i in range(n):
            for j in np.argsort(d[i])[:knn]:
                if (i, int(j)) not in edges:
                    add(i, int(j), False)

    if not edges:
        return np.zeros((2, 0), np.int64), np.zeros((0, 3), np.float32)

    keys = list(edges.keys())
    ei = np.array(keys, dtype=np.int64).T
    ea = np.stack([edges[k] for k in keys])
    return ei, ea


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from features import load_svg

    p = sorted((Path(__file__).resolve().parent.parent / "data" / "synthetic").glob("*.svg"))[0]
    prims = load_svg(str(p))
    ei, ea = build_edges(prims)
    print("图元数", len(prims), "边数", ei.shape[1])
    print("前 5 条边:", ei[:, :5].tolist())
    print("边属性:", np.round(ea[:5], 3).tolist())
