"""图元 -> 实例 聚合。

思路（L0 基线，无需训练）：
  1) 按「预测类别」分组 —— 不同类别的图元不可能属于同一实例
  2) 同类别内，两个图元端点距离 < eps 就认为"相连"
     （墙/门框这类线状对象，图纸里本来就是首尾相接画出来的）
  3) 连通分量 = 一个实例
  4) 可选：bbox 包含关系合并（处理被拆成多段的同一物件）

这是"零学习"的强基线，先跑起来拿到第一个 PQ 分数，
再往 L1（图神经网络）/ L2（官方 CNN-GCN）上叠。
"""
from __future__ import annotations

import numpy as np


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def endpoints(prim) -> tuple[np.ndarray, np.ndarray]:
    return prim.points[0], prim.points[-1]


def _endpoint_gap(a, b) -> float:
    """两个图元最近的端点距离（4 种端点组合取最小）。"""
    a0, a1 = endpoints(a)
    b0, b1 = endpoints(b)
    d = [
        np.linalg.norm(a0 - b0), np.linalg.norm(a0 - b1),
        np.linalg.norm(a1 - b0), np.linalg.norm(a1 - b1),
    ]
    return float(min(d))


def _point_seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """点到线段的距离（处理 T 形接头：一条线的端点落在另一条线中段）。"""
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-12:
        return float(np.linalg.norm(p - a))
    t = float((p - a) @ ab) / denom
    t = max(0.0, min(1.0, t))
    return float(np.linalg.norm(p - (a + t * ab)))


def _touch(a, b, eps: float) -> bool:
    """端点相接，或任一端点贴到对方线段上（T 形/十字接头）。"""
    if _endpoint_gap(a, b) <= eps:
        return True
    for p in endpoints(a):
        if _point_seg_dist(p, b.points[0], b.points[-1]) <= eps:
            return True
    for p in endpoints(b):
        if _point_seg_dist(p, a.points[0], a.points[-1]) <= eps:
            return True
    return False


def aggregate(prims, pred_labels, eps: float = 3.0, merge_contained: bool = True) -> list[tuple]:
    """返回实例列表 [(category, set(primitive_id)), ...]

    prims       : list[Primitive]（需有 .pid 和 .points）
    pred_labels : 与 prims 等长的类别预测（字符串/整数）
    eps         : 端点相接的距离阈值，单位与图纸坐标一致
    """
    assert len(prims) == len(pred_labels)
    uf = UnionFind(len(prims))

    # 按类别分桶，只桶内连边，O(n^2) 但单图纸图元数一般几百到几千，够用
    buckets: dict = {}
    for i, lab in enumerate(pred_labels):
        buckets.setdefault(lab, []).append(i)

    for _, idxs in buckets.items():
        for ii in range(len(idxs)):
            for jj in range(ii + 1, len(idxs)):
                i, j = idxs[ii], idxs[jj]
                if _touch(prims[i], prims[j], eps):
                    uf.union(i, j)

    groups: dict[int, set] = {}
    for i in range(len(prims)):
        groups.setdefault(uf.find(i), set()).add(prims[i].pid)

    instances: list[tuple] = []
    for root, pids in groups.items():
        idx0 = next(i for i in range(len(prims)) if prims[i].pid in pids)
        instances.append((pred_labels[idx0], pids))

    if merge_contained:
        instances = _merge_contained(instances, prims)
    return instances


def _bbox(prim):
    return prim.bbox


def _merge_contained(instances, prims, pad: float = 2.0):
    """同类实例若被另一个实例的 bbox 包住、且都贴边，合并。
    典型场景：门框（长方形）里套着门扇线，应算一个门。
    """
    by_pid = {p.pid: p for p in prims}
    merged, used = [], set()
    for i, (ca, sa) in enumerate(instances):
        if i in used:
            continue
        box_a = _union_bbox(sa, by_pid)
        group = set(sa)
        for j, (cb, sb) in enumerate(instances):
            if j <= i or j in used or ca != cb:
                continue
            box_b = _union_bbox(sb, by_pid)
            if _contains(box_a, box_b, pad) or _contains(box_b, box_a, pad):
                group |= sb
                used.add(j)
        merged.append((ca, group))
    return merged


def _union_bbox(sa, by_pid):
    boxes = np.array([_bbox(by_pid[p]) for p in sa if p in by_pid])
    return np.array([boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()])


def _contains(a, b, pad):
    return (a[0] - pad <= b[0] and a[1] - pad <= b[1] and a[2] + pad >= b[2] and a[3] + pad >= b[3])


if __name__ == "__main__":
    # 构造一个"门"：门框（两侧竖线 + 顶横线）+ 门扇弧线，端端相接
    from features import Primitive
    P = [
        Primitive(0, "line", np.array([[0.0, 0], [0, 50]])),
        Primitive(1, "line", np.array([[0.0, 0], [40, 0]])),
        Primitive(2, "line", np.array([[40.0, 0], [40, 50]])),
        Primitive(3, "line", np.array([[0.0, 50], [40, 50]])),   # 另一端封口 -> 同实例
        Primitive(4, "line", np.array([[100.0, 0], [100, 50]])),  # 孤立 -> 独立实例
    ]
    labels = ["door", "door", "door", "door", "door"]
    print(aggregate(P, labels, eps=1.0))
