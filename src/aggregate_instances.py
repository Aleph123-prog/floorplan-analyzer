"""实例聚合：把同类别、空间邻近的图元聚成 Thing 实例。

规则：
  - 官方 id 1-30 是 Thing（可数物件），需要非负实例号
  - 官方 id 31-35 是 Stuff（墙/幕墙/栏杆/停车位/成排座椅），实例号恒为 -1
  - 同类别内，两个图元端点距离 < eps 或 bbox 间距 < gap 就认为属于同一物件
  - 连通分量 = 一个实例，按出现顺序编号
"""
from __future__ import annotations

import math

import numpy as np

THING_MAX = 30      # 官方 1-30 为 Thing


def is_thing(official_id: int) -> bool:
    return 1 <= official_id <= THING_MAX


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def _endpoints(seg):
    return (seg[0], seg[1]), (seg[2], seg[3])


def _pt_seg_dist(p, a, b) -> float:
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _touch(a, b, eps: float) -> bool:
    a0, a1 = _endpoints(a)
    b0, b1 = _endpoints(b)
    gap = min(
        math.hypot(a0[0] - b0[0], a0[1] - b0[1]),
        math.hypot(a0[0] - b1[0], a0[1] - b1[1]),
        math.hypot(a1[0] - b0[0], a1[1] - b0[1]),
        math.hypot(a1[0] - b1[0], a1[1] - b1[1]),
    )
    if gap <= eps:
        return True
    # T 形接头：端点落在对方线段上
    for p in (a0, a1):
        if _pt_seg_dist(p, b0, b1) <= eps:
            return True
    for p in (b0, b1):
        if _pt_seg_dist(p, a0, a1) <= eps:
            return True
    return False


def aggregate_instances(segments, official_ids, eps: float = 12.0) -> list[int]:
    """返回每个图元的 instanceId。

    segments     : [(x1,y1,x2,y2), ...] 像素坐标
    official_ids : 每个图元的官方类别 id（1-35）
    eps          : 连通阈值（像素）
    """
    n = len(segments)
    uf = UnionFind(n)

    # 按类别分桶，只在桶内判断连通
    buckets: dict[int, list[int]] = {}
    for i, oid in enumerate(official_ids):
        if is_thing(oid):
            buckets.setdefault(oid, []).append(i)

    for _, idxs in buckets.items():
        for ii in range(len(idxs)):
            for jj in range(ii + 1, len(idxs)):
                i, j = idxs[ii], idxs[jj]
                if _touch(segments[i], segments[j], eps):
                    uf.union(i, j)

    # 分配实例号：只给 Thing，从 0 开始，按连通分量首次出现顺序
    root2inst: dict[int, int] = {}
    next_id = 0
    out = []
    for i, oid in enumerate(official_ids):
        if not is_thing(oid):
            out.append(-1)
            continue
        r = uf.find(i)
        if r not in root2inst:
            root2inst[r] = next_id
            next_id += 1
        out.append(root2inst[r])
    return out


if __name__ == "__main__":
    # 造一个门：两条竖线 + 一条横线 + 一段弧（弧用折线近似）
    segs = [
        (0, 0, 0, 100),
        (60, 0, 60, 100),
        (0, 0, 60, 0),
        (60, 100, 0, 100),
        (300, 300, 320, 320),   # 孤立
    ]
    oids = [2, 2, 2, 2, 2]      # 官方 2 = double door (thing)
    inst = aggregate_instances(segs, oids, eps=5)
    print("实例号:", inst)
    assert inst[0] == inst[1] == inst[2] == inst[3], "门的四个图元应同实例"
    assert inst[4] != inst[0], "孤立图元应是独立实例"
    print("OK")
