"""骨架追踪矢量化 —— 比霍夫更精确。

霍夫是"拟合直线"，误差 ±1-2px；细线（2px 宽）偏 1px 就是 50% IoU。
骨架追踪沿真实像素走，端点就是像素坐标，精度高一个量级。

流程：
  1. alpha 掩码 -> 骨架化（1px 中心线）
  2. 找端点（邻居=1）与交叉点（邻居>=3）
  3. 从端点/交叉点出发，沿 8 邻域追踪像素链
  4. 每条链用 PCA 拟合线段，长度过短丢弃

用法：
    python3 src/vectorize2.py --png xxx.png
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def load_alpha(png_path: str):
    arr = np.array(Image.open(png_path).convert("RGBA"))
    return arr[:, :, 3] > 30, arr[:, :, :3]


def neighbors(skel: np.ndarray, y: int, x: int):
    h, w = skel.shape
    out = []
    for dy, dx in N8:
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w and skel[ny, nx]:
            out.append((ny, nx))
    return out


def trace(skel: np.ndarray):
    """把骨架拆成若干条像素链。返回 [[(y,x), ...], ...]"""
    sk = skel.copy()
    h, w = sk.shape
    # 计算每个前景像素的邻域度
    deg = np.zeros_like(sk, dtype=np.int8)
    ys, xs = np.nonzero(sk)
    for y, x in zip(ys, xs):
        deg[y, x] = len(neighbors(sk, y, x))

    # 关键点：端点(度1) 或 交叉点(度>=3)
    key = (deg == 1) | (deg >= 3)
    chains = []
    visited = np.zeros_like(sk, dtype=bool)

    def walk(start, first):
        """从 start 沿 first 方向走，直到遇到关键点或已访问。"""
        chain = [start, first]
        visited[first] = True
        prev, cur = start, first
        while True:
            if key[cur] and cur != first:
                break
            nxts = [n for n in neighbors(sk, *cur) if n != prev and not visited[n]]
            if not nxts:
                break
            if len(nxts) > 1:
                break
            prev, cur = cur, nxts[0]
            visited[cur] = True
            chain.append(cur)
        return chain

    for y, x in zip(*np.nonzero(key)):
        for nb in neighbors(sk, y, x):
            if not visited[nb]:
                chains.append(walk((y, x), nb))

    # 处理孤立环（没有关键点）
    for y, x in zip(*np.nonzero(sk)):
        if not visited[y, x]:
            chains.append(walk((y, x), (y, x)))
            visited[y, x] = True

    return chains


def rdp(points, eps=1.2):
    """Douglas-Peucker 折线简化，保留形状。"""
    if len(points) < 3:
        return points
    import numpy as np
    pts = np.array(points, dtype=np.float64)
    a, b = pts[0], pts[-1]
    ab = b - a
    den = np.linalg.norm(ab)
    if den < 1e-9:
        d = np.linalg.norm(pts - a, axis=1)
    else:
        d = np.abs(ab[0]*(pts[:,1]-a[1]) - ab[1]*(pts[:,0]-a[0])) / den
    idx = int(np.argmax(d))
    if d[idx] > eps:
        left = rdp(points[:idx + 1], eps)
        right = rdp(points[idx:], eps)
        return left[:-1] + right
    return [points[0], points[-1]]


def chain_to_segments(chain, eps=1.2, min_len=3.0):
    """骨架链 -> 多条折线段（保留曲线形状）。"""
    import math
    if len(chain) < 2:
        return []
    pts = [(x, y) for y, x in chain]          # (y,x) -> (x,y)
    simp = rdp(pts, eps)
    segs = []
    for i in range(len(simp) - 1):
        (x1, y1), (x2, y2) = simp[i], simp[i + 1]
        if math.hypot(x2 - x1, y2 - y1) >= min_len:
            segs.append((float(x1), float(y1), float(x2), float(y2)))
    return segs


def fit_segment(chain, min_len=8.0):
    """像素链 -> 线段（取首尾 + 长度过滤）。"""
    if len(chain) < 2:
        return None
    (y1, x1), (y2, x2) = chain[0], chain[-1]
    # 首尾太近但链很长（环），退化
    d = math.hypot(x2 - x1, y2 - y1)
    if d < min_len:
        return None
    # 用全部点做 PCA 校验线性度
    pts = np.array([(x, y) for y, x in chain], dtype=np.float32)
    mean = pts.mean(0)
    u, s, vt = np.linalg.svd(pts - mean, full_matrices=False)
    if len(s) > 1 and s[0] > 0:
        linearity = s[0] / (s[0] + s[1] + 1e-9)
    else:
        linearity = 1.0
    proj = (pts - mean) @ vt[0]
    p1 = mean + vt[0] * proj.min()
    p2 = mean + vt[0] * proj.max()
    return {"x1": float(p1[0]), "y1": float(p1[1]), "x2": float(p2[0]), "y2": float(p2[1]),
            "len": float(math.hypot(*(p2 - p1))), "linearity": float(linearity), "n": len(chain)}


def vectorize2(png_path: str, min_len: float = 8.0, keep_curved: bool = True):
    alpha, rgb = load_alpha(png_path)
    if not alpha.any():
        return []
    skel = skeletonize(alpha)
    chains = trace(skel)
    segs = []
    for ch in chains:
        for (x1, y1, x2, y2) in chain_to_segments(ch, eps=0.5, min_len=min_len):
            mx, my = int((x1 + x2) / 2), int((y1 + y2) / 2)
            h, w = alpha.shape
            col = tuple(int(v) for v in rgb[my, mx]) if (0 <= my < h and 0 <= mx < w and alpha[my, mx]) else (0, 0, 0)
            segs.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "rgb": col})
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", required=True)
    args = ap.parse_args()
    segs = vectorize2(args.png)
    print(f"骨架追踪线段: {len(segs)}")
    if segs:
        import math as _m
        ls = [_m.hypot(s["x2"]-s["x1"], s["y2"]-s["y1"]) for s in segs]
        print(f"长度: min={min(ls):.1f} max={max(ls):.1f} 中位={sorted(ls)[len(ls)//2]:.1f}")
        for s in segs[:5]:
            print({k: round(v, 1) if isinstance(v, float) else v for k, v in s.items()})


if __name__ == "__main__":
    main()
