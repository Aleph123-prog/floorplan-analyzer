"""Panoptic Quality (PQ) 计算 —— 图纸智析赛题核心指标。

赛题校赛用 PQ 评价「CAD 图元语义 + 实例解析」质量。
PQ = (1/|TP| + 0.5|FP| + 0.5|FN|) * Σ IoU(TP)

两种输入形态都支持：
  1) 栅格掩码版（平台若给 PNG/渲染图）  -> iou_mask
  2) 图元集合版（平台若给矢量图元 ID）   -> iou_primitive_set

用法：
    from pq import panoptic_quality
    res = panoptic_quality(preds, gts, kind="mask")
    print(res["pq"], res["sq"], res["rq"])
"""
from __future__ import annotations

import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
    _HAS_SCIPY = True
except ImportError:  # 没有 scipy 时退化为贪心匹配
    _HAS_SCIPY = False


def iou_mask(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union else 0.0


def iou_primitive_set(a: set, b: set) -> float:
    """图元集合的 Jaccard 相似度。近似实例级的「图元覆盖」重合度。"""
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _greedy_match(sim: np.ndarray, thr: float):
    """scipy 不可用时的贪心匹配（按相似度降序）。"""
    pairs = []
    used_r, used_c = set(), set()
    order = np.dstack(np.unravel_index(np.argsort(-sim.ravel()), sim.shape))[0]
    for r, c in order:
        if sim[r, c] <= thr:
            break
        if r in used_r or c in used_c:
            continue
        used_r.add(r)
        used_c.add(c)
        pairs.append((r, c, float(sim[r, c])))
    return pairs


def _match(sim: np.ndarray, thr: float):
    """返回 (row, col, iou) 列表，只保留 iou > thr 的匹配。"""
    if sim.size == 0:
        return []
    if _HAS_SCIPY:
        rows, cols = linear_sum_assignment(-sim)
        return [(int(r), int(c), float(sim[r, c])) for r, c in zip(rows, cols) if sim[r, c] > thr]
    return _greedy_match(sim, thr)


def panoptic_quality(preds, gts, kind: str = "mask", iou_thr: float = 0.5) -> dict:
    """preds / gts : list[tuple[category, region]]

    category : 任意可哈希（字符串或整数）
    region   : kind=="mask" -> np.bool_ 数组；kind=="primitive" -> set[int]
    """
    if kind == "mask":
        iou_fn = iou_mask
    elif kind == "primitive":
        iou_fn = iou_primitive_set
    else:
        raise ValueError(f"kind 必须是 'mask' 或 'primitive'，收到 {kind!r}")

    cats = sorted({c for c, _ in preds} | {c for c, _ in gts}, key=str)

    n_tp = 0
    sum_iou = 0.0
    n_pred = len(preds)
    n_gt = len(gts)

    for cat in cats:
        p = [r for c, r in preds if c == cat]
        g = [r for c, r in gts if c == cat]
        if not p or not g:
            continue
        sim = np.zeros((len(p), len(g)), dtype=np.float64)
        for i, pi in enumerate(p):
            for j, gj in enumerate(g):
                sim[i, j] = iou_fn(pi, gj)
        for _, _, v in _match(sim, iou_thr):
            n_tp += 1
            sum_iou += v

    n_fp = n_pred - n_tp
    n_fn = n_gt - n_tp
    denom = n_tp + 0.5 * n_fp + 0.5 * n_fn
    pq = sum_iou / denom if denom else 0.0
    sq = sum_iou / n_tp if n_tp else 0.0
    rq = n_tp / (n_tp + 0.5 * n_fp + 0.5 * n_fn) if denom else 0.0

    return {
        "pq": pq,
        "sq": sq,
        "rq": rq,
        "tp": n_tp,
        "fp": n_fp,
        "fn": n_fn,
        "n_pred": n_pred,
        "n_gt": n_gt,
    }


if __name__ == "__main__":
    # 自测：完全正确、全错、部分正确三种情形
    a = np.zeros((10, 10), bool); a[:5, :5] = True
    b = np.zeros((10, 10), bool); b[5:, 5:] = True
    c = np.zeros((10, 10), bool); c[:5, :5] = True

    print("全对  ->", panoptic_quality([("wall", a)], [("wall", a)]))
    print("全错  ->", panoptic_quality([("wall", b)], [("wall", a)]))
    print("半对  ->", panoptic_quality([("wall", c), ("door", b)], [("wall", a)]))

    print("图元版全对 ->", panoptic_quality([("door", {1, 2, 3})], [("door", {1, 2, 3})], kind="primitive"))
    print("图元版错类 ->", panoptic_quality([("door", {1, 2, 3})], [("window", {1, 2, 3})], kind="primitive"))
