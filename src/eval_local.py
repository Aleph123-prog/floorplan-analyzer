"""本地评测器：矢量化 PQ（固定栅格化口径）。

口径（写进报告用）：
  - 画布 1000×1000，线宽 2px，抗锯齿关闭
  - 每个实例画成一张二值 mask
  - 同类实例 IoU > 0.5 视为匹配（一对一，贪心取最大）
  - PQ = sum(IoU of TP) / (|TP| + 0.5|FP| + 0.5|FN)

真值来自 SVG（semantic-id / instance-id），预测来自 infer.py 输出的 JSON。
Stuff（instance-id = -1）没有实例，按「同类所有图元合并成一个区域」处理。

用法：
    python3 src/eval_local.py --gt-svg x.svg --pred results/x.json
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from id_map import to_submission_id

SIZE = 1000
THICK = 2


def rasterize(segments: list[tuple[float, float, float, float]]) -> np.ndarray:
    """把一组线段画成 1000x1000 的二值 mask（线宽 THICK）。"""
    from PIL import Image, ImageDraw
    im = Image.new("L", (SIZE, SIZE), 0)
    d = ImageDraw.Draw(im)
    for x1, y1, x2, y2 in segments:
        d.line([(x1, y1), (x2, y2)], fill=255, width=THICK)
    return np.array(im) > 0


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union else 0.0


def read_gt_svg(svg_path: Path, coord="norm"):
    """返回 {(sem_id, inst_id): [segments]}，坐标为 0-1000 像素。"""
    t = svg_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', t)
    vw = float(m.group(1)) if m else 100.0
    vh = float(m.group(2)) if m else 100.0

    groups: dict[tuple[int, int], list] = {}
    for mm in re.finditer(r"<path([^>]*?)/>", t):
        a = mm.group(1)
        ms = re.search(r'semantic-id="(-?\d+)"', a)
        md = re.search(r'\sd="([^"]+)"', a)
        if not ms or not md:
            continue
        mi = re.search(r'instance-id="(-?\d+)"', a)
        inst = int(mi.group(1)) if mi else -1
        sid = int(ms.group(1))
        nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", md.group(1))]
        if len(nums) < 4:
            continue
        x1, y1 = nums[0] / vw * SIZE, nums[1] / vh * SIZE
        x2, y2 = nums[-2] / vw * SIZE, nums[-1] / vh * SIZE
        try:
            sid_off = to_submission_id(sid)      # 数据侧 id -> 官方 0-34
        except KeyError:
            sid_off = 35
        key = (sid_off, inst if inst >= 0 else -1)
        groups.setdefault(key, []).append((x1, y1, x2, y2))
    return groups


def read_pred_json(path: Path):
    d = json.loads(path.read_text(encoding="utf-8"))
    groups: dict[tuple[int, int], list] = {}
    for i in range(len(d["commands"])):
        # semanticIds 是官方 -1 后的值；还原成数据侧比较用同一空间
        sem = d["semanticIds"][i]
        inst = d["instanceIds"][i]
        pts = d["args"][i]
        x1, y1, x2, y2 = pts[0], pts[1], pts[4], pts[5]
        groups.setdefault((sem, inst if inst >= 0 else -1), []).append((x1, y1, x2, y2))
    return groups


def pq_from_groups(gt: dict, pred: dict, thr=0.5):
    gt_masks = {k: rasterize(v) for k, v in gt.items()}
    pr_masks = {k: rasterize(v) for k, v in pred.items()}

    cats = {k[0] for k in gt} | {k[0] for k in pred}
    tp = fp = fn = 0
    sum_iou = 0.0

    for c in cats:
        g = [(k, m) for k, m in gt_masks.items() if k[0] == c]
        p = [(k, m) for k, m in pr_masks.items() if k[0] == c]
        used_g, used_p = set(), set()
        # 贪心：按 IoU 从大到小匹配
        pairs = []
        for gi, (gk, gm) in enumerate(g):
            for pi, (pk, pm) in enumerate(p):
                v = iou(gm, pm)
                if v > thr:
                    pairs.append((v, gi, pi))
        pairs.sort(reverse=True)
        for v, gi, pi in pairs:
            if gi in used_g or pi in used_p:
                continue
            used_g.add(gi)
            used_p.add(pi)
            tp += 1
            sum_iou += v
        fn += len(g) - len(used_g)
        fp += len(p) - len(used_p)

    denom = tp + 0.5 * fp + 0.5 * fn
    return {
        "pq": sum_iou / denom if denom else 0.0,
        "sq": sum_iou / tp if tp else 0.0,
        "rq": tp / denom if denom else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt-svg", required=True)
    ap.add_argument("--pred", required=True)
    args = ap.parse_args()

    gt = read_gt_svg(Path(args.gt_svg))
    pred = read_pred_json(Path(args.pred))
    r = pq_from_groups(gt, pred)
    print(f"真值组 {len(gt)}  预测组 {len(pred)}")
    print(f"PQ={r['pq']:.4f}  SQ={r['sq']:.4f}  RQ={r['rq']:.4f}  "
          f"TP={r['tp']} FP={r['fp']} FN={r['fn']}")


if __name__ == "__main__":
    main()
