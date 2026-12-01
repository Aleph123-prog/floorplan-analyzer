"""用「实例 bbox ↔ detection bbox」的 IoU 反查 semantic-id → 类别映射。

为什么不用图元中点：墙/幕墙是贯穿全图的长线段，中点会落进旁边门的框里。
改用实例级匹配：同一 instance-id 的图元先聚成一个实例，算它的 bbox，
再和 FloorPlanCAD 公开标注的 detection bbox 做 IoU —— 实例对实例，稳定得多。

用法：
    python3 tools/verify_classes.py --split test_final --samples /tmp/fpc_samples.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "datasets"


def parse_svg_primitives(svg_path: Path):
    """返回 [(semantic_id, instance_id, (x1,y1,x2,y2)), ...]，坐标按 viewBox 归一化到 0-1。"""
    t = svg_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', t)
    vw = float(m.group(1)) if m else 100.0
    vh = float(m.group(2)) if m else 100.0

    prims = []
    for mm in re.finditer(r"<path([^>]*?)/>", t):
        a = mm.group(1)
        ms = re.search(r'semantic-id="(-?\d+)"', a)
        if not ms:
            continue
        mi = re.search(r'instance-id="(-?\d+)"', a)
        inst = int(mi.group(1)) if mi else -1
        md = re.search(r'\sd="([^"]+)"', a)
        if not md:
            continue
        d = md.group(1)
        # 取 d 里所有坐标对（控制点也算，bbox 略偏大但比首尾准得多）
        nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", d)]
        if len(nums) < 4:
            continue
        xs = nums[0::2]
        ys = nums[1::2]
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
        prims.append((int(ms.group(1)), inst,
                      (x1 / vw, y1 / vh, x2 / vw, y2 / vh)))
    return prims


def bbox_of(group):
    xs = [v for p in group for v in (p[2][0], p[2][2])]
    ys = [v for p in group for v in (p[2][1], p[2][3])]
    return min(xs), min(ys), max(xs), max(ys)


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx, by, bw, bh = b
    bx1, by1, bx2, by2 = bx, by, bx + bw, by + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    area_b = bw * bh
    return inter / (area_a + area_b - inter + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--split", default="test_final")
    ap.add_argument("--samples", default="/tmp/fpc_samples.json")
    ap.add_argument("--min-iou", type=float, default=0.3)
    args = ap.parse_args()

    split_dir = Path(args.data) / args.split
    rows = list(csv.DictReader(open(split_dir / "manifest.csv")))
    stem2dest = {r["stem"]: r["dest_stem"] for r in rows}

    pub = json.load(open(args.samples))
    by_stem = {}
    for x in pub["samples"]:
        stem = os.path.basename(x["filepath"]).replace(".png", "")
        by_stem[stem] = [(d["label"], d["bounding_box"]) for d in x["ground_truth"]["detections"]]

    # 每个 semantic-id 出现的实例里，匹配到的 label 分布
    sid_label = collections.defaultdict(collections.Counter)
    n_files = 0

    for stem, dest in stem2dest.items():
        if stem not in by_stem:
            continue
        svg = split_dir / (dest + ".svg")
        if not svg.exists():
            continue
        prims = parse_svg_primitives(svg)
        if not prims:
            continue
        n_files += 1

        # 按 (semantic_id, instance_id) 分组，instance>=0 才算实例
        groups = collections.defaultdict(list)
        for sid, inst, seg in prims:
            if inst >= 0:
                groups[(sid, inst)].append((sid, inst, seg))

        for (sid, inst), grp in groups.items():
            box = bbox_of(grp)
            area_a = max(1e-9, (box[2] - box[0]) * (box[3] - box[1]))
            best_iou, best_label = 0.0, None
            for label, bb in by_stem[stem]:
                area_b = max(1e-9, bb[2] * bb[3])
                ratio = area_a / area_b
                # 面积量级差太多就不可能是同一对象（排除 wall/parking 这类大框）
                if ratio < 0.2 or ratio > 5.0:
                    continue
                v = iou(box, bb)
                if v > best_iou:
                    best_iou, best_label = v, label
            if best_label and best_iou >= args.min_iou:
                sid_label[sid][best_label] += 1

    print(f"参与匹配的文件: {n_files}")
    print(f"\n{'id':>4} {'样本':>6}  最高匹配类别（IoU≥{args.min_iou}）")
    print("-" * 72)
    for sid in sorted(sid_label):
        c = sid_label[sid]
        tot = sum(c.values())
        top = c.most_common(3)
        conf = top[0][1] / tot if tot else 0
        print(f"{sid:>4} {tot:>6}  {top}  conf={conf:.0%}")


if __name__ == "__main__":
    main()
