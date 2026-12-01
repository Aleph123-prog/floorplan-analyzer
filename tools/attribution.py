"""逐组归因（修正版，2026-11-13）。

GPT 指出的三个问题已修：
  1. 用 intersection/GT_area（召回）而不是 intersection/union
  2. 只统计 Stuff（class 30-34），因为推理是 --stuff-only
  3. 脚本可复跑，输出与报告一致

用法：
    python3 tools/attribution.py --n 15
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from json_pq_eval import evaluate, load_json, _segments   # noqa: E402
from vectorize2 import vectorize2                          # noqa: E402
from line_match import rasterize_segments, gt_distance_field, is_positive  # noqa: E402


STUFF_MIN = 30   # 提交编号 30-34 是 Stuff


def best_group_iou(gmask, groups, cls, inst):
    """同一 (cls, inst) 或同 cls 的组里找最高 IoU。"""
    best = 0.0
    for pk, pm in groups.items():
        if pk[0] != cls:
            continue
        i = (gmask & pm).sum(); u = (gmask | pm).sum()
        if u:
            best = max(best, i / u)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "Desktop" / "datasets" / "test_final"))
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--out", default=str(ROOT / "attribution_stuff.json"))
    args = ap.parse_args()

    base = Path(args.data)
    files = sorted(base.glob("*.png"))
    rng = random.Random(args.seed)
    sample = rng.sample(files, min(args.n, len(files)))

    reasons = Counter()
    rows = []
    n_stuff = 0

    for png in sample:
        svg = png.with_suffix(".svg")
        if not svg.exists():
            continue
        subprocess.run([sys.executable, str(ROOT / "tools" / "svg2json.py"),
                        "--svg", str(svg), "--out", "/tmp/_att_gt.json"], capture_output=True)
        gt = load_json("/tmp/_att_gt.json")
        gs, _ = _segments(gt, (100, 100), 1000)
        if not gs:
            continue

        cands = vectorize2(str(png), min_len=3.0)
        cand_mask = rasterize_segments(cands, 1000, 1)

        subprocess.run([sys.executable, str(ROOT / "src" / "infer_line.py"),
                        "--png", str(png), "--out", "/tmp/_att_pred.json",
                        "--threshold", str(args.threshold), "--stuff-only"],
                       capture_output=True)
        try:
            pred = load_json("/tmp/_att_pred.json")
            ps, _ = _segments(pred, (100, 100), 1000)
        except Exception:
            ps = {}

        for key, gmask in gs.items():
            cls, inst = key
            # 只统计 Stuff（提交编号 30-34）
            if cls < STUFF_MIN:
                continue
            n_stuff += 1
            garea = int(gmask.sum())
            # 修正：用召回 = 交集 / GT 面积
            cov = (gmask & cand_mask).sum() / max(1, garea)
            # 实际输出最佳 IoU（同类别）
            pred_iou = best_group_iou(gmask, ps, cls, inst)

            if pred_iou > 0.5:
                reason = "OK"
            elif cov < 0.1:
                reason = "A_候选未覆盖"
            elif cov > 0.5:
                reason = "B_筛选/分类后丢失"
            else:
                reason = "C_几何不够"
            reasons[reason] += 1
            rows.append({"png": png.name, "cls": cls, "inst": inst, "area": garea,
                         "coverage": round(cov, 3), "pred_iou": round(pred_iou, 3),
                         "reason": reason})

    print(f"\n=== Stuff 组逐组归因（{n_stuff} 组，来自 {len(sample)} 张图）===")
    for r in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"  {r[0]:20s} {r[1]:3d} 组")

    if rows:
        covs = [r["coverage"] for r in rows]
        print(f"\n候选覆盖率: 平均 {np.mean(covs):.1%}, 中位 {np.median(covs):.1%}")
        print(f"覆盖率 >0.5 的组: {sum(1 for c in covs if c > 0.5)}/{len(covs)}")

        print("\n=== 明细 ===")
        for r in rows:
            print(f"  {r['png']:12s} cls={r['cls']:2d} area={r['area']:6d} "
                  f"cov={r['coverage']:.3f} pred_iou={r['pred_iou']:.3f} {r['reason']}")

    Path(args.out).write_text(
        json.dumps({"reasons": dict(reasons), "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\n明细 -> {args.out}")


if __name__ == "__main__":
    main()
