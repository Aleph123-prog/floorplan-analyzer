"""错误分析：找出哪些实例聚错了、为什么。

输出：
  results/errors.csv     每条失败案例
  results/errors.md      报告可直接用的错误表

用法：
    python3 src/analyze_errors.py --k 5 --eps 1.0
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loader import load_page           # noqa: E402
from aggregate import aggregate         # noqa: E402
from pq import iou_primitive_set        # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def knn(Xtr, ytr, x, k):
    d = np.linalg.norm(Xtr - x, axis=1)
    idx = np.argsort(d)[:k]
    vals, cnts = np.unique(ytr[idx], return_counts=True)
    return vals[np.argmax(cnts)]


def analyze(files, k: int, eps: float):
    pages = [load_page(f) for f in files]
    rows = []
    for i, cur in enumerate(pages):
        Xtr = np.vstack([p.X for j, p in enumerate(pages) if j != i])
        ytr = np.concatenate([np.array(p.gt_labels) for j, p in enumerate(pages) if j != i])
        preds = [knn(Xtr, ytr, x, k) for x in cur.X]
        pred_insts = aggregate(cur.prims, preds, eps=eps)

        for cat, gt_pids in cur.gt_instances:
            best, best_i = 0.0, -1
            for j, (pcat, ppids) in enumerate(pred_insts):
                if pcat != cat:
                    continue
                v = iou_primitive_set(gt_pids, ppids)
                if v > best:
                    best, best_i = v, j
            if best <= 0.5:
                reason = "漏检/欠聚合" if best_i < 0 else "聚合不全"
                rows.append({
                    "image": cur.path.name, "type": "FN", "category": cat,
                    "gt_n": len(gt_pids), "iou": round(best, 3), "reason": reason,
                })
        for pcat, ppids in pred_insts:
            best = 0.0
            for cat, gt_pids in cur.gt_instances:
                if cat != pcat:
                    continue
                best = max(best, iou_primitive_set(gt_pids, ppids))
            if best <= 0.5:
                rows.append({
                    "image": cur.path.name, "type": "FP", "category": pcat,
                    "gt_n": len(ppids), "iou": round(best, 3), "reason": "误报/过度聚合",
                })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data" / "synthetic"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--eps", type=float, default=1.0)
    args = ap.parse_args()

    files = sorted(Path(args.dir).glob("*.svg"))
    if not files:
        sys.exit(f"没有 SVG：{args.dir}")

    rows = analyze(files, args.k, args.eps)
    out_csv = ROOT / "results" / "errors.csv"
    out_md = ROOT / "results" / "errors.md"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "type", "category", "gt_n", "iou", "reason"])
        w.writeheader()
        w.writerows(rows)

    lines = ["| 图纸 | 类型 | 类别 | 图元数 | IoU | 可能原因 |", "|---|---|---|---|---|---|"]
    for r in rows[:30]:
        lines.append(f"| {r['image']} | {r['type']} | {r['category']} | {r['gt_n']} | {r['iou']} | {r['reason']} |")
    out_md.write_text("\n".join(lines) + "\n")

    print(f"失败案例 {len(rows)} 条（共 {len(files)} 张图）")
    print("->", out_csv)
    print("->", out_md)
    for r in rows[:10]:
        print(f"  {r['image']} {r['type']} {r['category']} iou={r['iou']} {r['reason']}")


if __name__ == "__main__":
    main()
