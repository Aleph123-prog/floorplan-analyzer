"""批量评测：跑多张图，汇总 PQ/SQ/RQ。

用法：
    python3 src/batch_eval.py --limit 30
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_local import read_gt_svg, read_pred_json, pq_from_groups   # noqa: E402
from infer_seg import load_unet, infer_one                          # noqa: E402
import torch                                                         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "Desktop" / "datasets" / "test_final"))
    ap.add_argument("--model", default=str(Path(__file__).resolve().parent.parent / "models" / "unet_seg.pt"))
    ap.add_argument("--limit", type=int, default=30)
    args = ap.parse_args()

    d = Path(args.data)
    svgs = sorted(d.glob("*.svg"))[: args.limit]
    if not svgs:
        sys.exit(f"没有 SVG: {d}")

    dev = torch.device("cpu")
    model = load_unet(Path(args.model), dev)

    results = []
    for i, svg in enumerate(svgs):
        png = svg.with_suffix(".png")
        if not png.exists():
            continue
        pred = infer_one(png, model, dev)
        # 转成 read_pred_json 的结构
        groups = {}
        for j in range(len(pred["commands"])):
            sem = pred["semanticIds"][j]
            inst = pred["instanceIds"][j]
            pts = pred["args"][j]
            groups.setdefault((sem, inst if inst >= 0 else -1), []).append(
                (pts[0], pts[1], pts[4], pts[5]))
        gt = read_gt_svg(svg)
        r = pq_from_groups(gt, groups)
        results.append(r)
        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{len(svgs)}  pq={r['pq']:.3f}")

    if not results:
        print("没有结果")
        return
    print("\n=== 汇总 ===")
    for k in ("pq", "sq", "rq"):
        vals = [r[k] for r in results]
        print(f"  {k.upper()}  平均 {np.mean(vals):.4f}  中位 {np.median(vals):.4f}  最大 {max(vals):.4f}")
    print(f"  非零 PQ 的图: {sum(1 for r in results if r['pq'] > 0)}/{len(results)}")


if __name__ == "__main__":
    main()
