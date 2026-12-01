"""参数搜索：k（kNN 邻居数）× eps（聚合阈值）网格搜索。

为什么需要它：真实图纸的坐标尺度差异很大（一张图 1000 单位，另一张 50000 单位），
写死的 `eps=3.0` 在真实数据上一定失效。所以这里支持**相对阈值**：

    eps_abs = ratio × 图纸对角线

这样阈值随图纸尺度自适应，换数据不用重调。

用法：
    python3 src/search.py                      # 合成数据
    python3 src/search.py --dir data/official  # 官方数据
    python3 src/search.py --relative           # 用相对阈值（推荐）
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import load_svg            # noqa: E402
from aggregate import aggregate           # noqa: E402
from pq import panoptic_quality           # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def load_all(files):
    """一次加载全部图：特征、类别、真值实例、图元、图尺度。"""
    data = []
    for svg in files:
        ann = json.loads(svg.with_suffix(".json").read_text())
        prims = load_svg(str(svg))
        X = np.stack([p.feature_vector() for p in prims])
        y = [p["category"] for p in ann["primitives"]]
        gt: dict[str, set] = {}
        gt_cat: dict[str, str] = {}
        for p in ann["primitives"]:
            gt.setdefault(p["instance"], set()).add(p["id"])
            gt_cat[p["instance"]] = p["category"]
        gt_insts = [(gt_cat[k], v) for k, v in gt.items()]
        all_pts = np.vstack([p.points for p in prims])
        diag = float(np.linalg.norm(np.ptp(all_pts, axis=0))) or 1.0
        data.append({"prims": prims, "X": X, "y": np.array(y), "gt": gt_insts, "diag": diag, "name": svg.name})
    return data


def knn(Xtr, ytr, x, k):
    d = np.linalg.norm(Xtr - x, axis=1)
    idx = np.argsort(d)[:k]
    vals, cnts = np.unique(ytr[idx], return_counts=True)
    return vals[np.argmax(cnts)]


def evaluate(data, k: int, eps_abs: float):
    pqs = []
    for i, cur in enumerate(data):
        mask = np.ones(sum(len(d["X"]) for d in data), bool)
        # 用其余图训练
        offs = 0
        for j, d in enumerate(data):
            n = len(d["X"])
            if j != i:
                pass
            offs += n
        # 简化：逐图拼训练集
        Xtr = np.vstack([d["X"] for j, d in enumerate(data) if j != i])
        ytr = np.concatenate([d["y"] for j, d in enumerate(data) if j != i])
        preds = [knn(Xtr, ytr, x, k) for x in cur["X"]]
        insts = aggregate(cur["prims"], preds, eps=eps_abs)
        r = panoptic_quality(insts, cur["gt"], kind="primitive")
        pqs.append(r["pq"])
    return float(np.mean(pqs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "data" / "synthetic"))
    ap.add_argument("--k", default="1,3,5,7,9")
    ap.add_argument("--eps", default="1,2,3,5,8,12")
    ap.add_argument("--relative", action="store_true", help="eps 按图纸对角线百分比解释")
    ap.add_argument("--out", default=str(ROOT / "results" / "search.csv"))
    args = ap.parse_args()

    files = sorted(Path(args.dir).glob("*.svg"))
    if not files:
        sys.exit(f"没有 SVG：{args.dir}")
    data = load_all(files)
    print(f"图纸 {len(files)} 张，图元 {sum(len(d['X']) for d in data)} 个")

    ks = [int(x) for x in args.k.split(",")]
    eps_vals = [float(x) for x in args.eps.split(",")]

    rows, best = [], (-1, None, None)
    for k in ks:
        for e in eps_vals:
            # 相对阈值：每张图按自身对角线换算
            if args.relative:
                pq = 0.0
                for i, cur in enumerate(data):
                    Xtr = np.vstack([d["X"] for j, d in enumerate(data) if j != i])
                    ytr = np.concatenate([d["y"] for j, d in enumerate(data) if j != i])
                    preds = [knn(Xtr, ytr, x, k) for x in cur["X"]]
                    insts = aggregate(cur["prims"], preds, eps=e / 100.0 * cur["diag"])
                    pq += panoptic_quality(insts, cur["gt"], kind="primitive")["pq"]
                pq /= len(data)
            else:
                pq = evaluate(data, k, e)
            rows.append({"k": k, "eps": e, "pq": round(pq, 4)})
            if pq > best[0]:
                best = (pq, k, e)
            print(f"  k={k:2d} eps={e:6.1f} -> PQ={pq:.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["k", "eps", "pq"])
        w.writeheader()
        w.writerows(rows)

    print(f"\n最佳：k={best[1]}, eps={best[2]} -> PQ={best[0]:.4f}")
    print("明细 ->", out)


if __name__ == "__main__":
    main()
