"""L0 基线：图元分类（kNN）+ 实例聚合 + PQ 评估。

零深度学习、零 GPU 依赖，numpy 就能跑。
目的：把「解析 -> 特征 -> 分类 -> 聚合 -> 打分」整条链路跑通，
     官方数据一到，换 loader 即可。

用法：
    python3 src/l0.py                  # 用 data/synthetic
    python3 src/l0.py --k 5 --eps 3.0  # 调参
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import load_svg            # noqa: E402
from aggregate import aggregate           # noqa: E402
from pq import panoptic_quality           # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "synthetic"


def load_split(files):
    X, y_cat, y_inst, prims_all, anns = [], [], [], [], []
    for svg_path in files:
        ann_path = svg_path.with_suffix(".json")
        ann = json.loads(ann_path.read_text())
        prims = load_svg(str(svg_path))
        assert len(prims) == len(ann["primitives"]), f"{svg_path.name}: 图元数不一致"
        for p, a in zip(prims, ann["primitives"]):
            assert p.pid == a["id"]
            X.append(p.feature_vector())
            y_cat.append(a["category"])
            y_inst.append(a["instance"])
        prims_all.append(prims)
        anns.append(ann)
    return np.array(X), np.array(y_cat), np.array(y_inst), prims_all, anns


def knn_predict(Xtr, ytr, Xte, k=5):
    """最简单可用的分类器：欧氏距离 k 近邻多数投票。"""
    preds = []
    for x in Xte:
        d = np.linalg.norm(Xtr - x, axis=1)
        idx = np.argsort(d)[:k]
        vals, cnts = np.unique(ytr[idx], return_counts=True)
        preds.append(vals[np.argmax(cnts)])
    return np.array(preds)


def evaluate(files, k=5, eps=3.0, verbose=False):
    X, y_cat, y_inst, prims_all, anns = load_split(files)
    # 按图做留一：训练用其余图，测试当前图
    n_feat_total = len(X)
    results = []
    for i in range(len(files)):
        mask = np.ones(n_feat_total, bool)
        # 前 i 张图的图元数
        offsets = [0]
        for j in range(len(files)):
            offsets.append(offsets[-1] + len(anns[j]["primitives"]))
        lo, hi = offsets[i], offsets[i + 1]
        mask[lo:hi] = False
        preds = knn_predict(X[mask], y_cat[mask], X[lo:hi], k=k)

        prims = prims_all[i]
        # 预测实例
        pred_insts = aggregate(prims, preds, eps=eps)
        # 真值实例
        gt_map: dict[str, set] = {}
        cat_map: dict[str, str] = {}
        for p in anns[i]["primitives"]:
            gt_map.setdefault(p["instance"], set()).add(p["id"])
            cat_map[p["instance"]] = p["category"]
        gt_insts = [(cat_map[k], v) for k, v in gt_map.items()]

        r = panoptic_quality(pred_insts, gt_insts, kind="primitive")
        results.append(r)
        if verbose:
            print(f"  {Path(files[i]).name}: pq={r['pq']:.3f} tp={r['tp']} fp={r['fp']} fn={r['fn']}")

    agg = {key: float(np.mean([r[key] for r in results])) for key in results[0]}
    return agg, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--eps", type=float, default=3.0)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    files = sorted(DATA.glob("*.svg"))
    if not files:
        sys.exit("没有合成数据，先跑 python3 tools/make_synthetic.py")

    print(f"图纸数: {len(files)}   k={args.k}  eps={args.eps}")
    agg, _ = evaluate(files, k=args.k, eps=args.eps, verbose=args.verbose)
    print("\n=== L0 结果（按图留一交叉验证）===")
    print(f"  PQ  = {agg['pq']:.4f}")
    print(f"  SQ  = {agg['sq']:.4f}")
    print(f"  RQ  = {agg['rq']:.4f}")
    print(f"  TP={agg['tp']:.1f}  FP={agg['fp']:.1f}  FN={agg['fn']:.1f}")


if __name__ == "__main__":
    main()
