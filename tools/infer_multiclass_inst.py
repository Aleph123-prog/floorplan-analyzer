"""多类 + 实例聚合推理（Thing 需要 instanceId）。

流程：
1. 候选线矢量化
2. 多类分类器给每条线一个类
3. 同类的线 → 空间聚类（连通域 / DBSCAN）
4. 每个 cluster = 一个实例，分配 instanceId
5. 输出 submission JSON

用法：
    python3 tools/infer_multiclass_inst.py --dir <png目录> --outdir results_multi
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))

RES = 1000
THING_MAX = 30  # 0-29 是 Thing，需要 instanceId


def cluster_lines(segs, eps=60.0, min_samples=1):
    """对线段做 DBSCAN 聚类（按端点距离）。"""
    from sklearn.cluster import DBSCAN
    if len(segs) <= 1:
        return [list(range(len(segs)))] if segs else []
    # 用中点 + 端点特征
    pts = []
    for s in segs:
        mx = (s["x1"] + s["x2"]) / 2
        my = (s["y1"] + s["y2"]) / 2
        pts.append([s["x1"], s["y1"], s["x2"], s["y2"], mx, my])
    pts = np.array(pts)
    # 4 维：端点 + 中点
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(pts[:, :4])
    labels = db.labels_
    clusters = {}
    for i, lb in enumerate(labels):
        clusters.setdefault(lb, []).append(i)
    return list(clusters.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--model", default=str(ROOT/"models"/"multiclass.pkl"))
    ap.add_argument("--conf-thr", type=float, default=0.5)
    ap.add_argument("--clusters-eps", type=float, default=60.0)
    args = ap.parse_args()

    from json_pq_eval import load_json
    from vectorize2 import vectorize2
    from infer_line import featurize, merge_collinear
    from vectorize import parallel_feature
    from PIL import Image

    with open(args.model, "rb") as f:
        obj = pickle.load(f)
    clf = obj["clf"]; classes = obj["classes"]
    print(f"模型 {len(classes)} 类", flush=True)

    src = Path(args.dir)
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    pngs = sorted(src.glob("*.png"))
    print(f"{len(pngs)} 张", flush=True)

    for i, png in enumerate(pngs, 1):
        cands = vectorize2(str(png), min_len=3.0)
        if not cands:
            (out/f"{png.stem}.json").write_text(
                '{"commands":[],"args":[],"semanticIds":[],"instanceIds":[]}',
                encoding="utf-8")
            continue
        im = Image.open(png)
        a = np.array(im)[:, :, 3] if im.mode == "RGBA" else np.array(im.convert("L"))
        a = np.array(Image.fromarray(a).resize((RES, RES), Image.BILINEAR), dtype=np.float32) / 255.0
        feats, keep = [], []
        for c in cands:
            par = parallel_feature(a*255, {"x1": c["x1"], "y1": c["y1"],
                                            "x2": c["x2"], "y2": c["y2"]}) or 0.0
            feats.append(featurize(c["x1"], c["y1"], c["x2"], c["y2"],
                                   c.get("rgb", (0,0,0)), parallel=float(par)))
            keep.append(c)
        X = np.array(feats, dtype=np.float32)
        proba = clf.predict_proba(X)
        best = proba.argmax(axis=1)
        maxp = proba.max(axis=1)

        # 按类分组
        by_class = {}
        for idx, (bi, mp) in enumerate(zip(best, maxp)):
            if mp < args.conf_thr:
                continue
            cid = int(classes[bi])
            if cid >= 35:
                continue
            by_class.setdefault(cid, []).append(idx)

        pred = {"commands": [], "args": [], "semanticIds": [], "instanceIds": []}
        for cid, idxs in by_class.items():
            segs = [dict(keep[j]) for j in idxs]
            segs = merge_collinear(segs, angle_tol=2.0, dist_tol=3.0)
            segs = [s for s in segs if np.hypot(s["x2"]-s["x1"], s["y2"]-s["y1"]) >= 50.0]
            if not segs:
                continue
            if cid < THING_MAX:
                # Thing：聚类
                clusters = cluster_lines(segs, eps=args.clusters_eps)
                for inst_id, cl in enumerate(clusters):
                    for j in cl:
                        s = segs[j]
                        pred["commands"].append(0)
                        pred["args"].append([s["x1"]/10, s["y1"]/10, s["x1"]/10, s["y1"]/10,
                                             s["x2"]/10, s["y2"]/10, s["x2"]/10, s["y2"]/10])
                        pred["semanticIds"].append(cid)
                        pred["instanceIds"].append(inst_id)
            else:
                # Stuff：instanceId = -1
                for s in segs:
                    pred["commands"].append(0)
                    pred["args"].append([s["x1"]/10, s["y1"]/10, s["x1"]/10, s["y1"]/10,
                                         s["x2"]/10, s["y2"]/10, s["x2"]/10, s["y2"]/10])
                    pred["semanticIds"].append(cid)
                    pred["instanceIds"].append(-1)

        (out/f"{png.stem}.json").write_text(
            __import__("json").dumps(pred, ensure_ascii=False), encoding="utf-8")
        if i % 25 == 0:
            print(f"  {i}/{len(pngs)}", flush=True)

    print(f"完成 -> {out}")


if __name__ == "__main__":
    main()
