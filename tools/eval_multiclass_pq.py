"""多类推理 + PQ 验证。

用法：
    python3 tools/eval_multiclass_pq.py --n 25 --seed 99999
"""
from __future__ import annotations

import argparse
import pickle
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))

RES = 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=99999)
    ap.add_argument("--model", default=str(ROOT/"models"/"multiclass.pkl"))
    ap.add_argument("--conf-thr", type=float, default=0.5)
    args = ap.parse_args()

    from json_pq_eval import load_json, evaluate
    from vectorize2 import vectorize2
    from infer_line import featurize, merge_collinear, infer_one, load_models
    from vectorize import parallel_feature
    from PIL import Image

    # 加载多类分类器
    with open(args.model, "rb") as f:
        obj = pickle.load(f)
    clf = obj["clf"]
    print(f"加载多类模型，{len(obj['classes'])} 类")

    # 对照组：v5
    clf5, sem5, _ = load_models(direct_wall=True)

    test = Path.home()/"Desktop/16-视觉分割/datasets/test_final"
    pngs = sorted(test.glob("*.png"))
    rng = random.Random(args.seed)
    sample = rng.sample(pngs, args.n)
    print(f"样本 {len(sample)} 张", flush=True)

    def multi_pred(png):
        cands = vectorize2(str(png), min_len=3.0)
        if not cands:
            return {"commands": [], "args": [], "semanticIds": [], "instanceIds": []}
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
        classes = obj["classes"]
        pred = {"commands": [], "args": [], "semanticIds": [], "instanceIds": []}
        # 每条线取最高概率类
        best = proba.argmax(axis=1)
        maxp = proba.max(axis=1)
        segs_by_class = {}
        for i, (bi, mp) in enumerate(zip(best, maxp)):
            if mp < args.conf_thr:
                continue
            cid = classes[bi]  # submission ID 0-34
            if cid >= 35:
                continue
            segs_by_class.setdefault(cid, []).append(dict(keep[i]))
        for cid, segs in segs_by_class.items():
            segs = merge_collinear(segs, angle_tol=2.0, dist_tol=3.0)
            segs = [s for s in segs if np.hypot(s["x2"]-s["x1"], s["y2"]-s["y1"]) >= 50.0]
            for s in segs:
                pred["commands"].append(0)
                pred["args"].append([s["x1"]/10, s["y1"]/10, s["x1"]/10, s["y1"]/10,
                                     s["x2"]/10, s["y2"]/10, s["x2"]/10, s["y2"]/10])
                pred["semanticIds"].append(cid)
                # instanceId：Thing（0-29）需要实例 ID，这里简单给 -1 会被跳过
                pred["instanceIds"].append(-1)
        return pred

    agg = {"v5": [0,0,0,0.0], "multi": [0,0,0,0.0]}
    for i, png in enumerate(sample, 1):
        tmp = f"/tmp/_mcgt_{png.stem}.json"
        subprocess.run([sys.executable, str(ROOT/"tools"/"svg2json.py"),
                        "--svg", str(png.with_suffix(".svg")), "--out", tmp], capture_output=True)
        gt = load_json(tmp)

        p5 = infer_one(png, clf5, sem5, threshold=0.6, stuff_only=True, min_out_len=50.0)
        pm = multi_pred(png)

        for key, p in (("v5", p5), ("multi", pm)):
            r = evaluate(gt, p, (100, 100), RES)
            agg[key][0] += r["TP"]; agg[key][1] += r["FP"]
            agg[key][2] += r["FN"]; agg[key][3] += r["sum_iou"]
        if i % 5 == 0:
            print(f"  {i}/{len(sample)}", flush=True)

    print(f"\n{'版本':8s} {'TP':>5s} {'FP':>5s} {'FN':>5s} {'PQ':>8s}")
    print("-" * 35)
    for key in ("v5", "multi"):
        tp, fp, fn, si = agg[key]
        den = tp + 0.5*(fp+fn)
        pq = si/den*100 if den else 0
        print(f"{key:8s} {tp:5.0f} {fp:5.0f} {fn:5.0f} {pq:7.3f}%")


if __name__ == "__main__":
    main()
