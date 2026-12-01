"""B 组诊断：定位每个 Stuff GT 组在哪一步丢失。

对每个 GT 组，依次计算：
  1. 候选线（原样）与它的最佳 IoU
  2. 阈值 0.6 后（未合并）
  3. 合并后
  4. 长度过滤后（最终输出）

哪一步 IoU 从 >0.5 掉到 <0.5，就是丢在哪一步。

用法：
    python3 tools/b_group_diag.py --n 25 --seed 99999
"""
from __future__ import annotations

import argparse
import math
import random
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from json_pq_eval import load_json, _segments              # noqa: E402
from vectorize2 import vectorize2, load_alpha              # noqa: E402
from vectorize import parallel_feature, merge_collinear    # noqa: E402
from train_clf import featurize                            # noqa: E402
from line_match import rasterize_segments, gt_distance_field, is_positive  # noqa: E402
from id_map import to_submission_id                        # noqa: E402


def mask_of(segs, size=1000):
    return rasterize_segments(segs, size, 1)


def best_iou(gmask, segs):
    if not segs:
        return 0.0
    m = mask_of(segs)
    i = (gmask & m).sum(); u = (gmask | m).sum()
    return i / u if u else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "Desktop" / "datasets" / "test_final"))
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--min-len", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=99999)
    args = ap.parse_args()

    clf = joblib.load(ROOT / "models" / "line_cls.pkl")
    sem_clf = joblib.load(ROOT / "models" / "line_sem.pkl")

    base = Path(args.data)
    files = sorted(base.glob("*.png"))
    rng = random.Random(args.seed)
    sample = rng.sample(files, min(args.n, len(files)))

    rows = []
    for png in sample:
        svg = png.with_suffix(".svg")
        if not svg.exists():
            continue
        subprocess.run([sys.executable, str(ROOT / "tools" / "svg2json.py"),
                        "--svg", str(svg), "--out", "/tmp/_bg_gt.json"], capture_output=True)
        gt = load_json("/tmp/_bg_gt.json")
        gs, _ = _segments(gt, (100, 100), 1000)
        stuff_gs = {k: v for k, v in gs.items() if k[0] >= 30}
        if not stuff_gs:
            continue

        alpha, rgb = load_alpha(str(png))
        cands = vectorize2(str(png), min_len=3.0)
        if not cands:
            continue

        # 特征 + 二分类 + 类别
        feats, sids = [], []
        for c in cands:
            par = parallel_feature(alpha, {"x1": c["x1"], "y1": c["y1"],
                                           "x2": c["x2"], "y2": c["y2"]}) or 0.0
            feats.append(featurize(c["x1"], c["y1"], c["x2"], c["y2"],
                                   c.get("rgb", (0, 0, 0)), parallel=float(par)))
            sids.append(c)
        X = np.array(feats, dtype=np.float32)
        proba = clf.predict_proba(X)[:, 1]
        sems = sem_clf.predict(X)

        # stage0: 理想候选组（用 GT 距离场筛出靠近 GT 的候选，赋真值类别）——oracle 上限
        from collections import Counter
        gt_segs = [{"x1": gt["args"][i][0]*10, "y1": gt["args"][i][1]*10,
                    "x2": gt["args"][i][4]*10, "y2": gt["args"][i][5]*10,
                    "sem": gt["semanticIds"][i]} for i in range(len(gt["commands"]))
                   if gt["semanticIds"][i] < 35]
        df = gt_distance_field(gt_segs, 1000, 1) if gt_segs else None
        stage0_by_cls = {}
        if df is not None:
            for c in cands:
                if not is_positive(c, df, min_cov=0.7, tol=2.0):
                    continue
                # 找最近的 GT 语义（用中点距离粗筛）
                best_sem, bd = None, 1e9
                for g in gt_segs:
                    gm = ((g["x1"]+g["x2"])/2, (g["y1"]+g["y2"])/2)
                    cm = ((c["x1"]+c["x2"])/2, (c["y1"]+c["y2"])/2)
                    d = ((gm[0]-cm[0])**2 + (gm[1]-cm[1])**2) ** 0.5
                    if d < bd: bd, best_sem = d, g["sem"]
                if best_sem is None: continue
                try:
                    sub = to_submission_id(int(best_sem))
                except KeyError:
                    continue
                stage0_by_cls.setdefault(sub, []).append((c["x1"], c["y1"], c["x2"], c["y2"]))

        # stage1: 全部候选（仅用于对比，会因并集大而偏低）
        stage1 = [(c["x1"], c["y1"], c["x2"], c["y2"]) for c in cands]

        # stage2: 阈值后的 Stuff 候选，按类别分组
        stage2_by_cls = {}
        for i, c in enumerate(cands):
            if proba[i] < args.threshold:
                continue
            try:
                sub = to_submission_id(int(sems[i]))
            except KeyError:
                continue
            if sub >= 30:
                stage2_by_cls.setdefault(sub, []).append((c["x1"], c["y1"], c["x2"], c["y2"]))

        # stage3: 合并后
        by_sid = {}
        for i, c in enumerate(cands):
            if proba[i] < args.threshold:
                continue
            try:
                sub = to_submission_id(int(sems[i]))
            except KeyError:
                continue
            if sub >= 30:
                by_sid.setdefault(sub, []).append(
                    {"x1": c["x1"], "y1": c["y1"], "x2": c["x2"], "y2": c["y2"], "rgb": (0, 0, 0)})
        stage3_by_cls = {}
        for sub, segs in by_sid.items():
            stage3_by_cls[sub] = []
            for m in merge_collinear(segs, angle_tol=2.0, dist_tol=3.0):
                stage3_by_cls[sub].append((m["x1"], m["y1"], m["x2"], m["y2"]))

        stage4_by_cls = {}
        for sub, segs in stage3_by_cls.items():
            stage4_by_cls[sub] = [(x1, y1, x2, y2) for (x1, y1, x2, y2) in segs
                                  if math.hypot(x2 - x1, y2 - y1) >= args.min_len]

        for key, gmask in stuff_gs.items():
            cls = key[0]
            rows.append({
                "png": png.name, "cls": cls, "inst": key[1], "area": int(gmask.sum()),
                "s0": round(best_iou(gmask, stage0_by_cls.get(cls, [])), 3),  # 理想候选组（oracle）
                "s1": round(best_iou(gmask, stage1), 3),          # 全图候选（参考，会偏低）
                "s2": round(best_iou(gmask, stage2_by_cls.get(cls, [])), 3),
                "s3": round(best_iou(gmask, stage3_by_cls.get(cls, [])), 3),
                "s4": round(best_iou(gmask, stage4_by_cls.get(cls, [])), 3),
            })

    print(f"{'图':12s} {'cls':>3s} {'area':>6s} {'理想':>6s} {'全图':>6s} {'阈值后':>6s} {'合并后':>6s} {'过滤后':>6s}  丢失点")
    n_ok = 0
    for r in rows:
        if r["s4"] > 0.5:
            lost = "OK"; n_ok += 1
        elif r["s3"] > 0.5:
            lost = "★长度过滤"
        elif r["s2"] > 0.5:
            lost = "★共线合并"
        elif r["s1"] > 0.5:
            lost = "★阈值"
        else:
            lost = "候选本身不够"
        print(f"{r['png']:12s} {r['cls']:3d} {r['area']:6d} {r['s0']:6.3f} {r['s1']:6.3f} "
              f"{r['s2']:6.3f} {r['s3']:6.3f} {r['s4']:6.3f}  {lost}")

    from collections import Counter
    losts = Counter()
    for r in rows:
        if r["s4"] > 0.5: losts["OK"] += 1
        elif r["s3"] > 0.5: losts["长度过滤"] += 1
        elif r["s2"] > 0.5: losts["共线合并"] += 1
        elif r["s1"] > 0.5: losts["阈值"] += 1
        else: losts["候选本身不够"] += 1
    print(f"\n=== 汇总（{len(rows)} 组）===")
    for k, v in losts.most_common():
        print(f"  {k:12s} {v} 组")


if __name__ == "__main__":
    main()
