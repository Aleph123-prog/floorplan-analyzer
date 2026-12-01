"""用「PNG 霍夫线段」训练分类器 —— 消除 domain shift。

原来用 SVG 图元当训练样本，推理却喂霍夫线段，特征分布对不上。
现在改成：
  1. 对每张 train_final 图，vectorize(PNG) 得到线段（和推理完全一致）
  2. 每条线段找最近的真值 SVG 图元（中点距离 + 方向一致性）
  3. 继承它的 semantic-id（找不到就归 ignore=35）
  4. 用这批样本训练

用法：
    python3 src/train_from_png.py --limit 200
"""
from __future__ import annotations

import argparse
import math
import pickle
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vectorize2 import vectorize2 as vectorize
from vectorize import load_alpha_mask, parallel_feature      # noqa: E402
from train_clf import featurize      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def mid(x1, y1, x2, y2):
    return (x1 + x2) / 2, (y1 + y2) / 2


def ang(x1, y1, x2, y2):
    return math.atan2(y2 - y1, x2 - x1)


def load_gt(svg_path: Path, size=1000):
    """返回 [(x1,y1,x2,y2, sid)]，像素坐标。"""
    t = svg_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', t)
    vw = float(m.group(1)) if m else 100.0
    vh = float(m.group(2)) if m else 100.0
    out = []
    for mm in re.finditer(r"<path([^>]*?)/>", t):
        a = mm.group(1)
        md = re.search(r'\sd="([^"]+)"', a)
        if not md:
            continue
        ms = re.search(r'semantic-id="(-?\d+)"', a)
        sid = int(ms.group(1)) if ms else 35
        nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", md.group(1))]
        if len(nums) < 4:
            continue
        out.append((nums[0] / vw * size, nums[1] / vh * size,
                    nums[-2] / vw * size, nums[-1] / vh * size, sid))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "Desktop" / "datasets" / "train_final"))
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--mid-tol", type=float, default=18.0)
    ap.add_argument("--ang-tol", type=float, default=12.0)
    ap.add_argument("--out", default=str(ROOT / "models" / "prim_clf_png.pkl"))
    args = ap.parse_args()

    files = sorted(Path(args.data).glob("*.png"))[: args.limit]
    X, y = [], []
    matched = 0
    for i, png in enumerate(files):
        svg = png.with_suffix(".svg")
        if not svg.exists():
            continue
        segs = vectorize(str(png), min_len=8.0)
        alpha, _ = load_alpha_mask(str(png))
        gts = load_gt(svg)
        if not segs or not gts:
            continue
        for s in segs:
            sx, sy = mid(s["x1"], s["y1"], s["x2"], s["y2"])
            sa = ang(s["x1"], s["y1"], s["x2"], s["y2"])
            best, best_d = None, 1e9
            for (x1, y1, x2, y2, sid) in gts:
                gx, gy = mid(x1, y1, x2, y2)
                d = math.hypot(sx - gx, sy - gy)
                if d > args.mid_tol or d >= best_d:
                    continue
                ga = ang(x1, y1, x2, y2)
                da = abs((sa - ga + math.pi) % (2 * math.pi) - math.pi)
                if da > math.radians(args.ang_tol):
                    continue
                best, best_d = sid, d
            if best is not None:
                matched += 1
            X.append(featurize(s["x1"] / 1000, s["y1"] / 1000,
                               s["x2"] / 1000, s["y2"] / 1000, s["rgb"],
                               parallel=parallel_feature(alpha, s)))
            y.append(best if best is not None else 35)
        if (i + 1) % 30 == 0:
            print(f"  {i+1}/{len(files)}  样本 {len(X)}  匹配上 {matched}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    print(f"\n总样本 {len(X)}，匹配率 {matched/len(X):.1%}，类别数 {len(set(y))}")
    print("分布:", Counter(y).most_common(10))

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=0)
    clf.fit(Xtr, ytr)
    print(f"验证准确率: {clf.score(Xte, yte):.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        pickle.dump({"clf": clf, "n_features": X.shape[1]}, fh)
    print("模型 ->", out)


if __name__ == "__main__":
    main()
