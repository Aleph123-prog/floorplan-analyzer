"""训练图元分类器：几何 + 颜色 + 层名先验 -> semantic-id。

训练样本来自 train_final 的 SVG（图元精确坐标 + semantic-id 标签）。
推理时用 vectorize.py 从 PNG 提取的线段，特征口径保持一致。

用法：
    python3 src/train_clf.py --data ~/Desktop/datasets/train_final --limit 1500
"""
from __future__ import annotations

import argparse
import math
import pickle
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent


def parse_svg_prims(svg_path: Path):
    """返回 [(x1,y1,x2,y2, (r,g,b), semantic_id, layer_name), ...]，坐标为 0-1 归一化。"""
    t = svg_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', t)
    vw = float(m.group(1)) if m else 100.0
    vh = float(m.group(2)) if m else 100.0

    out = []
    cur_layer = ""
    # 逐个 <g> 和 <path> 扫描，记录当前层
    for mm in re.finditer(r'<g[^>]*?inkscape:label="([^"]*)"|<path([^>]*?)/>', t):
        if mm.group(1) is not None:
            cur_layer = mm.group(1)
            continue
        a = mm.group(2)
        ms = re.search(r'semantic-id="(-?\d+)"', a)
        md = re.search(r'\sd="([^"]+)"', a)
        if not md:
            continue
        # 没有 semantic-id 的 path = 尺寸线/轴线/文字，归为 ignore(35)
        sid_val = int(ms.group(1)) if ms else 35
        d = md.group(1)
        nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", d)]
        if len(nums) < 4:
            continue
        x1, y1, x2, y2 = nums[0], nums[1], nums[-2], nums[-1]
        col = re.search(r'stroke="rgb\((\d+),\s*(\d+),\s*(\d+)\)"', a)
        rgb = (int(col.group(1)), int(col.group(2)), int(col.group(3))) if col else (0, 0, 0)
        out.append((x1 / vw, y1 / vh, x2 / vw, y2 / vh, rgb, sid_val, cur_layer))
    return out


def featurize(x1, y1, x2, y2, rgb, layer="", parallel=0.0) -> list[float]:
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    ang = math.atan2(dy, dx)
    return [
        length,                               # 长度
        abs(dx), abs(dy),                     # 跨度
        math.sin(ang), math.cos(ang),         # 方向
        math.sin(2 * ang), math.cos(2 * ang),  # 方向（周期 pi，对水平/垂直线敏感）
        rgb[0] / 255, rgb[1] / 255, rgb[2] / 255,
        (max(rgb) - min(rgb)) / 255,          # 饱和度
        (sum(rgb) / 3) / 255,                 # 亮度
        parallel,                             # 是否有平行双线（墙的关键特征）
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "Desktop" / "datasets" / "train_final"))
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--out", default=str(ROOT / "models" / "prim_clf.pkl"))
    args = ap.parse_args()

    files = sorted(Path(args.data).glob("*.svg"))[: args.limit]
    X, y = [], []
    for i, f in enumerate(files):
        for (x1, y1, x2, y2, rgb, sid, layer) in parse_svg_prims(f):
            X.append(featurize(x1, y1, x2, y2, rgb, layer))
            y.append(sid)
        if (i + 1) % 300 == 0:
            print(f"  已处理 {i+1}/{len(files)}，样本 {len(X)}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    print(f"\n总样本 {len(X)}，类别数 {len(set(y))}（含 35=ignore）")
    print("类别分布:", Counter(y).most_common(12))

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
    clf = HistGradientBoostingClassifier(max_iter=200, max_depth=None, random_state=0)
    clf.fit(Xtr, ytr)
    acc = clf.score(Xte, yte)
    print(f"验证准确率: {acc:.3f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        pickle.dump({"clf": clf, "n_features": X.shape[1]}, fh)
    print("模型 ->", out)


if __name__ == "__main__":
    main()
