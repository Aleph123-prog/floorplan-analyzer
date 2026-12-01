"""线级二分类器：数据生成（修正版）。

GPT 指出的两个 bug 已修：
  1. 旧版用「中点距离」匹配候选线和 GT，长 GT + 短候选会被误删 -> 改用像素距离场
  2. 训练集随机切分会导致同图泄漏 -> 保存原图 ID，训练时按图分组
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vectorize2 import vectorize2, load_alpha                    # noqa: E402
from vectorize import parallel_feature                           # noqa: E402
from train_clf import featurize                                  # noqa: E402
from line_match import gt_distance_field, is_positive, GTIndex   # noqa: E402


def read_gt(svg: Path, size=1000):
    import re
    t = svg.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'viewBox="([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)"', t)
    vw, vh = (float(m.group(3)), float(m.group(4))) if m else (100.0, 100.0)
    out = []
    for mm in re.finditer(r"<path([^>]*?)/>", t):
        a = mm.group(1)
        ms = re.search(r'semantic-id="(-?\d+)"', a)
        mi = re.search(r'instance-id="(-?\d+)"', a)
        md = re.search(r'\sd="([^"]+)"', a)
        if not ms or not md:
            continue
        nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", md.group(1))]
        if len(nums) < 4:
            continue
        out.append({"x1": nums[0] / vw * size, "y1": nums[1] / vh * size,
                    "x2": nums[-2] / vw * size, "y2": nums[-1] / vh * size,
                    "sem": int(ms.group(1)),
                    "inst": int(mi.group(1)) if mi else -1})
    return out


def process_one(svg: Path, img_id: int, X, Y, S, G):
    png = svg.with_suffix(".png")
    if not png.exists():
        return
    gts = read_gt(svg)
    if not gts:
        return
    cands = vectorize2(str(png), min_len=3.0)
    if not cands:
        return
    alpha, rgb = load_alpha(str(png))

    # 数据增强（2026-11-14）：按图名哈希决定是否染色（可复现）。
    # 动机：彩色墙（RGB 173,177,4）二分类概率仅 0.365，黑色墙 0.756。
    # 保留 RGB 特征（黑色是线索），但让模型见过各种颜色。
    if (hash(svg.stem) % 100) < 50:
        rng = np.random.RandomState(abs(hash(svg.stem)) % 2**31)
        tint = rng.randint(0, 256, size=3).astype(np.float32) / 255.0
        lum = rgb.mean(axis=2, keepdims=True) / 255.0
        m = (lum < 0.7).astype(np.float32)
        rgb = (rgb.astype(np.float32) * (1 - m * 0.7)
               + (tint * 255.0) * (m * 0.7)).astype(np.uint8)
    df = gt_distance_field(gts, size=1000, width=1)
    idx = GTIndex(gts, size=1000, width=3)

    for c in cands:
        pos = is_positive(c, df, min_cov=0.7, tol=2.0)
        cls = idx.classify(c) if pos else None
        label = 1 if (pos and cls is not None) else 0
        sem = cls[0] if cls else 0
        par = parallel_feature(alpha, {"x1": c["x1"], "y1": c["y1"],
                                       "x2": c["x2"], "y2": c["y2"]}) or 0.0
        feat = featurize(c["x1"], c["y1"], c["x2"], c["y2"],
                         c.get("rgb", (0, 0, 0)), parallel=float(par))
        X.append(feat); Y.append(label); S.append(sem); G.append(img_id)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "Desktop" / "datasets" / "train_final"))
    ap.add_argument("--out", default=str(ROOT / "data" / "line_cls"))
    ap.add_argument("--limit", type=int, default=300)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    X, Y, S, G = [], [], [], []
    files = sorted(Path(args.data).glob("*.svg"))[: args.limit]
    skipped = 0

    for i, svg in enumerate(files):
        try:
            process_one(svg, i, X, Y, S, G)
        except Exception as e:
            skipped += 1
            print(f"  [跳过] {svg.name}: {type(e).__name__}: {e}", flush=True)
            continue
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(files)}  累计 {len(Y)} 条，正 {int(sum(Y))}", flush=True)

    if not X:
        sys.exit("没有数据生成")

    arr = {k: np.array(v, dtype=t) for k, v, t in
           (("X", X, np.float32), ("Y", Y, np.int32), ("S", S, np.int32), ("G", G, np.int32))}
    np.savez_compressed(out / "line_dataset.npz", **arr)

    n_pos = int(arr["Y"].sum())
    total = len(arr["Y"])
    print(f"\n完成：{total} 条，正样本 {n_pos}（{n_pos / total:.1%}），负样本 {total - n_pos}")
    print(f"跳过 {skipped} 张，特征维度 {arr['X'].shape[1]}")
    print(f"输出 -> {out / 'line_dataset.npz'}")
    print(f"正样本类别 top5: {Counter(arr['S'][arr['Y'] == 1].tolist()).most_common(5)}")


if __name__ == "__main__":
    main()
