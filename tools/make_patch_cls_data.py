"""CNN 局部图块数据生成（2026-11-14）。

思路（GPT 建议）：现有手工特征区分不了正负样本（区分度 0.03-0.15），
因为正负样本在局部几何上几乎一样。真正的区别是语义——
"这条线是不是门/窗/墙的一部分"。

所以沿候选线截 64×64 图块，让 CNN 学语义。

用法：
    python3 tools/make_patch_cls_data.py --limit 300
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from vectorize2 import vectorize2, load_alpha                    # noqa: E402
from line_match import gt_distance_field, is_positive            # noqa: E402
from make_line_dataset import read_gt                            # noqa: E402


PATCH = 64


def crop_patch(rgb: np.ndarray, cx: float, cy: float, size: int = PATCH):
    """以 (cx, cy) 为中心截 size×size 图块，越界补白。"""
    H, W = rgb.shape[:2]
    half = size // 2
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    out = np.full((size, size, 3), 255, dtype=np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(W, x0 + size), min(H, y0 + size)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "Desktop" / "datasets" / "train_final"))
    ap.add_argument("--out", default=str(ROOT / "data" / "patch_cls"))
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--max-per-img", type=int, default=60, help="每张图最多保留多少图块（正负各半）")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "pos").mkdir(parents=True, exist_ok=True)
    (out / "neg").mkdir(parents=True, exist_ok=True)

    files = sorted(Path(args.data).glob("*.svg"))[: args.limit]
    n_pos = n_neg = 0
    rng = np.random.RandomState(42)

    for i, svg in enumerate(files):
        png = svg.with_suffix(".png")
        if not png.exists():
            continue
        gts = read_gt(svg)
        if not gts:
            continue
        alpha, _ = load_alpha(str(png))
        im = Image.open(png).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        rgb = np.array(Image.alpha_composite(bg, im).convert("RGB"))
        cands = vectorize2(str(png), min_len=3.0)
        if not cands:
            continue
        df = gt_distance_field(gts, 1000, 1)

        pos_list, neg_list = [], []
        for c in cands:
            cx, cy = (c["x1"] + c["x2"]) / 2, (c["y1"] + c["y2"]) / 2
            if is_positive(c, df, min_cov=0.7, tol=2.0):
                pos_list.append((cx, cy))
            else:
                neg_list.append((cx, cy))

        # 每张图正负各取样 max_per_img//2
        k = max(1, args.max_per_img // 2)
        if len(pos_list) > k:
            idx = rng.choice(len(pos_list), k, replace=False)
            pos_list = [pos_list[j] for j in idx]
        if len(neg_list) > k:
            idx = rng.choice(len(neg_list), k, replace=False)
            neg_list = [neg_list[j] for j in idx]

        for j, (cx, cy) in enumerate(pos_list):
            p = crop_patch(rgb, cx, cy)
            Image.fromarray(p).save(out / "pos" / f"{svg.stem}_{j}.png")
            n_pos += 1
        for j, (cx, cy) in enumerate(neg_list):
            p = crop_patch(rgb, cx, cy)
            Image.fromarray(p).save(out / "neg" / f"{svg.stem}_{j}.png")
            n_neg += 1

        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(files)}  正 {n_pos} 负 {n_neg}", flush=True)

    print(f"\n完成：正样本 {n_pos}，负样本 {n_neg}")
    print(f"目录：{out}/pos, {out}/neg")


if __name__ == "__main__":
    main()
