"""生成 patch 训练数据：1000x1000 原图切成 256x256 patch（不缩放，保持原始线宽）。

为什么：直接 resize 到 256 会把 1px 线压成 0.25px，模型看不到。
切 patch 保持原始分辨率，线就是 1px。

输出：
  data/seg_patch/images/<id>_<r>_<c>.png
  data/seg_patch/labels/<id>_<r>_<c>.png
只保留标签非空的 patch（空白区域没训练价值）。

用法：
    python3 tools/make_patch_data.py --limit 2000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from make_seg_data import build_label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "Desktop" / "datasets" / "train_final"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "seg_patch"))
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--size", type=int, default=1024, help="缩放后分辨率（须为 patch 的整数倍）")
    ap.add_argument("--patch", type=int, default=256)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    files = sorted(Path(args.data).glob("*.svg"))[: args.limit]
    n_img = n_patch = 0

    for i, svg in enumerate(files):
        png = svg.with_suffix(".png")
        if not png.exists():
            continue
        lab = build_label(svg, args.size, width=3)
        if lab.max() == 0:
            continue
        im = Image.open(png).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        rgb = np.array(Image.alpha_composite(bg, im).convert("RGB"))
        if rgb.shape[0] != args.size:
            rgb = np.array(Image.fromarray(rgb).resize((args.size, args.size), Image.BILINEAR))

        P = args.patch
        assert args.size % P == 0, f"size {args.size} 必须能被 patch {P} 整除"
        rows = args.size // P
        empty_kept = 0
        for r in range(rows):
            for c in range(rows):
                y0, x0 = r * P, c * P
                lp = lab[y0:y0 + P, x0:x0 + P]
                # 空块：保留少量（教模型"这里不该预测"），其余跳过
                if (lp > 0).sum() < 20:
                    if empty_kept >= 2:
                        continue
                    empty_kept += 1
                rp = rgb[y0:y0 + P, x0:x0 + P]
                name = f"{svg.stem}_{r}_{c}.png"
                Image.fromarray(rp).save(out / "images" / name)
                Image.fromarray(lp).save(out / "labels" / name)
                n_patch += 1
        n_img += 1
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(files)}  图 {n_img}  patch {n_patch}")

    print(f"完成：{n_img} 张原图 -> {n_patch} 个 patch")
    print(f"目录：{out}")


if __name__ == "__main__":
    main()
