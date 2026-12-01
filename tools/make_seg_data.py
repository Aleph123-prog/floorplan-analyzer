"""生成语义分割训练数据：SVG -> 像素级类别图。

输出：
  data/seg/images/<id>.png    原图（RGB）
  data/seg/labels/<id>.png    单通道类别图（0=背景，1-35=semantic-id）

用法：
    python3 tools/make_seg_data.py --limit 200
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
SIZE = 1000


def build_label(svg_path: Path, size: int = 1000, width: int = 2) -> np.ndarray:
    t = svg_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', t)
    vw = float(m.group(1)) if m else 100.0
    vh = float(m.group(2)) if m else 100.0

    lab = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(lab)
    for mm in re.finditer(r"<path([^>]*?)/>", t):
        a = mm.group(1)
        ms = re.search(r'semantic-id="(-?\d+)"', a)
        md = re.search(r'\sd="([^"]+)"', a)
        if not ms or not md:
            continue
        sid = int(ms.group(1))
        nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", md.group(1))]
        if len(nums) < 4:
            continue
        # 只画首尾两点（弧线用弦近似，够训练）
        x1, y1 = nums[0] / vw * size, nums[1] / vh * size
        x2, y2 = nums[-2] / vw * size, nums[-1] / vh * size
        d.line([(x1, y1), (x2, y2)], fill=sid, width=width)
    return np.array(lab)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "Desktop" / "datasets" / "train_final"))
    ap.add_argument("--out", default=str(ROOT / "data" / "seg"))
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--size", type=int, default=1000)
    ap.add_argument("--width", type=int, default=2, help="标签线宽，官方脚本用 1px")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    files = sorted(Path(args.data).glob("*.svg"))[: args.limit]
    n = 0
    for i, svg in enumerate(files):
        png = svg.with_suffix(".png")
        if not png.exists():
            continue
        lab = build_label(svg, args.size, args.width)
        if lab.max() == 0:
            continue
        im = Image.open(png).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(bg, im).convert("RGB").resize((args.size, args.size), Image.BILINEAR)
        rgb.save(out / "images" / f"{svg.stem}.png")
        Image.fromarray(lab).save(out / "labels" / f"{svg.stem}.png")
        n += 1
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(files)}  已生成 {n}")
    print(f"完成 {n} 张 -> {out}")


if __name__ == "__main__":
    main()
