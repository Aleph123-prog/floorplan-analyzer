"""同一张图上用不同颜色高亮多个 semantic-id，一眼对比它们分别是什么。

用法：
    python3 tools/highlight_multi.py --ids 25,26,27,28 --svg <某张图的.svg> --out /tmp/multi.png
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from PIL import Image, ImageDraw

COLORS = [(255, 0, 0), (0, 160, 0), (0, 0, 255), (255, 0, 255), (0, 160, 160), (160, 80, 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True, help="逗号分隔")
    ap.add_argument("--svg", required=True)
    ap.add_argument("--out", default="/tmp/multi.png")
    args = ap.parse_args()

    svg_path = Path(args.svg)
    png_path = svg_path.with_suffix(".png")
    svg = svg_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
    vw, vh = (float(m.group(1)), float(m.group(2))) if m else (100.0, 100.0)

    base = Image.open(png_path).convert("RGBA")
    bg = Image.new("RGBA", base.size, (255, 255, 255, 255))
    img = Image.alpha_composite(bg, base).convert("RGB")
    d = ImageDraw.Draw(img)
    W, H = img.size

    ids = [int(x) for x in args.ids.split(",")]
    for idx, sid in enumerate(ids):
        color = COLORS[idx % len(COLORS)]
        cnt = 0
        for mm in re.finditer(r"<path([^>]*?)/>", svg):
            a = mm.group(1)
            ms = re.search(r'semantic-id="(-?\d+)"', a)
            if not ms or int(ms.group(1)) != sid:
                continue
            md = re.search(r'\sd="([^"]+)"', a)
            if not md:
                continue
            for sub in re.split(r"(?=[Mm])", md.group(1)):
                if not sub.strip():
                    continue
                nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", sub)]
                if len(nums) < 4:
                    continue
                pts = [(nums[i] / vw * W, nums[i + 1] / vh * H) for i in range(0, len(nums) - 1, 2)]
                if len(pts) >= 2:
                    d.line(pts, fill=color, width=3)
                    cnt += 1
        print(f"id={sid}  颜色={color}  画了 {cnt} 条线")

    d.text((10, 10), "  ".join(f"{sid}" for sid in ids), fill=(0, 0, 0))
    img.save(args.out)
    print("->", args.out)


if __name__ == "__main__":
    main()
