"""把指定 semantic-id 的图元高亮在原图上，用于人工确认类别。

用法：
    python3 tools/highlight_class.py --id 27 --data ~/Desktop/datasets/test_final --n 3
"""
from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent


def draw_highlight(svg_path: Path, png_path: Path, sid: int, out: Path, color=(255, 0, 0), width=3):
    svg = svg_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
    vw = float(m.group(1)) if m else 100.0
    vh = float(m.group(2)) if m else 100.0

    base = Image.open(png_path).convert("RGBA")
    bg = Image.new("RGBA", base.size, (255, 255, 255, 255))
    img = Image.alpha_composite(bg, base).convert("RGB")
    d = ImageDraw.Draw(img)
    W, H = img.size

    n = 0
    for mm in re.finditer(r"<path([^>]*?)/>", svg):
        a = mm.group(1)
        ms = re.search(r'semantic-id="(-?\d+)"', a)
        if not ms or int(ms.group(1)) != sid:
            continue
        md = re.search(r'\sd="([^"]+)"', a)
        if not md:
            continue
        raw = md.group(1)
        # 按 M 命令切成子路径，每条单独画
        for sub in re.split(r"(?=[Mm])", raw):
            if not sub.strip():
                continue
            nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", sub)]
            if len(nums) < 4:
                continue
            pts = [(nums[i] / vw * W, nums[i + 1] / vh * H) for i in range(0, len(nums) - 1, 2)]
            if len(pts) >= 2:
                d.line(pts, fill=color, width=width)
        n += 1

    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--data", default=str(ROOT / "data" / "datasets" / "test_final"))
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--outdir", default="/tmp/hl")
    args = ap.parse_args()

    d = Path(args.data)
    files = sorted(d.glob("*.svg"))
    rng = random.Random(0)
    rng.shuffle(files)

    made = 0
    outdir = Path(args.outdir)
    for svg in files:
        png = svg.with_suffix(".png")
        if not png.exists():
            continue
        t = svg.read_text(encoding="utf-8", errors="replace")
        if f'semantic-id="{args.id}"' not in t:
            continue
        out = outdir / f"id{args.id}_{svg.stem}.png"
        n = draw_highlight(svg, png, args.id, out)
        if n:
            print(f"{out}  ({n} 个图元)")
            made += 1
            if made >= args.n:
                break


if __name__ == "__main__":
    main()
