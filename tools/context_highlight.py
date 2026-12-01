"""在原始图纸上下文里高亮指定 semantic-id（保留周围线条，便于人眼判断）。

思路：
  1. 原 SVG 全部 path 用灰色细线保留（提供上下文）
  2. 目标 id 的 path 叠加红色粗线
  3. viewBox 裁剪到目标图元周围，放大
交给系统渲染器出图，坐标零误差。

用法：
    python3 tools/context_highlight.py --ids 23,27,10 --data ~/Desktop/datasets/test_final --out /tmp/ctx.png
"""
from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent


def build_svg(svg_text: str, target_ids: set[int], pad: float = 0.25) -> str:
    m = re.search(r'viewBox="([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)"', svg_text)
    x0, y0, vw, vh = (float(g) for g in m.groups())

    paths = []
    xs, ys = [], []
    for mm in re.finditer(r"<path([^>]*?)/>", svg_text):
        a = mm.group(1)
        md = re.search(r'\sd="([^"]+)"', a)
        if not md:
            continue
        d = md.group(1)
        ms = re.search(r'semantic-id="(-?\d+)"', a)
        sid = int(ms.group(1)) if ms else -1
        if sid in target_ids:
            paths.append(f'<path d="{d}" fill="none" stroke="red" stroke-width="0.6"/>')
            nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", d)]
            xs += nums[0::2]
            ys += nums[1::2]
        else:
            paths.append(f'<path d="{d}" fill="none" stroke="#888" stroke-width="0.15"/>')

    if not xs:
        return ""
    bx0, bx1, by0, by1 = min(xs), max(xs), min(ys), max(ys)
    w, h = max(bx1 - bx0, vw * 0.02), max(by1 - by0, vh * 0.02)
    vb = f"{bx0 - w*pad} {by0 - h*pad} {w*(1+2*pad)} {h*(1+2*pad)}"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" width="800" height="800" '
            f'style="background:white">' + "".join(paths) + "</svg>")


def render(svg_text: str, outdir: Path, tag: str) -> Path | None:
    if not svg_text:
        return None
    p = outdir / f"{tag}.svg"
    p.write_text(svg_text, encoding="utf-8")
    subprocess.run(["qlmanage", "-t", "-s", "800", "-o", str(outdir), str(p)], capture_output=True)
    produced = outdir / (p.name + ".png")
    return produced if produced.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--data", default=str(Path.home() / "Desktop" / "datasets" / "test_final"))
    ap.add_argument("--out", default="/tmp/ctx.png")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--cell", type=int, default=340)
    args = ap.parse_args()

    ids = [int(x) for x in args.ids.split(",")]
    files = sorted(Path(args.data).glob("*.svg"))
    work = Path(tempfile.mkdtemp())

    imgs = {}
    for sid in ids:
        got = None
        for f in files:
            t = f.read_text(encoding="utf-8", errors="replace")
            if f'semantic-id="{sid}"' not in t:
                continue
            got = render(build_svg(t, {sid}), work, f"c{sid}")
            if got:
                break
        imgs[sid] = got
        print(f"id={sid}: {'OK' if got else '未找到'}")

    cols = args.cols
    rows = (len(ids) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * args.cell, rows * (args.cell + 24)), "white")
    d = ImageDraw.Draw(canvas)
    for i, sid in enumerate(ids):
        r, c = divmod(i, cols)
        x, y = c * args.cell, r * (args.cell + 24)
        d.text((x + 6, y + 6), f"id={sid}", fill=(200, 0, 0))
        if imgs.get(sid):
            im = Image.open(imgs[sid]).convert("RGB")
            im.thumbnail((args.cell - 8, args.cell - 8))
            canvas.paste(im, (x + 4, y + 22))
    canvas.save(args.out)
    print("->", args.out)


if __name__ == "__main__":
    main()
