"""批量渲染多个 semantic-id 的典型图元，拼成对照图（人工判类用）。

用法：
    python3 tools/batch_map.py --ids 3,4,5,7,8,25,26,27,28,31,32,34,35 --out /tmp/map.png
"""
from __future__ import annotations

import argparse
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

DATA = Path.home() / "Desktop" / "datasets" / "test_final"


def render_id(sid: int, files: list[Path], outdir: Path) -> Path | None:
    """找第一张含该 id 的图，过滤渲染成 PNG。"""
    for src in files:
        t = src.read_text(encoding="utf-8", errors="replace")
        if f'semantic-id="{sid}"' not in t:
            continue
        keep = []
        for m in re.finditer(r"<path([^>]*?)/>", t):
            a = m.group(1)
            ms = re.search(r'semantic-id="(-?\d+)"', a)
            if ms and int(ms.group(1)) == sid:
                md = re.search(r'\sd="([^"]+)"', a)
                if md:
                    keep.append(md.group(1))
        if not keep:
            continue
        m = re.search(r'viewBox="([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)"', t)
        x0, y0, vw, vh = (float(g) for g in m.groups())
        # 计算该 id 图元的 bbox（用 d 里所有数字近似，够裁剪）
        xs, ys = [], []
        for d in keep:
            nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", d)]
            xs += nums[0::2]
            ys += nums[1::2]
        if not xs:
            continue
        bx0, bx1 = min(xs), max(xs)
        by0, by1 = min(ys), max(ys)
        w = max(bx1 - bx0, 1e-3)
        h = max(by1 - by0, 1e-3)
        pad = 0.15
        vb = f"{bx0 - w*pad} {by0 - h*pad} {w*(1+2*pad)} {h*(1+2*pad)}"

        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" width="600" height="600" style="background:white">'
            + "".join(f'<path d="{d}" fill="none" stroke="black" stroke-width="{max(w,h)/150}"/>' for d in keep)
            + "</svg>"
        )
        tmp = outdir / f"t{sid}.svg"
        tmp.write_text(svg, encoding="utf-8")
        subprocess.run(["qlmanage", "-t", "-s", "600", "-o", str(outdir), str(tmp)],
                       capture_output=True)
        produced = outdir / (tmp.name + ".png")
        if produced.exists():
            return produced
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", default="/tmp/map.png")
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--cell", type=int, default=200)
    ap.add_argument("--data", default=str(DATA))
    args = ap.parse_args()

    ids = [int(x) for x in args.ids.split(",")]
    files = sorted(Path(args.data).glob("*.svg"))
    work = Path(tempfile.mkdtemp())

    imgs = {}
    for sid in ids:
        p = render_id(sid, files, work)
        imgs[sid] = p
        print(f"id={sid}: {'OK' if p else '未找到'}")

    cols = args.cols
    rows = (len(ids) + cols - 1) // cols
    cell = args.cell
    canvas = Image.new("RGB", (cols * cell, rows * (cell + 22)), "white")
    d = ImageDraw.Draw(canvas)
    for i, sid in enumerate(ids):
        r, c = divmod(i, cols)
        x, y = c * cell, r * (cell + 22)
        d.text((x + 4, y + 4), f"id={sid}", fill=(200, 0, 0))
        p = imgs.get(sid)
        if p:
            im = Image.open(p).convert("RGB")
            im.thumbnail((cell - 8, cell - 8))
            canvas.paste(im, (x + 4, y + 20))
    canvas.save(args.out)
    print("->", args.out)


if __name__ == "__main__":
    main()
