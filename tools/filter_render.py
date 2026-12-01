"""按 semantic-id 过滤 SVG，交给系统渲染器出图（不自己解析坐标，避免 A 命令错位）。

用法：
    python3 tools/filter_render.py --id 27 --svg <x.svg> --out /tmp/x.html
"""
from __future__ import annotations

import argparse
import subprocess
import re
import tempfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, required=True)
    ap.add_argument("--svg", required=True)
    ap.add_argument("--out", default="/tmp/filtered.png")
    ap.add_argument("--pad", type=float, default=5.0, help="viewBox 外扩比例%%，防止线宽被裁")
    args = ap.parse_args()

    src = Path(args.svg)
    t = src.read_text(encoding="utf-8", errors="replace")

    # 只保留目标 semantic-id 的 path
    keep = []
    for m in re.finditer(r"<path([^>]*?)/>", t):
        a = m.group(1)
        ms = re.search(r'semantic-id="(-?\d+)"', a)
        if ms and int(ms.group(1)) == args.id:
            keep.append(re.search(r'\sd="([^"]+)"', a).group(1))

    if not keep:
        raise SystemExit(f"id={args.id} 没有图元")

    m = re.search(r'viewBox="([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)"', t)
    x0, y0, vw, vh = (float(g) for g in m.groups())
    pad = args.pad / 100.0
    out_svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="{x0 - vw*pad} {y0 - vh*pad} {vw*(1+2*pad)} {vh*(1+2*pad)}" '
        f'width="1200" height="1200" style="background:white">'
        + "".join(f'<path d="{d}" fill="none" stroke="red" stroke-width="0.4"/>' for d in keep)
        + "</svg>"
    )

    tmp = Path(tempfile.mkdtemp()) / f"id{args.id}.svg"
    tmp.write_text(out_svg, encoding="utf-8")
    out = Path(args.out)
    subprocess.run(["qlmanage", "-t", "-s", "1600", "-o", str(out.parent), str(tmp)],
                   capture_output=True)
    produced = out.parent / (tmp.name + ".png")
    if not produced.exists():
        raise SystemExit(f"渲染失败，找不到 {produced}")
    produced.rename(out)
    print(f"{out}  ({len(keep)} 个图元)")


if __name__ == "__main__":
    main()
