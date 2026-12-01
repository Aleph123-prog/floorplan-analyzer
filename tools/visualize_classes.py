"""把某个 semantic-id 的图元画出来，用形状反推类别。

思路：每个图元有 path 坐标。抽若干个样本，归一化后画成格子图，
人眼一看就知道是门（弧线）、窗（平行线）、马桶（椭圆）还是床（矩形）。

用法：
    python3 tools/visualize_classes.py --ids 1,2,3,4,5 --out /tmp/classes_1.png
"""
from __future__ import annotations

import argparse
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "datasets" / "train_final"
SVG_NS = "{http://www.w3.org/2000/svg}"

TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def parse_path_points(d: str, samples: int = 10) -> list[tuple[float, float]]:
    """把 path 的 d 粗采样成点（够画图判断形状）。"""
    toks = TOKEN_RE.findall(d)
    pts, cur, i = [], (0.0, 0.0), 0
    while i < len(toks):
        if toks[i].isalpha():
            cmd = toks[i]; i += 1
        else:
            cmd = "L"
        up = cmd.upper()

        def take(k):
            nonlocal i
            v = [float(x) for x in toks[i:i + k]]
            i += k
            return v

        try:
            if up == "M":
                x, y = take(2); cur = (x, y); pts.append(cur)
            elif up == "L":
                x, y = take(2); cur = (x, y); pts.append(cur)
            elif up == "H":
                (x,) = take(1); cur = (x, cur[1]); pts.append(cur)
            elif up == "V":
                (y,) = take(1); cur = (cur[0], y); pts.append(cur)
            elif up in ("C", "S", "Q", "T"):
                k = 6 if up == "C" else (4 if up in ("S", "Q") else 2)
                v = take(k)
                end = (v[-2], v[-1])
                # 控制点近似：在起终点间插值
                for t in (0.33, 0.66, 1.0):
                    pts.append((cur[0] + (end[0] - cur[0]) * t, cur[1] + (end[1] - cur[1]) * t))
                cur = end
            elif up == "A":
                v = take(7); end = (v[5], v[6])
                # 圆弧：用弦近似（形状仍可辨）
                for t in (0.33, 0.66, 1.0):
                    pts.append((cur[0] + (end[0] - cur[0]) * t, cur[1] + (end[1] - cur[1]) * t))
                cur = end
            elif up == "Z":
                if pts:
                    pts.append(pts[0])
            else:
                i += 1
        except Exception:
            break
    return pts


def collect(files: list[Path], sid: int, want: int, rng: random.Random):
    """收集指定 semantic-id 的图元点集，最多 want 个。"""
    out = []
    for f in files:
        try:
            t = f.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        for m in re.finditer(r'<path[^>]*?semantic-id="%d"[^>]*?d="([^"]+)"' % sid, t):
            pts = parse_path_points(m.group(1))
            if len(pts) >= 2:
                out.append(pts)
        # 属性顺序可能反
        for m in re.finditer(r'<path[^>]*?d="([^"]+)"[^>]*?semantic-id="%d"' % sid, t):
            pts = parse_path_points(m.group(1))
            if len(pts) >= 2:
                out.append(pts)
        if len(out) >= want * 3:
            break
    rng.shuffle(out)
    return out[:want]


def collect_instances(files: list[Path], sid: int, want: int, rng: random.Random):
    """按 instance-id 聚合：一个实例 = 多个图元叠在一起，形状才看得出来。"""
    insts = []
    for f in files:
        try:
            t = f.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        # 抓出该文件里属于 sid 的所有 path：(instance_id, points)
        cur_inst = None
        by_inst: dict[int, list] = {}
        for m in re.finditer(r'<path([^>]*?)/>', t):
            attrs = m.group(1)
            mm = re.search(r'semantic-id="(-?\d+)"', attrs)
            if not mm or int(mm.group(1)) != sid:
                continue
            mi = re.search(r'instance-id="(-?\d+)"', attrs)
            inst = int(mi.group(1)) if mi else -1
            md = re.search(r'\sd="([^"]+)"', attrs)
            if not md:
                continue
            pts = parse_path_points(md.group(1))
            if len(pts) < 2:
                continue
            by_inst.setdefault(inst, []).append(pts)
        # 有实例的优先（Thing），否则每根线单独算（Stuff）
        for inst, paths in by_inst.items():
            if inst >= 0:
                insts.append(paths)
        for inst, paths in by_inst.items():
            if inst < 0:
                for pth in paths:
                    insts.append([pth])
        if len(insts) >= want * 3:
            break
    rng.shuffle(insts)
    return insts[:want]


def draw_grid(items_by_id: dict[int, list[list[tuple[float, float]]]], cell=170, cols=6, pad=8):
    rows = len(items_by_id)
    W, H = cols * cell + pad * 2, rows * cell + pad * 2 + 16 * rows
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    for r, (sid, items) in enumerate(items_by_id.items()):
        y0 = pad + r * (cell + 16)
        d.text((pad, y0 - 2), f"id={sid}", fill="black")
        for c, group in enumerate(items[:cols]):
            x0 = pad + c * cell
            allp = [p for pts in group for p in pts]
            if not allp:
                continue
            xs = [p[0] for p in allp]; ys = [p[1] for p in allp]
            minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
            span = max(maxx - minx, maxy - miny, 1e-6)
            # 等比缩放：保持宽高比，居中
            sc = (cell - 24) / span
            ox = x0 + 12 + ((cell - 24) - (maxx - minx) * sc) / 2
            oy = y0 + 16 + 8 + ((cell - 24) - (maxy - miny) * sc) / 2
            for pts in group:
                scaled = [((p[0] - minx) * sc + ox, (p[1] - miny) * sc + oy) for p in pts]
                if len(scaled) >= 2:
                    d.line(scaled, fill="black", width=2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True, help="逗号分隔，如 1,2,3")
    ap.add_argument("--n", type=int, default=6, help="每个 id 画几个样本")
    ap.add_argument("--out", default="/tmp/classes.png")
    ap.add_argument("--data", default=str(DATA))
    args = ap.parse_args()

    files = sorted(Path(args.data).glob("*.svg"))
    if not files:
        raise SystemExit(f"没有 SVG：{args.data}")
    rng = random.Random(0)
    ids = [int(x) for x in args.ids.split(",")]

    items = {}
    for sid in ids:
        got = collect_instances(files, sid, args.n, rng)
        items[sid] = got
        print(f"id={sid}: 收集到 {len(got)} 个样本")

    draw_grid(items).save(args.out)
    print("->", args.out)


if __name__ == "__main__":
    main()
