"""SVG -> 官方 12 字段 JSON（真值导出）。

口径（严格按 README 第 4、5 节）：
  - semanticIds = SVG semantic-id - 1（不按任何映射表转换）
  - instanceIds 原样保留，缺省 -1
  - args = 每个图元 4 个采样点（沿路径等距）
  - 坐标单位 = SVG viewBox

用法：
    python3 tools/svg2json.py --svg x.svg --out x.json
    python3 tools/svg2json.py --dir /path/to/svgs --outdir /path/to/jsons
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
try:
    from id_map import to_submission_id
except Exception:
    to_submission_id = None


MAPPED = True   # 默认映射（可用 --no-map 关掉）


def parse_d_points(d: str, n: int = 4):
    """从 path 的 d 提取端点并等距采样 n 个点（简化：首尾直线近似）。"""
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", d)]
    if len(nums) < 4:
        return None
    x1, y1 = nums[0], nums[1]
    x2, y2 = nums[-2], nums[-1]
    pts = []
    for i in range(n):
        t = i / (n - 1) if n > 1 else 0
        pts.extend([round(x1 + (x2 - x1) * t, 4), round(y1 + (y2 - y1) * t, 4)])
    return pts, math.hypot(x2 - x1, y2 - y1)


def svg_to_json(svg_path: Path) -> dict:
    t = svg_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'viewBox="\s*([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)"', t)
    if m:
        vw, vh = float(m.group(3)), float(m.group(4))
    else:
        vw = vh = 100.0

    commands, args, lengths, sems, insts, rgbs, layers, widths = [], [], [], [], [], [], [], []
    th, tw = 1, 1
    cur_layer = 0
    for mm in re.finditer(r'<g[^>]*?>|<path([^>]*?)/>|<circle([^>]*?)/>|<ellipse([^>]*?)/>', t):
        if mm.group(0).startswith('<g'):
            cur_layer += 1
            continue
        attrs = mm.group(1) or mm.group(2) or mm.group(3) or ""
        ms = re.search(r'semantic-id="(-?\d+)"', attrs)
        mi = re.search(r'instance-id="(-?\d+)"', attrs)
        sem = int(ms.group(1)) if ms else None     # None = 属性缺失
        inst = int(mi.group(1)) if mi else -1

        if mm.group(1) is not None:
            md = re.search(r'\sd="([^"]+)"', attrs)
            if not md:
                continue
            r = parse_d_points(md.group(1), 4)
            if r is None:
                continue
            pts, ln = r
            cmd = 0
            if 'A' in md.group(1) or 'a' in md.group(1):
                cmd = 1
        else:
            # circle / ellipse：用外接框近似成四点
            cx = float(re.search(r'cx="([\d.-]+)"', attrs).group(1)) if 'cx=' in attrs else 0.0
            cy = float(re.search(r'cy="([\d.-]+)"', attrs).group(1)) if 'cy=' in attrs else 0.0
            rx = float(re.search(r'r="([\d.-]+)"', attrs).group(1)) if ' r=' in attrs else 1.0
            ry = float(re.search(r'ry="([\d.-]+)"', attrs).group(1)) if 'ry=' in attrs else rx
            pts = [round(cx - rx, 4), round(cy, 4), round(cx, 4), round(cy - ry, 4),
                   round(cx + rx, 4), round(cy, 4), round(cx, 4), round(cy + ry, 4)]
            ln = 2 * math.pi * math.sqrt((rx * rx + ry * ry) / 2)
            cmd = 2 if mm.group(2) is not None else 3

        col = re.search(r'stroke="rgb\((\d+),\s*(\d+),\s*(\d+)\)"', attrs)
        rgb = [int(col.group(1)), int(col.group(2)), int(col.group(3))] if col else [0, 0, 0]
        sw = re.search(r'stroke-width="([\d.]+)"', attrs)

        commands.append(cmd)
        args.append(pts)
        lengths.append(round(ln, 4))
        # 关键：区分「属性缺失」和「显式 35 类」
        #   属性缺失 -> 35（ignore）
        #   显式 1..35 -> 映射到官方标准类（35 是 parking spot，不是 ignore）
        if sem is None:
            sems.append(35)
        elif MAPPED and to_submission_id is not None:
            try:
                sems.append(to_submission_id(sem))
            except KeyError:
                sems.append(35)
        else:
            sems.append(sem - 1)
        insts.append(inst)
        rgbs.append(rgb)
        layers.append(cur_layer or 1)
        widths.append(float(sw.group(1)) if sw else 0.1)

    # obj_cts / boxes：按 Thing 实例汇总
    from collections import defaultdict
    by_inst = defaultdict(list)
    for i, iid in enumerate(insts):
        if iid >= 0:
            by_inst[iid].append(i)
    obj_cts, boxes = [], []
    for iid, idxs in sorted(by_inst.items()):
        xs = [args[i][j] for i in idxs for j in (0, 2, 4, 6)]
        ys = [args[i][j] for i in idxs for j in (1, 3, 5, 7)]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        obj_cts.append([round(cx, 4), round(cy, 4), 0, iid])
        boxes.append([round(min(xs), 4), round(min(ys), 4), round(max(xs), 4), round(max(ys), 4),
                      sems[idxs[0]]])

    return {
        "commands": commands, "args": args, "lengths": lengths,
        "semanticIds": sems, "instanceIds": insts,
        "width": int(vw), "height": int(vh),
        "obj_cts": obj_cts, "boxes": boxes,
        "rgb": rgbs, "layerIds": layers, "widths": widths,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--svg")
    ap.add_argument("--dir")
    ap.add_argument("--out")
    ap.add_argument("--outdir")
    ap.add_argument("--no-map", action="store_true", help="不做类别映射，直接 semantic-id - 1")
    args = ap.parse_args()
    global MAPPED
    MAPPED = not args.no_map

    if args.svg:
        d = svg_to_json(Path(args.svg))
        out = Path(args.out) if args.out else Path(args.svg).with_suffix(".json")
        out.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        print(f"{out}  图元 {len(d['commands'])}")
        return
    if args.dir:
        outdir = Path(args.outdir or "gt_json")
        outdir.mkdir(parents=True, exist_ok=True)
        files = sorted(Path(args.dir).glob("*.svg"))
        for i, f in enumerate(files):
            d = svg_to_json(f)
            (outdir / (f.stem + ".json")).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            if (i + 1) % 100 == 0:
                print(f"  {i+1}/{len(files)}")
        print("完成 ->", outdir)
        return
    print("要么 --svg，要么 --dir")


if __name__ == "__main__":
    main()
