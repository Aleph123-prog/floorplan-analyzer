"""候选线 oracle 测试（GPT 建议）：判断瓶颈在几何还是分类。

做法：
  1. 从 PNG 提取候选线（骨架 + RDP）
  2. 用 GT SVG 做理想筛选：只保留与 GT 线足够接近的候选
  3. 赋真值类别 + 按真值实例归组
  4. 走官方 JSON/PQ 评测

判读：
  - oracle 仍为 0  → 几何/坐标/实例表示有问题，先修这些
  - oracle 明显 >0 → 候选几何够好，线级分类器值得做

用法：
    python3 tools/oracle_test.py --n 10
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from json_pq_eval import evaluate, load_json, _segments  # noqa: E402
from vectorize2 import vectorize2                        # noqa: E402
from id_map import to_submission_id                      # noqa: E402
from line_match import gt_distance_field, is_positive, nearest_gt_class  # noqa: E402


def read_gt_prims(svg: Path, size=1000):
    """从 SVG 读原始图元：端点、语义 id、实例 id（像素坐标）。"""
    import re
    t = svg.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'viewBox="([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)"', t)
    vw, vh = (float(m.group(3)), float(m.group(4))) if m else (100.0, 100.0)
    out = []
    for mm in re.finditer(r"<path([^>]*?)/>", t):
        a = mm.group(1)
        ms = re.search(r'semantic-id="(-?\d+)"', a)
        mi = re.search(r'instance-id="(-?\d+)"', a)
        md = re.search(r'\sd="([^"]+)"', a)
        if not ms or not md:
            continue
        nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", md.group(1))]
        if len(nums) < 4:
            continue
        x1, y1 = nums[0] / vw * size, nums[1] / vh * size
        x2, y2 = nums[-2] / vw * size, nums[-1] / vh * size
        out.append({
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "sem": int(ms.group(1)),
            "inst": int(mi.group(1)) if mi else -1,
        })
    return out


def seg_dist(a, b):
    """两条线段的中点距离 + 方向差（粗筛）。"""
    ma = ((a["x1"] + a["x2"]) / 2, (a["y1"] + a["y2"]) / 2)
    mb = ((b["x1"] + b["x2"]) / 2, (b["y1"] + b["y2"]) / 2)
    d = math.hypot(ma[0] - mb[0], ma[1] - mb[1])
    la = math.hypot(a["x2"] - a["x1"], a["y2"] - a["y1"])
    lb = math.hypot(b["x2"] - b["x1"], b["y2"] - b["y1"])
    if la < 1e-6 or lb < 1e-6:
        return d, 90.0
    da = math.degrees(math.atan2(a["y2"] - a["y1"], a["x2"] - a["x1"])) % 180
    db = math.degrees(math.atan2(b["y2"] - b["y1"], b["x2"] - b["x1"])) % 180
    diff = abs(da - db)
    diff = min(diff, 180 - diff)
    return d, diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "Desktop" / "datasets" / "test_final"))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--mid-tol", type=float, default=25.0, help="候选线与 GT 的中点距离容差(px)")
    ap.add_argument("--ang-tol", type=float, default=12.0, help="方向容差(度)")
    ap.add_argument("--out", default=str(ROOT / "oracle_result.json"))
    ap.add_argument("--seed", type=int, default=20261111, help="和 infer_line 留出集保持同一批图")
    args = ap.parse_args()

    # 和 infer_line 的留出集用同一个 seed，保证同图对比（GPT 要求）
    import random
    base = Path(args.data)
    all_files = sorted(base.glob("*.png"))
    rng = random.Random(args.seed)
    files = rng.sample(all_files, min(args.n, len(all_files)))

    rows = []
    tot = {"TP": 0, "FP": 0, "FN": 0, "sum_iou": 0.0}

    for i, png in enumerate(files):
        svg = png.with_suffix(".svg")
        if not svg.exists():
            continue
        gts = read_gt_prims(svg)
        if not gts:
            continue

        # 候选线
        cands = vectorize2(str(png), min_len=3.0)
        if not cands:
            continue

        # 理想筛选（修正版）：用像素距离场，不用中点距离
        # 这样「长 GT + 它上面的一小段候选」也能正确匹配
        df = gt_distance_field(gts, size=1000, width=1)
        records = []
        for c in cands:
            if not is_positive(c, df, min_cov=0.7, tol=2.0):
                continue
            cls = nearest_gt_class(c, gts)
            if cls is None:
                continue
            records.append((c, {"sem": cls[0], "inst": cls[1]}))

        if not records:
            continue

        # 构造预测 JSON：类别用 GT 映射，实例用 GT 实例号
        pred = {"commands": [], "args": [], "lengths": [],
                "semanticIds": [], "instanceIds": [], "width": 100, "height": 100}
        SC = 100.0 / 1000
        for c, g in records:
            try:
                sem = to_submission_id(g["sem"])
            except KeyError:
                continue
            pts = []
            for t in (0.0, 1 / 3, 2 / 3, 1.0):
                pts.extend([round((c["x1"] + (c["x2"] - c["x1"]) * t) * SC, 4),
                            round((c["y1"] + (c["y2"] - c["y1"]) * t) * SC, 4)])
            pred["commands"].append(0)
            pred["args"].append(pts)
            pred["lengths"].append(1.0)
            pred["semanticIds"].append(sem)
            pred["instanceIds"].append(int(g["inst"]))

        # GT JSON
        subprocess.run([sys.executable, str(ROOT / "tools" / "svg2json.py"),
                        "--svg", str(svg), "--out", "/tmp/_oracle_gt.json"], capture_output=True)
        gt = load_json("/tmp/_oracle_gt.json")

        res = evaluate(gt, pred, (100, 100), 1000)
        n_gt = len(gt["commands"]) - res["skipped_gt"]
        if n_gt == 0:
            continue

        row = {"name": png.name, "TP": res["TP"], "FP": res["FP"], "FN": res["FN"],
               "PQ": round(res["micro"]["PQ"] * 100, 3)}
        rows.append(row)
        tot["TP"] += res["TP"]; tot["FP"] += res["FP"]; tot["FN"] += res["FN"]
        tot["sum_iou"] += res["micro"]["SQ"] * res["TP"] if res["TP"] else 0
        print(f"  {png.name}: PQ={row['PQ']:.2f}% TP={row['TP']} FP={row['FP']} FN={row['FN']}")

    denom = tot["TP"] + 0.5 * (tot["FP"] + tot["FN"])
    print(f"\n=== Oracle 汇总（{len(rows)} 张）===")
    print(f"TP={tot['TP']} FP={tot['FP']} FN={tot['FN']}")
    print(f"PQ={100*tot['sum_iou']/denom if denom else 0:.2f}%")
    if rows:
        print(f"最好: {max(rows, key=lambda r: r['PQ'])['name']} {max(r['PQ'] for r in rows):.2f}%")
    import json as _j
    Path(args.out).write_text(_j.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
