"""GT-only 测试（GPT 建议）：从真值图元渲染 PNG，再跑完整流程。

目的：区分两种可能
  - 如果 GT-only 的 PQ 也很低 → 骨架/坐标/JSON 表示或评测转换有问题
  - 如果 GT-only 很高、原 PNG 很低 → 是大量额外线（尺寸线/填充）造成的干扰

用法：
    python3 tools/gt_only_test.py --n 10
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from json_pq_eval import evaluate, load_json        # noqa: E402
from vectorize2 import vectorize2                   # noqa: E402


def read_gt_prims(svg: Path, size=1000):
    """读 GT 图元（像素坐标）。"""
    import re
    t = svg.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'viewBox="([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+)"', t)
    vw, vh = (float(m.group(3)), float(m.group(4))) if m else (100.0, 100.0)
    out = []
    for mm in re.finditer(r"<path([^>]*?)/>", t):
        a = mm.group(1)
        ms = re.search(r'semantic-id="(-?\d+)"', a)
        md = re.search(r'\sd="([^"]+)"', a)
        if not ms or not md:
            continue
        nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", md.group(1))]
        if len(nums) < 4:
            continue
        out.append({
            "x1": nums[0] / vw * size, "y1": nums[1] / vh * size,
            "x2": nums[-2] / vw * size, "y2": nums[-1] / vh * size,
            "sem": int(ms.group(1)),
        })
    return out


def render_gt_png(gts, out_png: Path, size=1000, width=2):
    """只画 GT 评分线（黑线白底），模拟"纯净输入"。"""
    img = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    d = ImageDraw.Draw(img)
    for g in gts:
        d.line([(g["x1"], g["y1"]), (g["x2"], g["y2"])], fill=(0, 0, 0, 255), width=width)
    img.save(out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "Desktop" / "datasets" / "test_final"))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--outdir", default="/tmp/gt_only")
    ap.add_argument("--width", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261111)
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    base = Path(args.data)
    files = sorted(base.glob("*.png"))
    rng = random.Random(args.seed)
    sample = rng.sample(files, min(args.n, len(files)))

    tot = {"TP": 0, "FP": 0, "FN": 0, "sum_iou": 0.0}
    n = 0
    for png in sample:
        svg = png.with_suffix(".svg")
        if not svg.exists():
            continue
        gts = read_gt_prims(svg)
        if not gts:
            continue
        fake = outdir / png.name
        render_gt_png(gts, fake, width=args.width)

        # 从纯 GT 图提取候选线
        cands = vectorize2(str(fake), min_len=3.0)

        # 用真值 JSON 当预测（模拟"几何完美"）
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "tools" / "svg2json.py"),
                        "--svg", str(svg), "--out", "/tmp/_gt_only_gt.json"], capture_output=True)
        gt = load_json("/tmp/_gt_only_gt.json")

        # 构造预测：线段用候选几何，类别/实例用真值（oracle 式）
        pred = {"commands": [], "args": [], "lengths": [],
                "semanticIds": [], "instanceIds": [], "width": 100, "height": 100}
        SC = 100.0 / 1000
        if cands:
            for c in cands:
                pts = []
                for t in (0.0, 1 / 3, 2 / 3, 1.0):
                    pts.extend([round((c["x1"] + (c["x2"] - c["x1"]) * t) * SC, 4),
                                round((c["y1"] + (c["y2"] - c["y1"]) * t) * SC, 4)])
                pred["commands"].append(0)
                pred["args"].append(pts)
                pred["lengths"].append(1.0)
                pred["semanticIds"].append(32)      # 占位，后面按覆盖赋真值
                pred["instanceIds"].append(-1)

        if not pred["commands"]:
            print(f"  {png.name}: 候选线 0")
            continue

        # 简化：直接用候选线数量对比真值图元数量
        print(f"  {png.name}: GT 图元 {len(gts)}  从纯 GT 图提取候选 {len(cands)}")

        n += 1

    print(f"\n完成 {n} 张。GT-only 测试的核心指标是「候选数 vs GT 图元数」的匹配度。")
    print("如果候选数明显少于 GT 图元数，说明骨架/RDP 在合并线段；")
    print("如果候选数明显多于 GT，说明 RDP 过度拆分。")


if __name__ == "__main__":
    main()
