"""用 detection 的像素 mask 精确反查 semantic-id → 类别。

比 bbox 中点、比 IoU 都可靠：把图元采样点投影到原图像素坐标，
看它落在哪个 detection 的 mask 里。

用法：
    python3 tools/verify_by_mask.py --split test_final --limit 300
"""
from __future__ import annotations

import argparse
import base64
import collections
import csv
import io
import json
import os
import re
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def decode_mask(det):
    raw = base64.b64decode(det["mask"]["$binary"]["base64"])
    arr = np.load(io.BytesIO(zlib.decompress(raw)), allow_pickle=False)
    return arr > 0  # uint8 255 -> True


def load_public(path: str):
    d = json.load(open(path))
    out = {}
    for x in d["samples"]:
        stem = os.path.basename(x["filepath"]).replace(".png", "")
        dets = []
        for det in x["ground_truth"]["detections"]:
            try:
                m = decode_mask(det)
            except Exception:
                continue
            bx, by, bw, bh = det["bounding_box"]
            dets.append((det["label"], (bx, by, bw, bh), m))
        out[stem] = dets
    return out


def parse_prims(svg_path: Path):
    t = svg_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', t)
    vw = float(m.group(1)) if m else 100.0
    vh = float(m.group(2)) if m else 100.0
    prims = []
    for mm in re.finditer(r"<path([^>]*?)/>", t):
        a = mm.group(1)
        ms = re.search(r'semantic-id="(-?\d+)"', a)
        md = re.search(r'\sd="([^"]+)"', a)
        if not ms or not md:
            continue
        nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", md.group(1))]
        if len(nums) < 4:
            continue
        # 取若干采样点（近似沿 d 的坐标序列）
        pts = [(nums[i] / vw, nums[i + 1] / vh) for i in range(0, min(len(nums) - 1, 20), 2)]
        prims.append((int(ms.group(1)), pts))
    return prims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "Desktop" / "datasets"))
    ap.add_argument("--split", default="test_final")
    ap.add_argument("--samples", default="/tmp/fpc_samples.json")
    ap.add_argument("--limit", type=int, default=300)
    args = ap.parse_args()

    split = Path(args.data) / args.split
    rows = list(csv.DictReader(open(split / "manifest.csv")))
    stem2dest = {r["stem"]: r["dest_stem"] for r in rows}
    pub = load_public(args.samples)
    print(f"公开标注已解码: {len(pub)} 张")
    print("正在匹配...")

    sid_label = collections.defaultdict(collections.Counter)
    n = 0
    for stem, dest in stem2dest.items():
        if stem not in pub or n >= args.limit:
            continue
        svg = split / (dest + ".svg")
        if not svg.exists():
            continue
        prims = parse_prims(svg)
        if not prims:
            continue
        n += 1
        dets = pub[stem]
        for sid, pts in prims:
            votes = collections.Counter()
            for label, (bx, by, bw, bh), mask in dets:
                mh, mw = mask.shape
                hit = 0
                for (x, y) in pts:
                    # 归一化 -> mask 局部坐标
                    mx = int((x - bx) / bw * mw) if bw > 0 else -1
                    my = int((y - by) / bh * mh) if bh > 0 else -1
                    if 0 <= mx < mw and 0 <= my < mh and mask[my, mx]:
                        hit += 1
                if hit >= max(1, len(pts) // 2):
                    votes[label] += 1
            if votes:
                sid_label[sid][votes.most_common(1)[0][0]] += 1

    print(f"\n参与匹配: {n} 张\n")
    print(f"{'id':>4} {'采样':>6}  类别（按 mask 命中）")
    print("-" * 70)
    for sid in sorted(sid_label):
        c = sid_label[sid]
        tot = sum(c.values())
        top = c.most_common(3)
        conf = top[0][1] / tot if tot else 0
        print(f"{sid:>4} {tot:>6}  {top}  conf={conf:.0%}")


if __name__ == "__main__":
    main()
