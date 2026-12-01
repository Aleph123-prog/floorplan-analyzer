"""生成 35 类线级训练数据（扩展 v5 的 wall-vs-rest）。

思路：
- 候选线来自骨架化（与 v5 相同）
- 每条候选线标注：它最接近哪个 GT 类（或 ignore）
- 特征：13 维（与 v5 相同）
- 输出：X (N, 13), y (N,)（submission ID 0-34 或 35=ignore）

用法：
    python3 tools/prep_multiclass.py --n 500 --out data/multiclass
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))

RES = 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", default="data/multiclass")
    ap.add_argument("--train-dir", default=str(Path.home()/"Desktop/16-视觉分割/datasets/train_final"))
    args = ap.parse_args()

    from json_pq_eval import load_json, _segments
    from vectorize2 import vectorize2
    from infer_line import featurize, load_models
    from vectorize import parallel_feature
    from id_map import to_submission_id, RAW_TO_STANDARD, STANDARD_NAMES
    from PIL import Image

    train = Path(args.train_dir)
    pngs = sorted(train.glob("*.png"))[:args.n]
    print(f"用 {len(pngs)} 张训练图", flush=True)

    X, Y = [], []
    for i, png in enumerate(pngs, 1):
        # 候选线
        cands = vectorize2(str(png), min_len=3.0)
        if not cands:
            continue
        # GT 组
        tmp = f"/tmp/_mc_{png.stem}.json"
        subprocess.run([sys.executable, str(ROOT/"tools"/"svg2json.py"),
                        "--svg", str(png.with_suffix(".svg")), "--out", tmp], capture_output=True)
        gt = load_json(tmp)
        segs, _ = _segments(gt, (100, 100), RES)  # (sem, inst) -> binary mask
        if not segs:
            continue

        # 候选线的中点落在哪个 GT 组里
        alpha = None
        im = Image.open(png)
        a = np.array(im)[:, :, 3] if im.mode == "RGBA" else np.array(im.convert("L"))
        a = np.array(Image.fromarray(a).resize((RES, RES), Image.BILINEAR), dtype=np.float32) / 255.0
        rgb = np.array(im.convert("RGB"))

        gt_keys = list(segs.keys())
        gt_masks = [segs[k] for k in gt_keys]

        for c in cands:
            mx = int((c["x1"] + c["x2"]) / 2)
            my = int((c["y1"] + c["y2"]) / 2)
            mx = max(0, min(RES-1, mx)); my = max(0, min(RES-1, my))
            label = 35  # ignore 默认
            for k, mask in zip(gt_keys, gt_masks):
                # 中点附近 3px 内有 GT → 取该组
                y0, y1 = max(0, my-3), min(RES, my+4)
                x0, x1 = max(0, mx-3), min(RES, mx+4)
                if mask[y0:y1, x0:x1].any():
                    label = k[0]  # 已经是 submission ID（0-34）
                    break

            par = parallel_feature(a*255, {"x1": c["x1"], "y1": c["y1"],
                                            "x2": c["x2"], "y2": c["y2"]}) or 0.0
            feat = featurize(c["x1"], c["y1"], c["x2"], c["y2"],
                             c.get("rgb", (0,0,0)), parallel=float(par))
            X.append(feat); Y.append(label)

        if i % 50 == 0:
            print(f"  {i}/{len(pngs)}: {len(X)} 条线", flush=True)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.int32)
    np.save(out/"X.npy", X)
    np.save(out/"y.npy", Y)
    print(f"\n完成: X={X.shape}, y={Y.shape}")
    # 统计
    import collections
    cnt = collections.Counter(Y.tolist())
    print("标注分布:")
    for k, v in cnt.most_common(15):
        name = STANDARD_NAMES.get(k+1, f"类{k}") if k < 35 else "ignore"
        print(f"  {k:2d} ({name:15s}): {v}")


if __name__ == "__main__":
    main()
