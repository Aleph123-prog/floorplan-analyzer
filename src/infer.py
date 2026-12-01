"""端到端推理：PNG -> 矢量线段 -> 分类 -> 提交 JSON。

用法：
    python3 src/infer.py --png xxx.png --out results/xxx.json
    python3 src/infer.py --dir ../datasets/test_final --outdir results/
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vectorize2 import vectorize2 as vectorize
from vectorize import load_alpha_mask, parallel_feature    # noqa: E402
from train_clf import featurize                    # noqa: E402
from id_map import to_submission_id, to_official, confidence    # noqa: E402
from aggregate_instances import aggregate_instances    # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def load_model(path: Path):
    with path.open("rb") as fh:
        return pickle.load(fh)["clf"]


def points_on_segment(x1, y1, x2, y2, n=4):
    """在线段上等距取 n 个点，展平成 [x1,y1,x2,y2,...]。"""
    pts = []
    for i in range(n):
        t = i / (n - 1) if n > 1 else 0
        pts.extend([x1 + (x2 - x1) * t, y1 + (y2 - y1) * t])
    return pts


def infer_one(png_path: Path, clf, img_size=(1000, 1000), min_len=8, max_gap=5):
    segs = vectorize(str(png_path), min_len=float(min_len))
    if not segs:
        return _empty(img_size)
    alpha, _ = load_alpha_mask(str(png_path))

    feats, keep = [], []
    for s in segs:
        x1, y1, x2, y2 = s["x1"], s["y1"], s["x2"], s["y2"]
        f = featurize(x1 / img_size[0], y1 / img_size[1],
                      x2 / img_size[0], y2 / img_size[1], s["rgb"],
                      parallel=parallel_feature(alpha, s))
        feats.append(f)
        keep.append(s)

    pred = clf.predict(np.array(feats, dtype=np.float32))

    # 先把数据侧 id 转成官方 id，供实例聚合判断 Thing/Stuff
    official = []
    for sid in pred:
        try:
            official.append(to_official(int(sid)))
        except KeyError:
            official.append(35)

    seg_list = [(s["x1"], s["y1"], s["x2"], s["y2"]) for s in keep]
    inst_ids = aggregate_instances(seg_list, official, eps=12.0)

    commands, args, lengths, sems, insts, rgbs, layers, widths = [], [], [], [], [], [], [], []
    for s, sid, oid, iid in zip(keep, pred, official, inst_ids):
        commands.append(0)                       # Line
        args.append([round(v, 2) for v in points_on_segment(s["x1"], s["y1"], s["x2"], s["y2"], 4)])
        lengths.append(round(math.hypot(s["x2"] - s["x1"], s["y2"] - s["y1"]) / img_size[0] * 100, 3))
        # 注意：模型标签 35 表示 ignore，和数据侧 row chairs 撞号，必须优先判断
        if int(sid) == 35:
            sems.append(35)
        else:
            try:
                sems.append(to_submission_id(int(sid)))
            except KeyError:
                sems.append(35)
        insts.append(int(iid))
        rgbs.append([int(s["rgb"][0]), int(s["rgb"][1]), int(s["rgb"][2])])
        layers.append(1)
        widths.append(1.0)

    return {
        "commands": commands,
        "args": args,
        "lengths": lengths,
        "semanticIds": sems,
        "instanceIds": insts,
        "width": img_size[0],
        "height": img_size[1],
        "obj_cts": [],
        "boxes": [],
        "rgb": rgbs,
        "layerIds": layers,
        "widths": widths,
    }


def _empty(img_size):
    return {"commands": [], "args": [], "lengths": [], "semanticIds": [], "instanceIds": [],
            "width": img_size[0], "height": img_size[1], "obj_cts": [], "boxes": [],
            "rgb": [], "layerIds": [], "widths": []}


def validate(d: dict) -> list[str]:
    errs = []
    n = len(d["commands"])
    for k in ("args", "lengths", "semanticIds", "instanceIds", "rgb", "layerIds", "widths"):
        if len(d[k]) != n:
            errs.append(f"{k} 长度 {len(d[k])} != commands {n}")
    for a in d["args"]:
        if len(a) != 8:
            errs.append("args 每项必须 8 个数")
            break
    if any(not (0 <= s <= 35) for s in d["semanticIds"]):
        errs.append("semanticIds 越界")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png")
    ap.add_argument("--dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--outdir", default=str(ROOT / "results"))
    ap.add_argument("--model", default=str(ROOT / "models" / "prim_clf.pkl"))
    args = ap.parse_args()

    clf = load_model(Path(args.model))
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.png:
        d = infer_one(Path(args.png), clf)
        errs = validate(d)
        if errs:
            print("[!] 校验失败:", errs[:3])
        out = Path(args.out) if args.out else outdir / (Path(args.png).stem + ".json")
        out.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        print(f"{out}  图元 {len(d['commands'])} 条")
        return

    if args.dir:
        files = sorted(Path(args.dir).glob("*.png"))
        print(f"共 {len(files)} 张")
        for i, p in enumerate(files):
            d = infer_one(p, clf)
            (outdir / (p.stem + ".json")).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            if (i + 1) % 50 == 0:
                print(f"  {i+1}/{len(files)}")
        print("完成 ->", outdir)
        return

    print("要么 --png 单张，要么 --dir 批量")


if __name__ == "__main__":
    main()
