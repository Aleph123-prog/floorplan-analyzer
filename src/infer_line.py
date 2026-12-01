"""线级分类器推理：候选线 -> 二分类筛选 -> 类别分类 -> 实例聚合 -> JSON。

用法：
    python3 src/infer_line.py --png x.png --out x.json
    python3 src/infer_line.py --dir /path/to/pngs --outdir results
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np

try:
    import torch
    import torch.nn as nn
    torch.backends.cudnn.enabled = False
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vectorize2 import vectorize2, load_alpha          # noqa: E402
from vectorize import parallel_feature                 # noqa: E402
from train_clf import featurize                        # noqa: E402
from id_map import to_submission_id, to_official       # noqa: E402
from aggregate_instances import aggregate_instances    # noqa: E402
from vectorize import merge_collinear                  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SIZE = 1000


class PatchCNN(nn.Module if _HAS_TORCH else object):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(96, 64), nn.ReLU(inplace=True),
                                nn.Linear(64, 1))

    def forward(self, x):
        return self.fc(self.conv(x)).squeeze(1)


class _AllWall:
    """直接 wall 模式：语义预测恒为 raw 1（wall）。"""
    def predict(self, X):
        import numpy as _np
        return _np.ones(len(X), dtype=_np.int32)


def load_models(use_cnn=False, direct_wall=False):
    # 提交包用 weights/，训练目录用 models/，两者都支持
    def _mdir():
        w = ROOT / "weights"
        return w if w.exists() else (ROOT / "models")

    if direct_wall:
        clf = joblib.load(_mdir() / "direct_wall.pkl")
        return clf, _AllWall(), None
    clf = joblib.load(_mdir() / "line_cls.pkl")
    sem = joblib.load(_mdir() / "line_sem.pkl")
    cnn = None
    if use_cnn and _HAS_TORCH:
        p = ROOT / "models" / "patch_cls.pt"
        if p.exists():
            cnn = PatchCNN()
            cnn.load_state_dict(torch.load(p, map_location="cpu"))
            cnn.eval()
    return clf, sem, cnn


def infer_one(png: Path, clf, sem_clf, threshold=0.5, stuff_only=False, thing_conf=0.0, min_out_len=0.0, cnn=None):
    """stuff_only=True 时只输出 Stuff 类（30-34）。
    thing_conf>0 时，Thing 需要更高的二分类置信度才输出。"""
    alpha, rgb = load_alpha(str(png))
    cands = vectorize2(str(png), min_len=3.0)
    if not cands:
        return _empty()

    feats, keep = [], []
    for c in cands:
        par = parallel_feature(alpha, {"x1": c["x1"], "y1": c["y1"],
                                       "x2": c["x2"], "y2": c["y2"]}) or 0.0
        feats.append(featurize(c["x1"], c["y1"], c["x2"], c["y2"],
                               c.get("rgb", (0, 0, 0)), parallel=float(par)))
        keep.append(c)

    X = np.array(feats, dtype=np.float32)
    proba = clf.predict_proba(X)[:, 1]

    # 如果有 CNN，用它的概率替换（它看局部图块，precision 更高）
    if cnn is not None and _HAS_TORCH:
        from PIL import Image as _Im
        im = _Im.open(png).convert("RGBA")
        bg = _Im.new("RGBA", im.size, (255, 255, 255, 255))
        rgb_full = np.array(_Im.alpha_composite(bg, im).convert("RGB"))
        P = 64; half = P // 2
        patches = []
        for c in keep:
            cx = int(round((c["x1"] + c["x2"]) / 2))
            cy = int(round((c["y1"] + c["y2"]) / 2))
            p = np.full((P, P, 3), 255, dtype=np.uint8)
            x0, y0 = cx - half, cy - half
            sx0, sy0 = max(0, x0), max(0, y0)
            sx1, sy1 = min(rgb_full.shape[1], x0 + P), min(rgb_full.shape[0], y0 + P)
            if sx1 > sx0 and sy1 > sy0:
                p[sy0-y0:sy1-y0, sx0-x0:sx1-x0] = rgb_full[sy0:sy1, sx0:sx1]
            patches.append(p.transpose(2, 0, 1).astype(np.float32) / 255.0)
        pt = torch.tensor(np.stack(patches))
        with torch.no_grad():
            logits = cnn(pt).numpy()
        proba = 1.0 / (1.0 + np.exp(-logits))
    sel = [i for i, p in enumerate(proba) if p >= threshold]
    if not sel:
        return _empty()

    # 先预测类别，再按 Stuff/Thing 过滤
    Xs = X[sel]
    sems = sem_clf.predict(Xs)
    probas = proba[sel]

    filtered = []
    for i, (sid, pr) in enumerate(zip(sems, probas)):
        try:
            sub = to_submission_id(int(sid))
        except KeyError:
            continue
        is_stuff = sub >= 30          # 提交编号 30-34 = Stuff
        if stuff_only and not is_stuff:
            continue
        if (not is_stuff) and thing_conf > 0 and pr < thing_conf:
            continue
        filtered.append((i, int(sid)))
    if not filtered:
        return _empty()
    sel2 = [sel[i] for i, _ in filtered]
    sems2 = [sid for _, sid in filtered]

    # 长度过滤移到「合并之后」（GPT 建议：先合并再过滤，避免误杀能拼成长墙的短段）

    # 按类别分组做共线合并，减少图元数（控制 JSON 体积）
    from collections import defaultdict
    by_sid = defaultdict(list)
    for idx, sid in zip(sel2, sems2):
        c = keep[idx]
        by_sid[int(sid)].append({"x1": c["x1"], "y1": c["y1"], "x2": c["x2"], "y2": c["y2"],
                                 "rgb": (0, 0, 0)})
    records = []
    for sid, segs in by_sid.items():
        merged = merge_collinear(segs, angle_tol=2.0, dist_tol=3.0)
        for m in merged:
            records.append((sid, m["x1"], m["y1"], m["x2"], m["y2"]))

    # 关键：aggregate_instances 要求标准类别 1-35（1-30 Thing，31-35 Stuff）
    # 不能传提交编号 0-34，否则 Thing/Stuff 判断全错（GPT 2026-11-12 指出）
    # 合并之后再按最终线段长度过滤（回合 v4 口径：统一阈值）
    # 注：曾试过对 33/34 放宽到 10px，A/B 显示多 69 个图元但无新 TP、多 6 FP，已回退。
    if min_out_len > 0:
        records = [(sid, x1, y1, x2, y2) for (sid, x1, y1, x2, y2) in records
                   if math.hypot(x2 - x1, y2 - y1) >= min_out_len]
        if not records:
            return _empty()

    official = []
    for sid, *_ in records:
        try:
            official.append(to_official(int(sid)))
        except KeyError:
            official.append(35)
    inst_ids = aggregate_instances(
        [(a, b, c, d) for _, a, b, c, d in records], official, eps=12.0)

    SC = 100.0 / SIZE
    commands, args, lengths, ids, insts, rgbs, layers, widths = [], [], [], [], [], [], [], []
    for (sid, x1, y1, x2, y2), iid in zip(records, inst_ids):
        pts = []
        for t in (0.0, 1 / 3, 2 / 3, 1.0):
            pts.extend([round((x1 + (x2 - x1) * t) * SC, 4),
                        round((y1 + (y2 - y1) * t) * SC, 4)])
        try:
            s = to_submission_id(sid)
        except KeyError:
            s = 35
        commands.append(0); args.append(pts)
        lengths.append(round(math.hypot(x2 - x1, y2 - y1) * SC, 3))
        ids.append(s); insts.append(int(iid))
        rgbs.append([0, 0, 0]); layers.append(1); widths.append(1.0)

    return {"commands": commands, "args": args, "lengths": lengths,
            "semanticIds": ids, "instanceIds": insts,
            "width": 100, "height": 100, "obj_cts": [], "boxes": [],
            "rgb": rgbs, "layerIds": layers, "widths": widths}


def _empty():
    return {"commands": [], "args": [], "lengths": [], "semanticIds": [], "instanceIds": [],
            "width": 100, "height": 100, "obj_cts": [], "boxes": [],
            "rgb": [], "layerIds": [], "widths": []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png")
    ap.add_argument("--dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--outdir", default=str(ROOT / "results_line"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--stuff-only", action="store_true", help="只输出 Stuff 类（30-34）")
    ap.add_argument("--thing-conf", type=float, default=0.0, help="Thing 类的额外置信度门槛")
    ap.add_argument("--min-len", type=float, default=0.0, help="输出线段的最小长度（像素）")
    ap.add_argument("--use-cnn", action="store_true", help="用 CNN 局部图块分类器替代 RF 的二分类概率")
    ap.add_argument("--direct-wall", action="store_true", help="直接用 wall-vs-rest 分类器（v5 方案）")
    args = ap.parse_args()

    clf, sem_clf, cnn = load_models(use_cnn=args.use_cnn, direct_wall=args.direct_wall)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    if args.png:
        d = infer_one(Path(args.png), clf, sem_clf, args.threshold, args.stuff_only, args.thing_conf, args.min_len, cnn)
        out = Path(args.out) if args.out else outdir / (Path(args.png).stem + ".json")
        out.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        print(f"{out}  图元 {len(d['commands'])}")
        return
    if args.dir:
        files = sorted(Path(args.dir).glob("*.png"))
        for i, p in enumerate(files):
            d = infer_one(p, clf, sem_clf, args.threshold, args.stuff_only, args.thing_conf, args.min_len, cnn)
            (outdir / (p.stem + ".json")).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(files)}")
        print("完成 ->", outdir)
        return
    print("要么 --png，要么 --dir")


if __name__ == "__main__":
    main()
