"""分割推理：PNG -> U-Net 分割 -> 按类别矢量化 -> 提交 JSON。

和之前 infer.py 的区别：
  - 先做像素级分割，把「尺寸线/轴线/文字」判成背景，绕开"墙线 vs 尺寸线"的死结
  - 再在每类的 mask 上做骨架追踪提线段

用法：
    python3 src/infer_seg.py --png x.png --model models/unet_seg.pt --out results/x.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_seg import UNet, RES, NCLS            # noqa: E402
from vectorize2 import trace, load_alpha        # noqa: E402
from vectorize import merge_collinear           # noqa: E402
from id_map import to_submission_id, to_official  # noqa: E402
from aggregate_instances import aggregate_instances  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SIZE = 1000


def load_unet(path: Path, dev):
    m = UNet().to(dev)
    m.load_state_dict(torch.load(path, map_location=dev))
    m.eval()
    return m


@torch.no_grad()
def segment(model, png_path: Path, dev, res=RES) -> np.ndarray:
    """返回 1000x1000 的类别图（0=背景，1-35）。"""
    im = Image.open(png_path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    rgb = Image.alpha_composite(bg, im).convert("RGB").resize((res, res), Image.BILINEAR)
    x = torch.tensor(np.array(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0)[None].to(dev)
    logits = model(x)
    pred = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
    out = Image.fromarray(pred).resize((SIZE, SIZE), Image.NEAREST)
    return np.array(out)


def mask_to_segments(mask: np.ndarray, min_len=15.0, min_pixels=30):
    """mask -> 线段列表。

    直接用骨架的相邻像素对当线段：位置就是真实像素坐标，没有拟合误差。
    线段数会变多，但精度最高（对 1px 线的 IoU 最友好）。
    """
    from skimage.morphology import skeletonize
    if mask.sum() < min_pixels:
        return []
    sk = skeletonize(mask)
    ys, xs = np.nonzero(sk)
    pts = set(zip(ys.tolist(), xs.tolist()))
    segs = []
    for (y, x) in pts:
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            nb = (y + dy, x + dx)
            if nb in pts:
                segs.append((float(x), float(y), float(nb[1]), float(nb[0])))
    # 合并共线（不然一条长墙会变成几十段短段）
    tmp = [{"x1": a, "y1": b, "x2": c, "y2": d, "rgb": (0, 0, 0)} for a, b, c, d in segs]
    merged = merge_collinear(tmp, angle_tol=2.0, dist_tol=3.0)
    return [(m["x1"], m["y1"], m["x2"], m["y2"]) for m in merged]


def infer_one(png_path: Path, model, dev, res=RES):
    cls_map = segment(model, png_path, dev, res)
    # 1) 先收集所有 (数据侧 sid, 线段)
    records = []
    for sid in range(1, NCLS):
        mask = cls_map == sid
        if mask.sum() < 30:
            continue
        segs = mask_to_segments(mask)
        if not segs:
            continue
        tmp = [{"x1": a, "y1": b, "x2": c, "y2": d, "rgb": (0, 0, 0)}
               for a, b, c, d in segs]
        merged = merge_collinear(tmp, angle_tol=4.0, dist_tol=8.0)
        for m in merged:
            records.append((sid, m["x1"], m["y1"], m["x2"], m["y2"]))

    if not records:
        return _empty()

    # 2) 实例聚合：Thing 按空间邻近聚簇，Stuff 恒为 -1
    official = []
    for sid, *_ in records:
        try:
            official.append(to_official(sid))
        except KeyError:
            official.append(35)
    inst_ids = aggregate_instances(
        [(x1, y1, x2, y2) for _, x1, y1, x2, y2 in records], official, eps=15.0)

    # 3) 输出
    commands, args, lengths, sems, insts, rgbs, layers, widths = [], [], [], [], [], [], [], []
    for (sid, x1, y1, x2, y2), iid in zip(records, inst_ids):
        # 官方口径：args 坐标与 SVG viewBox 一致（0-100），而像素是 0-1000
        SCALE = 100.0 / SIZE
        pts = []
        for t in (0.0, 1 / 3, 2 / 3, 1.0):
            pts.extend([round((x1 + (x2 - x1) * t) * SCALE, 4),
                        round((y1 + (y2 - y1) * t) * SCALE, 4)])
        # 必须映射：数据侧编号和官方表不一致（1=wall 而官方 wall=33）
        # 不映射会导致 wall 被当成 Thing（class<30）而因无实例号被跳过
        try:
            sem_id = to_submission_id(sid)
        except KeyError:
            sem_id = 35
        commands.append(0)
        args.append(pts)
        lengths.append(round(math.hypot(x2 - x1, y2 - y1) / SIZE * 100, 3))
        sems.append(sem_id)
        insts.append(int(iid))
        rgbs.append([0, 0, 0])
        layers.append(1)
        widths.append(1.0)

    return {"commands": commands, "args": args, "lengths": lengths,
            "semanticIds": sems, "instanceIds": insts,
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
    ap.add_argument("--model", default=str(ROOT / "models" / "unet_seg.pt"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--outdir", default=str(ROOT / "results"))
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_unet(Path(args.model), dev)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.png:
        d = infer_one(Path(args.png), model, dev)
        out = Path(args.out) if args.out else outdir / (Path(args.png).stem + ".json")
        out.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        print(f"{out}  图元 {len(d['commands'])} 条")
        return
    if args.dir:
        files = sorted(Path(args.dir).glob("*.png"))
        for i, p in enumerate(files):
            d = infer_one(p, model, dev)
            (outdir / (p.stem + ".json")).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(files)}")
        print("完成 ->", outdir)
        return
    print("要么 --png，要么 --dir")


if __name__ == "__main__":
    main()
