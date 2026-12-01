"""最终推理：几何用整图骨架（完整），语义用分割投票（分类）。

为什么这样：
  - 把图元塞进「分割区域」会切断线（区域外的部分被丢），IoU 掉到 0.16
  - 整图骨架能保留所有线（理论上限 0.554）
  - 分割只用来给每条线段"投票"决定类别，不参与几何裁剪

管线：
  1. 整图 alpha -> 骨架 -> 提取全部线段（vectorize2）
  2. U-Net 分割 -> 1000x1000 类别图
  3. 每条线段沿其采样点，看落在哪个类别区域，取多数票
  4. 类别映射 -> 实例聚合 -> JSON（坐标 /10）
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_seg import UNet, NCLS                    # noqa: E402
from vectorize2 import vectorize2                    # noqa: E402
from hatch import hatch_mask, is_hatch_segment        # noqa: E402
from id_map import to_submission_id                  # noqa: E402
from aggregate_instances import aggregate_instances  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SIZE = 1000


def load_unet(path: Path, dev):
    m = UNet().to(dev)
    m.load_state_dict(torch.load(path, map_location=dev))
    m.eval()
    return m


@torch.no_grad()
def segment(model, rgb_np, dev, res=256, bg_bias=4.0, canvas=256):
    """整图推理：与训练口径一致（整图 resize 到 256）。

    注意：patch 训练方案在 BI-V100 上跑不了（.cuda() 死锁），
    当前模型是整图 256 训的，推理必须用同样的 256，否则是反向 domain shift。
    """
    P = res
    n = canvas // P
    im = Image.fromarray(rgb_np).resize((canvas, canvas), Image.BILINEAR)
    arr = np.array(im, dtype=np.float32) / 255.0
    out = np.zeros((canvas, canvas), dtype=np.uint8)
    for r in range(n):
        for c in range(n):
            tile = arr[r*P:(r+1)*P, c*P:(c+1)*P]
            x = torch.tensor(tile.transpose(2, 0, 1))[None].to(dev)
            logits = model(x)[0]
            if bg_bias:
                logits[0] = logits[0] - bg_bias
            prob = torch.softmax(logits, dim=0)
            pred = prob.argmax(0)
            conf = prob.max(0).values
            pred = torch.where(conf >= 0.5, pred, torch.zeros_like(pred))
            out[r*P:(r+1)*P, c*P:(c+1)*P] = pred.cpu().numpy().astype(np.uint8)
    return np.array(Image.fromarray(out).resize((SIZE, SIZE), Image.NEAREST))


def vote_class(cls_map, x1, y1, x2, y2, n=9, rad=4):
    """沿线段采样投票；落在背景时向周围 rad 像素找最近的类别。"""
    votes = Counter()
    H, W = cls_map.shape
    for i in range(n):
        t = i / (n - 1)
        x = int(round(x1 + (x2 - x1) * t))
        y = int(round(y1 + (y2 - y1) * t))
        if not (0 <= y < H and 0 <= x < W):
            continue
        c = int(cls_map[y, x])
        if c == 0:
            # 邻域找最近的类别
            y0, y1c = max(0, y - rad), min(H, y + rad + 1)
            x0, x1c = max(0, x - rad), min(W, x + rad + 1)
            win = cls_map[y0:y1c, x0:x1c]
            nz = win[win > 0]
            if nz.size:
                c = int(Counter(nz.tolist()).most_common(1)[0][0])
        if c > 0:
            votes[c] += 1
    return votes.most_common(1)[0][0] if votes else 0


def infer_one(png_path: Path, model, dev):
    im = Image.open(png_path).convert("RGBA")
    arr = np.array(im)
    alpha = arr[:, :, 3] > 30
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    flat = np.array(Image.alpha_composite(bg, im).convert("RGB"))

    # 1) 纯几何：整图骨架提取全部线段
    segs = vectorize2(str(png_path), min_len=3.0)

    # 1.5) 排除 hatch（填充图案）里的线段
    hm = hatch_mask(alpha)
    segs = [s for s in segs if not is_hatch_segment(s["x1"], s["y1"], s["x2"], s["y2"], hm)]

    # 2) 语义：分割投票
    cls_map = segment(model, flat, dev, bg_bias=4.0)

    records = []
    for s in segs:
        c = vote_class(cls_map, s["x1"], s["y1"], s["x2"], s["y2"])
        records.append((c, s["x1"], s["y1"], s["x2"], s["y2"]))

    if not records:
        return _empty()

    official = []
    for c, *_ in records:
        try:
            official.append(to_submission_id(c))
        except KeyError:
            official.append(35)
    inst_ids = aggregate_instances([(x1, y1, x2, y2) for _, x1, y1, x2, y2 in records],
                                   official, eps=12.0)

    SC = 100.0 / SIZE
    BIAS = 0.09      # 实测最优补偿（骨架+取整的系统偏差）
    commands, args, lengths, sems, insts, rgbs, layers, widths = [], [], [], [], [], [], [], []
    for (c, x1, y1, x2, y2), iid in zip(records, inst_ids):
        pts = []
        for t in (0.0, 1 / 3, 2 / 3, 1.0):
            pts.extend([round((x1 + (x2 - x1) * t) * SC + BIAS, 4),
                        round((y1 + (y2 - y1) * t) * SC + BIAS, 4)])
        try:
            sem = to_submission_id(c)
        except KeyError:
            sem = 35
        commands.append(0); args.append(pts)
        lengths.append(round(math.hypot(x2 - x1, y2 - y1) * SC, 3))
        sems.append(sem); insts.append(int(iid))
        rgbs.append([0, 0, 0]); layers.append(1); widths.append(1.0)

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
    ap.add_argument("--model", default=str(ROOT / "models" / "unet_patch.pt"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--outdir", default=str(ROOT / "results"))
    args = ap.parse_args()

    dev = torch.device("cpu")
    model = load_unet(Path(args.model), dev)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    if args.png:
        d = infer_one(Path(args.png), model, dev)
        out = Path(args.out) if args.out else outdir / (Path(args.png).stem + ".json")
        out.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        print(f"{out}  图元 {len(d['commands'])}")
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
