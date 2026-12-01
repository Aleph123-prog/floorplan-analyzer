"""后处理：用 256 分割的语义区域 + 原图 1000px 的真实像素，提精细线段。

思路（不依赖分辨率）：
  1. U-Net 在 256x256 上分割，给出"每块区域是什么类别"（语义对，几何粗）
  2. 把类别图上采样到 1000x1000，得到语义区域
  3. 在原图 1000x1000 上，只保留「落在对应类别区域内」的不透明像素
  4. 对这些像素做骨架追踪 -> 线段（几何精度 = 原始分辨率）

这样几何精度不再受 256 限制，只受区域划分精度限制。

用法：
    python3 src/refine_seg.py --png x.png --model models/unet_seg.pt --out x.json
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
from train_seg import UNet, RES, NCLS           # noqa: E402
from vectorize2 import trace                    # noqa: E402
from vectorize import merge_collinear           # noqa: E402
from id_map import to_submission_id             # noqa: E402
from aggregate_instances import aggregate_instances  # noqa: E402
from skimage.morphology import skeletonize      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SIZE = 1000


def load_unet(path: Path, dev):
    m = UNet().to(dev)
    m.load_state_dict(torch.load(path, map_location=dev))
    m.eval()
    return m


@torch.no_grad()
def segment(model, rgb_np, dev, res=256):
    x = torch.tensor(rgb_np.transpose(2, 0, 1), dtype=torch.float32)[None].to(dev) / 255.0
    x = torch.nn.functional.interpolate(x, size=(res, res), mode="bilinear", align_corners=False)
    pred = model(x).argmax(1)[0].cpu().numpy().astype(np.uint8)
    return np.array(Image.fromarray(pred).resize((SIZE, SIZE), Image.NEAREST))


def segments_from_pixels(alpha_mask, min_len=3.0):
    """像素级：骨架的相邻像素对直接当线段，零拟合误差。"""
    sk = skeletonize(alpha_mask.astype(bool))
    ys, xs = np.nonzero(sk)
    pts = set(zip(ys.tolist(), xs.tolist()))
    segs = []
    for (y, x) in pts:
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            nb = (y + dy, x + dx)
            if nb in pts:
                segs.append({"x1": float(x), "y1": float(y), "x2": float(nb[1]), "y2": float(nb[0]),
                             "rgb": (0, 0, 0)})
    # 合并同向短线（减少图元数，但不改变位置）
    return merge_collinear(segs, angle_tol=1.5, dist_tol=2.0)


def infer_refined(png_path: Path, model, dev):
    im = Image.open(png_path).convert("RGBA")
    arr = np.array(im)
    alpha = arr[:, :, 3] > 8      # 放宽阈值，抗锯齿边缘也算
    rgb = arr[:, :, :3]
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    flat = np.array(Image.alpha_composite(bg, im).convert("RGB"))

    cls_map = segment(model, flat, dev, getattr(args_ref, "res", 256) if False else 256)

    records = []
    for sid in range(1, NCLS):
        region = cls_map == sid
        if region.sum() < 50:
            continue
        # 该类别区域内的真实像素
        pixels = alpha & region
        if pixels.sum() < 20:
            continue
        # 稍微膨胀区域，让断线接上
        from scipy import ndimage
        grown = ndimage.binary_dilation(region, iterations=3)
        pixels = alpha & grown
        segs = segments_from_pixels(pixels, min_len=3.0)
        for s in segs:
            records.append((sid, s["x1"], s["y1"], s["x2"], s["y2"]))

    if not records:
        return _empty()

    official = []
    for sid, *_ in records:
        try:
            official.append(to_submission_id(sid))
        except KeyError:
            official.append(35)
    inst_ids = aggregate_instances([(x1, y1, x2, y2) for _, x1, y1, x2, y2 in records],
                                   official, eps=12.0)

    commands, args, lengths, sems, insts, rgbs, layers, widths = [], [], [], [], [], [], [], []
    for (sid, x1, y1, x2, y2), iid in zip(records, inst_ids):
        # 坐标必须与 viewBox 一致（0-100），像素是 0-1000
        SC = 100.0 / SIZE
        pts = []
        for t in (0.0, 1 / 3, 2 / 3, 1.0):
            pts.extend([round((x1 + (x2 - x1) * t) * SC, 4),
                        round((y1 + (y2 - y1) * t) * SC, 4)])
        try:
            sem = to_submission_id(sid)
        except KeyError:
            sem = 35
        commands.append(0); args.append(pts)
        lengths.append(round(math.hypot(x2 - x1, y2 - y1) / SIZE * 100, 3))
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
    ap.add_argument("--png", required=True)
    ap.add_argument("--model", default=str(ROOT / "models" / "unet_seg.pt"))
    ap.add_argument("--out", default="/tmp/refined.json")
    ap.add_argument("--res", type=int, default=256, help="分割输入分辨率，要和模型训练时一致")
    args = ap.parse_args()

    dev = torch.device("cpu")
    model = load_unet(Path(args.model), dev)
    d = infer_refined(Path(args.png), model, dev)
    Path(args.out).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    print(f"{args.out}  图元 {len(d['commands'])}")


if __name__ == "__main__":
    main()
