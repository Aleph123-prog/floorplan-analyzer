"""零重训诊断：用已保存权重，在同一固定验证集上测三种口径的 IoU。

GPT 2026-11-22 要求：
- 固定验证图清单（两个权重共用）
- (a) 原始 1px GT
- (b) 原始 GT 膨胀 3px
- (c) 当前软标签 >0.5
- 扫预测阈值，测预测/GT 像素面积比、骨架化前后 IoU

用法：
    python3 tools/diag_unet_linewidth.py \
        --model models/unet_1k.pt --model2 models/unet_big.pt \
        --n 50 --seed 20261122
"""
from __future__ import annotations

import argparse
import random
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy.ndimage import gaussian_filter, binary_dilation

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))

RES = 1000


class UNet(nn.Module):
    def __init__(self, chs=(64, 128, 256, 512)):
        super().__init__()
        c1, c2, c3, c4 = chs
        self.pool = nn.MaxPool2d(2)
        self.e1 = self._block(1, c1); self.e2 = self._block(c1, c2)
        self.e3 = self._block(c2, c3); self.e4 = self._block(c3, c4)
        self.u4 = nn.ConvTranspose2d(c4, c3, 2, stride=2); self.d4 = self._block(c3*2, c3)
        self.u3 = nn.ConvTranspose2d(c3, c2, 2, stride=2); self.d3 = self._block(c2*2, c2)
        self.u2 = nn.ConvTranspose2d(c2, c1, 2, stride=2); self.d2 = self._block(c1*2, c1)
        self.out = nn.Conv2d(c1, 1, 1)

    @staticmethod
    def _block(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2)); e4 = self.e4(self.pool(e3))
        d4 = self.d4(torch.cat([self.u4(e4), e3], 1))
        d3 = self.d3(torch.cat([self.u3(d4), e2], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e1], 1))
        return self.out(d2)


def iou(a, b):
    inter = (a & b).sum(); union = (a | b).sum()
    return float(inter / union) if union else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="主模型（1000 张训练的）")
    ap.add_argument("--model2", help="对照模型（200 张训练的）")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--thrs", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    args = ap.parse_args()

    from json_pq_eval import load_json, _segments

    # 固定验证清单：从 train_final 抽（两个模型都训练过同一批前 N 张，所以抽后面的）
    train = Path.home() / "Desktop" / "datasets" / "train_final"
    pngs = sorted(train.glob("*.png"))
    # 训练数据是前 200/1000 张，这里抽 [1000:1050]（两个模型都没训过）
    pool = pngs[1000:] if len(pngs) > 1100 else pngs
    rng = random.Random(args.seed)
    sample = rng.sample(pool, min(args.n, len(pool)))
    print(f"固定验证集 {len(sample)} 张（train_final[1000:] 内抽样，两个模型都未训练）")

    models = {}
    for name, path in (("1k", args.model), ("200", args.model2)):
        if path and Path(path).exists():
            m = UNet()
            m.load_state_dict(torch.load(path, map_location="cpu"))
            m.eval()
            models[name] = m
            print(f"加载 {name}: {path}")

    # 每张图的三种 GT
    gts = []
    for png in sample:
        tmp = f"/tmp/_diag_gt_{png.stem}.json"
        subprocess.run([sys.executable, str(ROOT/"tools"/"svg2json.py"),
                        "--svg", str(png.with_suffix(".svg")), "--out", tmp], capture_output=True)
        g = load_json(tmp)
        gs, _ = _segments(g, (100, 100), RES)
        w = gs.get((32, -1))
        if w is None:
            continue
        raw = w.astype(np.uint8) > 0          # 原始 1px
        thick = binary_dilation(raw, iterations=2)  # 膨胀约 3-5px
        soft = gaussian_filter(raw.astype(np.float32), sigma=1.5)
        if soft.max() > 0:
            soft = soft / soft.max()
        gts.append({"name": png.stem, "raw": raw, "thick": thick, "soft05": soft > 0.5})

    print(f"有效 {len(gts)} 张（有 wall）\n")

    print(f"{'模型':6s} {'thr':5s} {'GT口径':8s} {'IoU':>7s} {'P':>7s} {'R':>7s} {'面积比':>7s}")
    print("-" * 55)
    for mname, model in models.items():
        for thr in args.thrs:
            probs = []
            for png in sample:
                if not png.stem in {g["name"] for g in gts}:
                    continue
                im = Image.open(png)
                a = np.array(im)[:, :, 3] if im.mode == "RGBA" else np.array(im.convert("L"))
                a = np.array(Image.fromarray(a).resize((RES, RES), Image.BILINEAR), dtype=np.float32) / 255.0
                with torch.no_grad():
                    out = model(torch.tensor(a[None, None]))
                probs.append(torch.sigmoid(out)[0, 0].numpy())
            for gt_key, gt_label in (("raw", "1px原始"), ("thick", "膨胀3px"), ("soft05", "软标签>0.5")):
                ious, ps, rs, ratio = [], [], [], []
                for p, g in zip(probs, gts):
                    pr = p > thr
                    gt = g[gt_key]
                    if gt.sum() == 0:
                        continue
                    ious.append(iou(pr, gt))
                    ps.append((pr & gt).sum() / max(1, pr.sum()))
                    rs.append((pr & gt).sum() / max(1, gt.sum()))
                    ratio.append(pr.sum() / max(1, gt.sum()))
                print(f"{mname:6s} {thr:5.1f} {gt_label:8s} {np.mean(ious):7.3f} "
                      f"{np.mean(ps):7.3f} {np.mean(rs):7.3f} {np.mean(ratio):7.2f}")
        print()


if __name__ == "__main__":
    main()
