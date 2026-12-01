"""语义分割小模型（U-Net）—— 先在本地验证可行性。

输入：RGB 256x256（降采样）
输出：36 类（0 背景 + 1-35 语义）
推理时上采样回 1000x1000。

用法：
    python3 src/train_seg.py --epochs 15
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
torch.backends.cudnn.enabled = False   # 国产卡 cuDNN 反向有 bug
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "seg"   # 可被 --data 覆盖
RES = 256
NCLS = 36


class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            # Identity 占位：保持和旧模型相同的层索引（旧模型此处是归一化层）
            nn.Conv2d(cin, cout, 3, padding=1), nn.Identity(), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.Identity(), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, ncls=NCLS, base=16):
        super().__init__()
        self.e1 = DoubleConv(3, base)
        self.e2 = DoubleConv(base, base * 2)
        self.e3 = DoubleConv(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(base*4, base*2, 3, padding=1))
        self.d2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(base*2, base, 3, padding=1))
        self.d1 = DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, ncls, 1)

    def forward(self, x):
        c1 = self.e1(x)
        c2 = self.e2(self.pool(c1))
        c3 = self.e3(self.pool(c2))
        u2 = self.d2(torch.cat([self.up2(c3), c2], 1).contiguous())
        u1 = self.d1(torch.cat([self.up1(u2), c1], 1).contiguous())
        return self.out(u1)


def load_split(data_dir=None):
    base = Path(data_dir) if data_dir else DATA
    imgs = sorted((base / "images").glob("*.png"))
    X, Y = [], []
    for p in imgs:
        rgb = Image.open(p).convert("RGB").resize((RES, RES), Image.BILINEAR)
        lab = Image.open(base / "labels" / p.name).resize((RES, RES), Image.NEAREST)
        X.append(np.array(rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0)
        arr = np.array(lab, dtype=np.int64)
        arr = np.clip(arr, 0, NCLS - 1)      # 防越界
        Y.append(arr)
    return np.stack(X), np.stack(Y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--data", default=None, help="数据目录（含 images/ 和 labels/）")
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    X, Y = load_split(args.data)
    print(f"数据: {X.shape}, 标签类别 {len(np.unique(Y))}, 标签最大值 {int(Y.max())}")
    assert Y.max() < NCLS, f"标签 {Y.max()} 超出 {NCLS} 类"
    n = len(X)
    split = int(n * 0.85)
    Xtr, Ytr = X[:split], Y[:split]
    Xva, Yva = X[split:], Y[split:]

    if torch.cuda.is_available():
        dev = torch.device("cuda")
    elif False:
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
    print("device:", dev)
    model = UNet().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    # 类别不平衡：背景权重大，语义像素权重更高
    w = torch.ones(NCLS, device=dev)
    w[0] = 0.3            # 背景
    w[1:] = 3.0           # 语义像素
    w[1] = 12.0           # wall（数据侧 id=1）严重欠采样，重点加权
    w[2] = 6.0            # 其他门窗类适当加权

    for ep in range(1, args.epochs + 1):
        model.train()
        idx = np.random.permutation(len(Xtr))
        tot = 0.0
        for i in range(0, len(idx), args.bs):
            b = idx[i:i + args.bs]
            xb = torch.tensor(Xtr[b], device=dev)
            yb = torch.tensor(Ytr[b], device=dev)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, weight=w)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss) * len(b)
        # 验证：语义像素准确率（忽略背景）。分批 + 边算边统计，不累积预测张量
        model.eval()
        hit_v = tot_v = 0
        with torch.no_grad():
            for bi in range(0, len(Xva), args.bs):
                xb = torch.tensor(Xva[bi:bi + args.bs], device=dev)
                pb = model(xb).argmax(1).cpu().numpy()
                yb = Yva[bi:bi + args.bs]
                m = yb > 0
                hit_v += int((pb[m] == yb[m]).sum())
                tot_v += int(m.sum())
        acc = hit_v / tot_v if tot_v else 0.0
        print(f"ep {ep:2d}  loss={tot/len(Xtr):.4f}  语义像素acc={acc:.3f}")

    out = ROOT / "models" / "unet_patch.pt"
    out.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), out)
    print("模型 ->", out)


if __name__ == "__main__":
    main()
