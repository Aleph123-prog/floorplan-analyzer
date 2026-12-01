"""1000 全分辨率轻量线热图 U-Net（CPU 可跑）。

背景：
- 512 分辨率已验证不可行（GT 往返 IoU 只剩 0.323）
- 论文（Raster-to-Vector）证明「预测线段/junction」方向可行
- 目标：在 1000×1000 原图上预测"墙线像素热图"，替代骨架化

设计：
- 输入 1000×1000 单通道（alpha 掩码）
- 输出 1000×1000 单通道（线置信度）
- 轻量：通道数 1/4，总参数约 5-8 万
- CPU 友好：纯 Conv+ReLU+BN（BN 在 CPU 上没问题）

用法：
    python3 tools/train_line_unet.py --limit 200 --epochs 10 --test-speed
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

torch.backends.cudnn.enabled = False

RES = 1000


class LightUNet(nn.Module):
    """轻量 U-Net：3 层下采样 + 3 层上采样，通道 16/32/64。"""

    def __init__(self):
        super().__init__()
        # encoder
        self.e1 = self._block(1, 16)
        self.e2 = self._block(16, 32)
        self.e3 = self._block(32, 64)
        self.pool = nn.MaxPool2d(2)
        # decoder
        self.u3 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.d3 = self._block(64, 32)
        self.u2 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.d2 = self._block(32, 16)
        self.out = nn.Conv2d(16, 1, 1)  # 输出 logits，配合 BCEWithLogitsLoss

    @staticmethod
    def _block(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        e1 = self.e1(x)                    # 1000
        e2 = self.e2(self.pool(e1))        # 500
        e3 = self.e3(self.pool(e2))        # 250
        d3 = self.d3(torch.cat([self.u3(e3), e2], 1))   # 500
        d2 = self.d2(torch.cat([self.u2(d3), e1], 1))   # 1000, 16ch
        return self.out(d2)


def make_target(png: Path, svg: Path) -> np.ndarray:
    """从同名 SVG 的 wall（raw semantic-id=1 → 提交 32）生成真值热图。

    关键修正（GPT 2026-11-18 指出）：原版用 skeletonize(alpha) 当目标，
    等于只教模型复现输入骨架，学不到「哪些是被标注的 wall」。
    """
    import subprocess
    from scipy.ndimage import gaussian_filter
    from line_match import rasterize_segments
    sys.path.insert(0, str(ROOT / "src"))
    from json_pq_eval import load_json, _segments

    tmp = "/tmp/_unet_gt.json"
    subprocess.run([sys.executable, str(ROOT / "tools" / "svg2json.py"),
                    "--svg", str(svg), "--out", tmp], capture_output=True)
    g = load_json(tmp)
    gs, _ = _segments(g, (100, 100), RES)
    wall = gs.get((32, -1))
    if wall is None:
        return np.zeros((RES, RES), dtype=np.float32)
    soft = gaussian_filter(wall.astype(np.float32), sigma=1.5)
    if soft.max() > 0:
        soft = soft / soft.max()
    return soft


def load_pair(png: Path):
    im = Image.open(png)
    a = np.array(im)[:, :, 3] if im.mode == "RGBA" else np.array(im.convert("L"))
    a = np.array(Image.fromarray(a).resize((RES, RES), Image.BILINEAR), dtype=np.float32) / 255.0
    tgt = make_target(png, png.with_suffix(".svg"))
    return a[None, :, :], tgt[None, :, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "Desktop" / "datasets" / "train_final"))
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--test-speed", action="store_true", help="只测速，不训练")
    args = ap.parse_args()

    files = sorted(Path(args.data).glob("*.png"))[: args.limit]
    print(f"数据 {len(files)} 张，分辨率 {RES}")

    model = LightUNet()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数: {n_params:,}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    if args.test_speed:
        print("\n=== 测速（2 张图）===")
        batch = [files[0], files[1]]
        X = torch.tensor(np.stack([load_pair(f)[0] for f in batch]))
        Y = torch.tensor(np.stack([load_pair(f)[1] for f in batch]))
        t0 = time.time()
        out = model(X)
        pos_w = torch.tensor([5.0])
        bce = F.binary_cross_entropy_with_logits(out, Y, pos_weight=pos_w)
        p = torch.sigmoid(out)
        dice = 1 - (2 * (p * Y).sum() + 1) / (p.sum() + Y.sum() + 1)
        loss = bce + 0.5 * dice
        opt.zero_grad(); loss.backward(); opt.step()
        dt = time.time() - t0
        print(f"  1 个 batch（2 张）前向+反向: {dt:.1f}s")
        print(f"  估算每 epoch（{len(files)} 张 / bs={args.bs}）: {dt * len(files) / args.bs / 60:.1f} 分钟")
        print(f"  估算 {args.epochs} epoch: {dt * len(files) / args.bs * args.epochs / 3600:.1f} 小时")
        return

    print("\n=== 训练 ===")
    best = 1e9
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        t0 = time.time()
        perm = np.random.RandomState(ep).permutation(len(files))
        for i in range(0, len(perm), args.bs):
            idx = perm[i:i + args.bs]
            X = torch.tensor(np.stack([load_pair(files[j])[0] for j in idx]))
            Y = torch.tensor(np.stack([load_pair(files[j])[1] for j in idx]))
            out = model(X)
            # BCE + Dice，正样本加权（线占 ~1.4%，不加权会全预测负）
            pos_w = torch.tensor([5.0])
            bce = F.binary_cross_entropy_with_logits(out, Y, pos_weight=pos_w)
            p = torch.sigmoid(out)
            inter = (p * Y).sum()
            dice = 1 - (2 * inter + 1) / (p.sum() + Y.sum() + 1)
            loss = bce + 0.5 * dice
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        print(f"ep {ep:2d}  loss={tot/len(files):.5f}  {time.time()-t0:.0f}s", flush=True)
        if tot / len(files) < best:
            best = tot / len(files)
            torch.save(model.state_dict(), ROOT / "models" / "line_unet_1000.pt")

    print(f"\n最佳 loss={best:.5f}，模型 -> models/line_unet_1000.pt")


if __name__ == "__main__":
    main()
