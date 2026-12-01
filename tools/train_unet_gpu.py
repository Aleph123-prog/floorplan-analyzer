"""U-Net 训练（GPU 版，适配 RTX 4060 8GB）。

相比 macOS 版的关键改动：
1. 自动检测 CUDA，有就用 GPU
2. 支持更大模型（通道 32/64/128/256）
3. AMP（混合精度）省显存
4. 1000×1000 全分辨率（不缩放，512 已验证不行）
5. 每 epoch 报二值 wall 的 IoU/PR（用于早停，不只看 loss）
6. 梯度累积（小显存也能用大 batch）

用法（在 4060 机器上）：
    python3 tools/train_unet_gpu.py \
        --data data/unet_data \
        --epochs 60 --bs 4 --accum 2 \
        --channels 32 64 128 256 \
        --amp
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RES = 1000


class UNet(nn.Module):
    """可配置通道数的 U-Net（全分辨率，无 512 下采样回归）。"""

    def __init__(self, chs=(32, 64, 128, 256)):
        super().__init__()
        c1, c2, c3, c4 = chs
        self.pool = nn.MaxPool2d(2)
        self.e1 = self._block(1, c1)
        self.e2 = self._block(c1, c2)
        self.e3 = self._block(c2, c3)
        self.e4 = self._block(c3, c4)
        self.u4 = nn.ConvTranspose2d(c4, c3, 2, stride=2)
        self.d4 = self._block(c3 * 2, c3)
        self.u3 = nn.ConvTranspose2d(c3, c2, 2, stride=2)
        self.d3 = self._block(c2 * 2, c2)
        self.u2 = nn.ConvTranspose2d(c2, c1, 2, stride=2)
        self.d2 = self._block(c1 * 2, c1)
        self.out = nn.Conv2d(c1, 1, 1)

    @staticmethod
    def _block(cin, cout):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        d4 = self.d4(torch.cat([self.u4(e4), e3], 1))
        d3 = self.d3(torch.cat([self.u3(d4), e2], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e1], 1))
        return self.out(d2)


def calc_metrics(prob, gt, thr=0.5):
    """二值 wall 的 PR/IoU。"""
    pred = prob > thr
    g = gt > 0.5
    tp = float((pred & g).sum())
    fp = float((pred & ~g).sum())
    fn = float((~pred & g).sum())
    iou = tp / max(1.0, tp + fp + fn)
    p = tp / max(1.0, tp + fp)
    r = tp / max(1.0, tp + fn)
    return iou, p, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="含 X.npy/Y.npy 的目录")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=4, help="GPU batch（4060 8GB 建议 2-4）")
    ap.add_argument("--accum", type=int, default=1, help="梯度累积步数")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos-weight", type=float, default=5.0)
    ap.add_argument("--channels", type=int, nargs=4, default=[32, 64, 128, 256])
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--amp", action="store_true", help="混合精度（省显存）")
    ap.add_argument("--out", default="models/unet_gpu.pt")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {dev}", flush=True)
    if dev == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"显存: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)

    X = np.load(Path(args.data) / "X.npy", mmap_mode="r")
    Y = np.load(Path(args.data) / "Y.npy", mmap_mode="r")
    n = len(X)
    n_val = max(1, int(n * args.val_ratio))
    tr, va = np.arange(n_val, n), np.arange(0, n_val)
    print(f"数据 {n}（训练 {len(tr)}，验证 {len(va)}），分辨率 {RES}", flush=True)

    model = UNet(tuple(args.channels)).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"模型参数: {nparam:,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and dev == "cuda")
    pos_w = torch.tensor([args.pos_weight], device=dev)

    def batch(idx):
        xb = torch.tensor(np.asarray(X[idx], dtype=np.float32), device=dev)[:, None]
        yb = torch.tensor(np.asarray(Y[idx], dtype=np.float32), device=dev)[:, None]
        return xb, yb

    best = {"iou": -1, "metric_only": True}
    history = []
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = np.random.RandomState(ep).permutation(len(tr))
        tot, t0 = 0.0, time.time()
        opt.zero_grad()
        for i in range(0, len(perm), args.bs):
            idx = tr[perm[i:i + args.bs]]
            xb, yb = batch(idx)
            with torch.cuda.amp.autocast(enabled=args.amp and dev == "cuda"):
                out = model(xb)
                bce = F.binary_cross_entropy_with_logits(out, yb, pos_weight=pos_w)
                p = torch.sigmoid(out)
                dice = 1 - (2 * (p * yb).sum() + 1) / (p.sum() + yb.sum() + 1)
                loss = (bce + 0.5 * dice) / args.accum
            scaler.scale(loss).backward()
            if ((i // args.bs) + 1) % args.accum == 0:
                scaler.step(opt); scaler.update(); opt.zero_grad()
            tot += float(loss.detach()) * args.accum * len(idx)
        sched.step()

        # 验证：报二值 wall 的 IoU/PR（不是只看 loss）
        model.eval()
        vt, viou, vp, vr, vn = 0.0, 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for i in range(0, len(va), args.bs):
                idx = va[i:i + args.bs]
                xb, yb = batch(idx)
                out = model(xb)
                bce = F.binary_cross_entropy_with_logits(out, yb, pos_weight=pos_w)
                p = torch.sigmoid(out)
                dice = 1 - (2 * (p * yb).sum() + 1) / (p.sum() + yb.sum() + 1)
                vt += float(bce + 0.5 * dice) * len(idx)
                for k in range(len(idx)):
                    iou, pr, rc = calc_metrics(p[k, 0].cpu().numpy(), yb[k, 0].cpu().numpy())
                    viou += iou; vp += pr; vr += rc
                vn += len(idx)
        viou, vp, vr = viou / vn, vp / vn, vr / vn
        rec = {"epoch": ep, "train": tot / len(tr), "val": vt / vn,
               "val_iou": viou, "val_p": vp, "val_r": vr, "sec": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"ep {ep:3d}  train={rec['train']:.4f}  val={rec['val']:.4f}  "
              f"IoU={viou:.3f}  P={vp:.3f}  R={vr:.3f}  {rec['sec']}s", flush=True)
        if viou > best["iou"]:
            best = {"iou": viou, "epoch": ep, "p": vp, "r": vr}
            torch.save(model.state_dict(), args.out)
            print(f"  -> 保存（IoU {viou:.3f}）", flush=True)

    Path(args.out + ".history.json").write_text(json.dumps(history, indent=2))
    print(f"\n最佳 IoU={best['iou']:.3f} (ep {best.get('epoch')})，模型 -> {args.out}")


if __name__ == "__main__":
    main()
