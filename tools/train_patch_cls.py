"""CNN 局部图块二分类器训练（2026-11-14）。

输入 64x64 RGB 图块，输出「是不是评分图元」。
小 CNN（约 30 万参数），CPU 也能训练。

用法：
    python3 tools/train_patch_cls.py --epochs 15
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# 国产卡兼容：关 cuDNN
torch.backends.cudnn.enabled = False

PATCH = 64


class PatchCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),   # 32
            nn.Conv2d(24, 48, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),  # 16
            nn.Conv2d(48, 96, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),  # 8
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(96, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.fc(self.conv(x)).squeeze(1)


def load_split(data_dir: Path):
    X, Y = [], []
    for label, sub in ((1, "pos"), (0, "neg")):
        for p in sorted((data_dir / sub).glob("*.png")):
            im = Image.open(p).convert("RGB").resize((PATCH, PATCH))
            X.append(np.array(im, dtype=np.float32).transpose(2, 0, 1) / 255.0)
            Y.append(label)
    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.int64)
    return X, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "patch_cls"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    X, Y = load_split(Path(args.data))
    print(f"数据: {X.shape}, 正 {Y.sum()} ({Y.mean():.1%})")

    # 按图 ID 分组切分（文件名前缀是图 stem）
    # 简化：随机切分（图块已按图分组生成，这里先随机，正式版再改）
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(X))
    n_tr = int(len(X) * 0.8)
    tr, va = idx[:n_tr], idx[n_tr:]
    Xtr, Ytr = X[tr], Y[tr]
    Xva, Yva = X[va], Y[va]

    dev = torch.device("cpu")
    model = PatchCNN().to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数: {n_params}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(Xtr))
        tot = 0.0
        for i in range(0, len(perm), args.bs):
            b = perm[i:i + args.bs]
            xb = torch.tensor(Xtr[b], device=dev)
            yb = torch.tensor(Ytr[b], dtype=torch.float32, device=dev)
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, yb)
            opt.zero_grad()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(b)

        # 验证
        model.eval()
        correct = total = 0
        tp = fp = fn = 0
        with torch.no_grad():
            for i in range(0, len(Xva), 256):
                xb = torch.tensor(Xva[i:i + 256], device=dev)
                pb = (model(xb) > 0).long().numpy()
                yb = Yva[i:i + 256]
                correct += int((pb == yb).sum()); total += len(yb)
                tp += int(((pb == 1) & (yb == 1)).sum())
                fp += int(((pb == 1) & (yb == 0)).sum())
                fn += int(((pb == 0) & (yb == 1)).sum())
        acc = correct / max(1, total)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        print(f"ep {ep:2d}  loss={tot/len(Xtr):.4f}  acc={acc:.3f}  "
              f"precision={prec:.3f}  recall={rec:.3f}", flush=True)
        if acc > best_acc:
            best_acc = acc
            out = ROOT / "models" / "patch_cls.pt"
            out.parent.mkdir(exist_ok=True)
            torch.save(model.state_dict(), out)

    print(f"\n最佳 acc={best_acc:.3f}，模型 -> {ROOT / 'models' / 'patch_cls.pt'}")


if __name__ == "__main__":
    main()
