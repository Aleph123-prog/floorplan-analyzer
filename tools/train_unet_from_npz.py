"""从预生成数据训练 U-Net（内存安全版）。

用法：
    python3 tools/train_unet_from_npz.py --epochs 15 --bs 2
"""
from __future__ import annotations
import argparse, gc, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from train_line_unet import LightUNet, RES

torch.backends.cudnn.enabled = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT/"data"/"unet_data"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pos-weight", type=float, default=5.0)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    args = ap.parse_args()

    data_dir = Path(args.data)
    X = np.load(data_dir / "X.npy", mmap_mode="r")   # 真 mmap
    Y = np.load(data_dir / "Y.npy", mmap_mode="r")
    print(f"X type: {type(X).__name__}, is memmap: {isinstance(X, np.memmap)}")
    n = len(X)
    n_val = max(1, int(n * args.val_ratio))
    tr_idx = np.arange(n_val, n)          # 前 n_val 张做验证
    va_idx = np.arange(0, n_val)
    print(f"数据 {n} 张（训练 {len(tr_idx)}，验证 {len(va_idx)}），分辨率 {RES}")

    model = LightUNet()
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    pos_w = torch.tensor([args.pos_weight])

    def batch(idx):
        # X[idx] 是 (bs, 1000, 1000)，需要加 channel 维 -> (bs, 1, 1000, 1000)
        xb = torch.from_numpy(np.asarray(X[idx], dtype=np.float32)[:, None, :, :])
        yb = torch.from_numpy(np.asarray(Y[idx], dtype=np.float32)[:, None, :, :])
        return xb, yb

    best = 1e9
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = np.random.RandomState(ep).permutation(len(tr_idx))
        tot, t0 = 0.0, time.time()
        for i in range(0, len(perm), args.bs):
            idx = tr_idx[perm[i:i+args.bs]]
            xb, yb = batch(idx)
            out = model(xb)
            bce = F.binary_cross_entropy_with_logits(out, yb, pos_weight=pos_w)
            p = torch.sigmoid(out)
            dice = 1 - (2*(p*yb).sum()+1)/(p.sum()+yb.sum()+1)
            loss = bce + 0.5*dice
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(idx)
            del xb, yb, out, loss
            gc.collect()
        # 验证
        model.eval()
        vt, vn = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(va_idx), args.bs):
                idx = va_idx[i:i+args.bs]
                xb, yb = batch(idx)
                out = model(xb)
                bce = F.binary_cross_entropy_with_logits(out, yb, pos_weight=pos_w)
                p = torch.sigmoid(out)
                dice = 1 - (2*(p*yb).sum()+1)/(p.sum()+yb.sum()+1)
                vt += float((bce+0.5*dice)) * len(idx); vn += len(idx)
                del xb, yb, out
        print(f"ep {ep:2d}  train={tot/len(tr_idx):.4f}  val={vt/vn:.4f}  {time.time()-t0:.0f}s", flush=True)
        if vt/vn < best:
            best = vt/vn
            torch.save(model.state_dict(), ROOT/"models"/"line_unet_1000.pt")
    print(f"\n最佳 val={best:.4f}")


if __name__ == "__main__":
    main()
