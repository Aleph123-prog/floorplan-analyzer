"""U-Net 的正确评估（GPT 要求的口径）。

修正两个错误：
  1. 用原始二值 SVG wall（不是高斯模糊热图 >0.5）
  2. 训练/验证按原图切分（不重叠）

用法：
    python3 tools/eval_unet_proper.py --model models/line_unet_1000.pt --n 20
"""
from __future__ import annotations
import argparse, subprocess, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
from train_line_unet import LightUNet, load_pair, RES
from json_pq_eval import load_json, _segments


def gt_wall_binary(png: Path):
    """原始二值 SVG wall 掩码（1000px），这是唯一正确的评估真值。"""
    tmp = "/tmp/_eval_gt.json"
    subprocess.run([sys.executable, str(ROOT/"tools"/"svg2json.py"),
                    "--svg", str(png.with_suffix(".svg")), "--out", tmp], check=True,
                   capture_output=True)
    g = load_json(tmp)
    gs, _ = _segments(g, (100, 100), RES)
    w = gs.get((32, -1))
    return None if w is None else w.astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT/"models"/"line_unet_1000.pt"))
    ap.add_argument("--n", type=int, default=20)
    args = ap.parse_args()

    model = LightUNet()
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.eval()

    # 验证集：取 train_final 的第 50-70 张（训练用的是前 50 张）
    files = sorted(Path.home().glob("Desktop/datasets/train_final/*.png"))[50:50+args.n]
    print(f"验证图 {len(files)} 张（train_final[50:70]，与训练用的 [0:50] 不重叠）\n")
    print(f"{'图':10s} {'GT像素':>7s} {'阈值':>5s} {'TP':>7s} {'FP':>8s} {'FN':>7s} {'IoU':>6s} {'P':>6s} {'R':>6s}")

    for th in (0.5, 0.7, 0.9):
        ious, ps, rs = [], [], []
        for png in files:
            if not png.with_suffix(".svg").exists(): continue
            gt = gt_wall_binary(png)
            if gt is None or gt.sum() == 0: continue
            X, _ = load_pair(png)
            with torch.no_grad():
                prob = torch.sigmoid(model(torch.tensor(X[None])))[0,0].numpy()
            pred = prob > th
            tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
            iou = tp / max(1, tp+fp+fn); p = tp/max(1,tp+fp); r = tp/max(1,tp+fn)
            ious.append(iou); ps.append(p); rs.append(r)
            if th == 0.5:
                print(f"{png.stem:10s} {int(gt.sum()):7d} {th:5.1f} {tp:7d} {fp:8d} {fn:7d} {iou:6.3f} {p:6.3f} {r:6.3f}")
        print(f"  阈值 {th}: 平均 IoU={np.mean(ious):.3f}  P={np.mean(ps):.3f}  R={np.mean(rs):.3f}  ({len(ious)} 张)\n")


if __name__ == "__main__":
    main()
