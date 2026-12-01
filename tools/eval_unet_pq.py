"""验证云端 U-Net 模型：热图 → 矢量化 → PQ，对比 v5。

关键（GPT 反复强调）：像素 IoU ≠ PQ，必须走完整链路。

用法：
    python3 tools/eval_unet_pq.py --model models/unet_big.pt --n 25 --seed 99999
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))

RES = 1000


class UNet(nn.Module):
    """和 train_unet_gpu.py 里一致（train 时已用这套）。"""

    def __init__(self, chs=(64, 128, 256, 512)):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT/"models"/"unet_big.pt"))
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=99999)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--clf-thr", type=float, default=0.6)
    args = ap.parse_args()

    from PIL import Image
    import random
    import subprocess
    from json_pq_eval import load_json, evaluate
    from vectorize2 import vectorize2
    from infer_line import load_models, featurize
    from vectorize import parallel_feature

    dev = Path.home() / "Desktop" / "datasets" / "test_final"
    pngs = sorted(dev.glob("*.png"))
    rng = random.Random(args.seed)
    sample = rng.sample(pngs, min(args.n, len(pngs)))
    print(f"验证 {len(sample)} 张（seed={args.seed}）")

    model = UNet()
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.eval()
    # v5 的 wall 分类器
    clf, sem_clf, _ = load_models(direct_wall=True)
    print("v5 分类器已加载")
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")

    # 统计
    tp = fp = fn = 0.0
    sum_iou = 0.0
    n_empty = 0
    for i, png in enumerate(sample, 1):
        # 1. U-Net 预测
        im = Image.open(png)
        a = np.array(im)[:, :, 3] if im.mode == "RGBA" else np.array(im.convert("L"))
        a = np.array(Image.fromarray(a).resize((RES, RES), Image.BILINEAR), dtype=np.float32) / 255.0
        with torch.no_grad():
            out = model(torch.tensor(a[None, None]))
        prob = torch.sigmoid(out)[0, 0].numpy()

        # 2. 热图 → 临时 PNG。
        # 关键修正（GPT 2026-11-21）：
        #   a) 保留原图 RGB（v5 分类器用 RGB/亮度特征，全黑会失配）
        #   b) 二值化阈值按 --thr 显式控制（vectorize2 固定 alpha>30，
        #      原写法 prob*255 意味着实际阈值≈0.118，--thr 完全没用）
        hot = (prob >= args.thr).astype(np.uint8) * 255
        tmp_png = Path("/tmp") / f"_unet_{png.stem}.png"
        src_rgb = np.array(im.convert("RGB"))
        if src_rgb.shape[:2] != (RES, RES):
            from PIL import Image as _Im
            src_rgb = np.array(_Im.fromarray(src_rgb).resize((RES, RES), _Im.BILINEAR))
        rgba = np.zeros((RES, RES, 4), dtype=np.uint8)
        rgba[:, :, :3] = src_rgb
        rgba[:, :, 3] = hot
        Image.fromarray(rgba, "RGBA").save(tmp_png)

        # 3. 走 v5 的完整管线（vectorize2 → 特征 → wall 分类器）
        cands = vectorize2(str(tmp_png), min_len=3.0)
        pred = {"commands": [], "args": [], "semanticIds": [], "instanceIds": []}
        if cands:
            feats, keep = [], []
            for c in cands:
                par = parallel_feature(np.array(Image.open(png))[:,:,3], {
                    "x1": c["x1"], "y1": c["y1"], "x2": c["x2"], "y2": c["y2"]}) or 0.0
                feats.append(featurize(c["x1"], c["y1"], c["x2"], c["y2"],
                                       c.get("rgb", (0,0,0)), parallel=float(par)))
                keep.append(c)
            X = np.array(feats, dtype=np.float32)
            proba = clf.predict_proba(X)[:, 1]
            sel = [i for i, pr in enumerate(proba) if pr >= args.clf_thr]
            # v5 后处理：共线合并 + 长度过滤（GPT 指出我漏了）
            from infer_line import merge_collinear
            # merge_collinear 期望完整 dict（含 rgb）
            segs_sel = [dict(keep[i]) for i in sel]
            segs_sel = merge_collinear(segs_sel, angle_tol=2.0, dist_tol=3.0)
            segs_sel = [sd for sd in segs_sel
                        if np.hypot(sd["x2"]-sd["x1"], sd["y2"]-sd["y1"]) >= 50.0]
            for sd in segs_sel:
                x1, y1, x2, y2 = sd["x1"], sd["y1"], sd["x2"], sd["y2"]
                pred["commands"].append(0)
                # args 是二维（每个图元 8 个坐标）
                pred["args"].append([x1/10, y1/10, x1/10, y1/10,
                                     x2/10, y2/10, x2/10, y2/10])
                pred["semanticIds"].append(32)
                pred["instanceIds"].append(-1)
        if not pred["commands"]:
            n_empty += 1

        # 5. 真值
        svg = png.with_suffix(".svg")
        tmp = f"/tmp/_unet_pq_{png.stem}.json"
        subprocess.run([sys.executable, str(ROOT/"tools"/"svg2json.py"),
                        "--svg", str(svg), "--out", tmp], capture_output=True)
        gt = load_json(tmp)
        try:
            r = evaluate(gt, pred, (100, 100), RES)
            tp += r["TP"]; fp += r["FP"]; fn += r["FN"]
            sum_iou += r.get("sum_iou", 0.0)
        except Exception as e:
            print(f"  {png.stem}: 评估失败 {e}")

    # 修正确 PQ 公式（GPT 指出我用错了分母）
    denom = tp + 0.5 * (fp + fn)
    pq = (sum_iou / denom) if denom else 0
    print(f"\n=== U-Net 矢量化 PQ（{len(sample)} 张）===")
    print(f"TP={tp:.0f}  FP={fp:.0f}  FN={fn:.0f}")
    print(f"PQ = {pq*100:.3f}%   (v5 = 2.630%)")
    print(f"空预测 {n_empty} 张")


if __name__ == "__main__":
    main()
