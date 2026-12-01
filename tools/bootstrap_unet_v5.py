"""U-Net vs v5 的配对 bootstrap（按图重采样）。

GPT 2026-11-21 要求：
- 每张图记录两版本的 TP/FP/FN/ΣIoU
- 按图配对重采样 3000 次
- 每次先汇总计数和 ΣIoU，再算 PQ 差值（不是平均逐图 PQ）
- 报点估计、95% 区间、多少图 U-Net 更好/更差

用法：
    python3 tools/bootstrap_unet_v5.py --n 200 --seed 20261121 --boot 3000
"""
from __future__ import annotations

import argparse
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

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


def unet_pred(png, model, clf, thr=0.5):
    from PIL import Image
    from json_pq_eval import load_json
    from vectorize2 import vectorize2
    from infer_line import featurize, merge_collinear
    from vectorize import parallel_feature

    im = Image.open(png)
    a = np.array(im)[:, :, 3] if im.mode == "RGBA" else np.array(im.convert("L"))
    a = np.array(Image.fromarray(a).resize((RES, RES), Image.BILINEAR), dtype=np.float32) / 255.0
    with torch.no_grad():
        prob = torch.sigmoid(model(torch.tensor(a[None, None])))[0, 0].numpy()
    hot = (prob >= thr).astype(np.uint8) * 255
    tmp = Path("/tmp") / f"_boot_{png.stem}.png"
    src_rgb = np.array(im.convert("RGB"))
    if src_rgb.shape[:2] != (RES, RES):
        src_rgb = np.array(Image.fromarray(src_rgb).resize((RES, RES), Image.BILINEAR))
    rgba = np.zeros((RES, RES, 4), dtype=np.uint8)
    rgba[:, :, :3] = src_rgb; rgba[:, :, 3] = hot
    Image.fromarray(rgba, "RGBA").save(tmp)

    cands = vectorize2(str(tmp), min_len=3.0)
    pred = {"commands": [], "args": [], "semanticIds": [], "instanceIds": []}
    if cands:
        feats, keep = [], []
        alpha = np.array(im)[:, :, 3] if im.mode == "RGBA" else np.array(im.convert("L"))
        for c in cands:
            par = parallel_feature(alpha, {"x1": c["x1"], "y1": c["y1"],
                                           "x2": c["x2"], "y2": c["y2"]}) or 0.0
            feats.append(featurize(c["x1"], c["y1"], c["x2"], c["y2"],
                                   c.get("rgb", (0, 0, 0)), parallel=float(par)))
            keep.append(c)
        X = np.array(feats, dtype=np.float32)
        proba = clf.predict_proba(X)[:, 1]
        sel = [i for i, pr in enumerate(proba) if pr >= 0.6]
        segs = [dict(keep[i]) for i in sel]
        segs = merge_collinear(segs, angle_tol=2.0, dist_tol=3.0)
        segs = [s for s in segs if np.hypot(s["x2"]-s["x1"], s["y2"]-s["y1"]) >= 50.0]
        for s in segs:
            x1, y1, x2, y2 = s["x1"], s["y1"], s["x2"], s["y2"]
            pred["commands"].append(0)
            pred["args"].append([x1/10, y1/10, x1/10, y1/10, x2/10, y2/10, x2/10, y2/10])
            pred["semanticIds"].append(32); pred["instanceIds"].append(-1)
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261121)
    ap.add_argument("--boot", type=int, default=3000)
    ap.add_argument("--unet", default=str(ROOT/"models"/"unet_big.pt"))
    args = ap.parse_args()

    from PIL import Image
    from json_pq_eval import load_json, evaluate
    from infer_line import load_models, infer_one

    test = Path.home() / "Desktop" / "datasets" / "test_final"
    pngs = sorted(test.glob("*.png"))
    rng = random.Random(args.seed)
    sample = rng.sample(pngs, min(args.n, len(pngs)))
    print(f"样本 {len(sample)} 张（seed={args.seed}）")

    model = UNet()
    model.load_state_dict(torch.load(args.unet, map_location="cpu"))
    model.eval()
    clf, sem_clf, _ = load_models(direct_wall=True)

    # 逐图记录
    rows = []
    for i, png in enumerate(sample, 1):
        tmp = f"/tmp/_boot_gt_{png.stem}.json"
        subprocess.run([sys.executable, str(ROOT/"tools"/"svg2json.py"),
                        "--svg", str(png.with_suffix(".svg")), "--out", tmp], capture_output=True)
        gt = load_json(tmp)
        p5 = infer_one(png, clf, sem_clf, threshold=0.6, stuff_only=True, min_out_len=50.0)
        r5 = evaluate(gt, p5, (100, 100), RES)
        pu = unet_pred(png, model, clf)
        ru = evaluate(gt, pu, (100, 100), RES)
        rows.append({"name": png.stem,
                     "v5": (r5["TP"], r5["FP"], r5["FN"], r5["sum_iou"]),
                     "unet": (ru["TP"], ru["FP"], ru["FN"], ru["sum_iou"])})
        if i % 25 == 0:
            print(f"  {i}/{len(sample)}", flush=True)

    def pq(tp, fp, fn, si):
        d = tp + 0.5*(fp+fn)
        return si/d if d else 0.0

    def agg(idx):
        tv = [0,0,0,0.0]; tu = [0,0,0,0.0]
        for j in idx:
            for k in range(3): tv[k] += rows[j]["v5"][k]; tu[k] += rows[j]["unet"][k]
            tv[3] += rows[j]["v5"][3]; tu[3] += rows[j]["unet"][3]
        return pq(*tv), pq(*tu)

    p5, pu = agg(range(len(rows)))
    print(f"\n点估计: v5={p5*100:.3f}%  U-Net={pu*100:.3f}%  差={((pu-p5)*100):+.3f}pp")

    # 逐图胜负
    win = sum(1 for r in rows if pq(*r["unet"]) > pq(*r["v5"]))
    lose = sum(1 for r in rows if pq(*r["unet"]) < pq(*r["v5"]))
    tie = len(rows) - win - lose
    print(f"逐图: U-Net 更好 {win} / 更差 {lose} / 持平 {tie}")

    # 配对 bootstrap
    brng = random.Random(42)
    diffs = []
    for _ in range(args.boot):
        idx = [brng.randrange(len(rows)) for _ in range(len(rows))]
        a, b = agg(idx)
        diffs.append((b - a) * 100)
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"\n配对 bootstrap（{args.boot} 次）:")
    print(f"  均值 {diffs.mean():+.3f}pp")
    print(f"  95% 区间 [{lo:+.3f}, {hi:+.3f}]pp")
    print(f"  跨 0? {'是（不显著）' if lo <= 0 <= hi else '否（显著）'}")


if __name__ == "__main__":
    main()
