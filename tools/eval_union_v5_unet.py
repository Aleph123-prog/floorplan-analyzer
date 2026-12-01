"""v5 + U-Net 候选并集实验（零重训）。

思路：
1. v5 的候选线（从 PNG alpha 骨架化）
2. U-Net 的候选线（从热图 PNG 矢量化）
3. 合并（去重：位置+方向接近的合并）
4. 用 v5 分类器统一筛选
5. PQ

对照组：
- v5 only
- U-Net only
- 并集

用法：
    python3 tools/eval_union_v5_unet.py --n 200 --seed 20261121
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


def dedup_merge(segs, angle_tol=3.0, dist_tol=5.0, len_ratio=0.3):
    """合并位置+方向接近的线段（简单版）。"""
    if not segs:
        return []
    used = [False] * len(segs)
    out = []
    for i, s in enumerate(segs):
        if used[i]:
            continue
        used[i] = True
        group = [s]
        for j in range(i + 1, len(segs)):
            if used[j]:
                continue
            t = segs[j]
            # 中心点距离
            c1 = ((s["x1"]+s["x2"])/2, (s["y1"]+s["y2"])/2)
            c2 = ((t["x1"]+t["x2"])/2, (t["y1"]+t["y2"])/2)
            d = np.hypot(c1[0]-c2[0], c1[1]-c2[1])
            if d > 50:  # 中心点超过 50px 不合并
                continue
            # 方向
            a1 = np.arctan2(s["y2"]-s["y1"], s["x2"]-s["x1"])
            a2 = np.arctan2(t["y2"]-t["y1"], t["x2"]-t["x1"])
            da = abs((a1 - a2 + np.pi) % (2*np.pi) - np.pi)
            if da > np.radians(angle_tol):
                continue
            used[j] = True
            group.append(t)
        # 取最长的
        best = max(group, key=lambda g: np.hypot(g["x2"]-g["x1"], g["y2"]-g["y1"]))
        out.append(best)
    return out


def unet_line_cands(png, model, thr=0.5):
    """U-Net 热图 → 候选线。"""
    from PIL import Image
    from vectorize2 import vectorize2

    im = Image.open(png)
    a = np.array(im)[:, :, 3] if im.mode == "RGBA" else np.array(im.convert("L"))
    a = np.array(Image.fromarray(a).resize((RES, RES), Image.BILINEAR), dtype=np.float32) / 255.0
    with torch.no_grad():
        prob = torch.sigmoid(model(torch.tensor(a[None, None])))[0, 0].numpy()
    hot = (prob >= thr).astype(np.uint8) * 255
    tmp = Path("/tmp") / f"_un_{png.stem}.png"
    src_rgb = np.array(im.convert("RGB"))
    if src_rgb.shape[:2] != (RES, RES):
        src_rgb = np.array(Image.fromarray(src_rgb).resize((RES, RES), Image.BILINEAR))
    rgba = np.zeros((RES, RES, 4), dtype=np.uint8)
    rgba[:, :, :3] = src_rgb; rgba[:, :, 3] = hot
    Image.fromarray(rgba, "RGBA").save(tmp)
    return vectorize2(str(tmp), min_len=3.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261121)
    ap.add_argument("--unet-thr", type=float, default=0.7)
    ap.add_argument("--clf-thr", type=float, default=0.6)
    ap.add_argument("--model", default=str(ROOT/"models"/"unet_1k.pt"))
    args = ap.parse_args()

    from PIL import Image
    from json_pq_eval import load_json, evaluate
    from infer_line import load_models, infer_one, featurize, merge_collinear
    from vectorize import parallel_feature
    from vectorize2 import vectorize2

    test = Path.home() / "Desktop" / "datasets" / "test_final"
    pngs = sorted(test.glob("*.png"))
    rng = random.Random(args.seed)
    sample = rng.sample(pngs, min(args.n, len(pngs)))
    print(f"样本 {len(sample)} 张（seed={args.seed}）", flush=True)

    model = UNet()
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.eval()
    clf, sem_clf, _ = load_models(direct_wall=True)

    def classify_and_build(cands, png):
        """用 v5 分类器筛候选，返回 pred JSON。"""
        if not cands:
            return {"commands": [], "args": [], "semanticIds": [], "instanceIds": []}
        alpha = np.array(Image.open(png))[:, :, 3] if Image.open(png).mode == "RGBA" else np.array(Image.open(png).convert("L"))
        feats, keep = [], []
        for c in cands:
            par = parallel_feature(alpha, {"x1": c["x1"], "y1": c["y1"],
                                           "x2": c["x2"], "y2": c["y2"]}) or 0.0
            feats.append(featurize(c["x1"], c["y1"], c["x2"], c["y2"],
                                   c.get("rgb", (0, 0, 0)), parallel=float(par)))
            keep.append(c)
        X = np.array(feats, dtype=np.float32)
        proba = clf.predict_proba(X)[:, 1]
        sel = [i for i, pr in enumerate(proba) if pr >= args.clf_thr]
        segs = [dict(keep[i]) for i in sel]
        segs = merge_collinear(segs, angle_tol=2.0, dist_tol=3.0)
        segs = [s for s in segs if np.hypot(s["x2"]-s["x1"], s["y2"]-s["y1"]) >= 50.0]
        pred = {"commands": [], "args": [], "semanticIds": [], "instanceIds": []}
        for s in segs:
            pred["commands"].append(0)
            pred["args"].append([s["x1"]/10, s["y1"]/10, s["x1"]/10, s["y1"]/10,
                                 s["x2"]/10, s["y2"]/10, s["x2"]/10, s["y2"]/10])
            pred["semanticIds"].append(32); pred["instanceIds"].append(-1)
        return pred

    res = {"v5": [0,0,0,0.0], "unet": [0,0,0,0.0], "union": [0,0,0,0.0]}
    for i, png in enumerate(sample, 1):
        tmp = f"/tmp/_u_gt_{png.stem}.json"
        subprocess.run([sys.executable, str(ROOT/"tools"/"svg2json.py"),
                        "--svg", str(png.with_suffix(".svg")), "--out", tmp], capture_output=True)
        gt = load_json(tmp)

        # v5
        p5 = infer_one(png, clf, sem_clf, threshold=0.6, stuff_only=True, min_out_len=50.0)

        # U-Net
        uc = unet_line_cands(png, model, args.unet_thr)
        pu = classify_and_build(uc, png)

        # 并集
        vc = vectorize2(str(png), min_len=3.0)
        allc = (vc or []) + (uc or [])
        # 不做 dedup（20 张测试显示 dedup 会破坏线段）
        # 重复线段由 merge_collinear 在后处理里合并
        pn = classify_and_build(allc, png)

        for key, p in (("v5", p5), ("unet", pu), ("union", pn)):
            r = evaluate(gt, p, (100, 100), RES)
            res[key][0] += r["TP"]; res[key][1] += r["FP"]
            res[key][2] += r["FN"]; res[key][3] += r["sum_iou"]

        if i % 25 == 0:
            print(f"  {i}/{len(sample)}", flush=True)

    print(f"\n{'版本':8s} {'TP':>5s} {'FP':>5s} {'FN':>5s} {'PQ':>8s}")
    print("-" * 35)
    for key in ("v5", "unet", "union"):
        tp, fp, fn, si = res[key]
        den = tp + 0.5*(fp+fn)
        pq = si/den*100 if den else 0
        print(f"{key:8s} {tp:5.0f} {fp:5.0f} {fn:5.0f} {pq:7.3f}%")


if __name__ == "__main__":
    main()
