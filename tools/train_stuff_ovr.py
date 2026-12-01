"""其他 Stuff 类的 one-vs-rest 直接分类器（GPT 建议的第 2 项）。

保持 v5 的 wall 完全不变，仅增量输出其他 Stuff 类的高置信图元。

用法：
    python3 tools/train_stuff_ovr.py --data data/line_cls/line_dataset.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# 原始 semantic-id -> 提交类别（Stuff 类）
STUFF_RAW = {
    2: 33,    # curtain wall
    33: 34,   # railing
    35: 31,   # parking spot
    34: 30,   # row chairs
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "line_cls" / "line_dataset.npz"))
    ap.add_argument("--out", default=str(ROOT / "models" / "stuff_ovr.pkl"))
    args = ap.parse_args()

    d = np.load(args.data)
    X, Y, S, G = d["X"], d["Y"], d["S"], d["G"]
    print(f"数据 {X.shape}")

    # 按图分组切分（避免同图泄漏）
    rng = np.random.RandomState(42)
    imgs = np.unique(G)
    rng.shuffle(imgs)
    n_tr = int(len(imgs) * 0.75)
    tr_imgs, va_imgs = set(imgs[:n_tr]), set(imgs[n_tr:])
    tr_mask = np.isin(G, list(tr_imgs))
    va_mask = ~tr_mask
    print(f"训练图 {len(tr_imgs)}，验证图 {len(va_imgs)}")

    models = {}
    for raw, sub in STUFF_RAW.items():
        # 正例：该类的候选；负例：不是该类（包括其他 Stuff）
        y = ((Y == 1) & (S == raw)).astype(np.int32)
        n_pos = int(y.sum())
        if n_pos < 100:
            print(f"  原始 {raw}（提交 {sub}）: 样本太少 {n_pos}，跳过")
            continue
        clf = RandomForestClassifier(n_estimators=40, max_depth=12, n_jobs=-1,
                                     random_state=42, class_weight="balanced")
        clf.fit(X[tr_mask], y[tr_mask])
        pred = clf.predict(X[va_mask])
        p, r, f, _ = precision_recall_fscore_support(
            y[va_mask], pred, average="binary", zero_division=0)
        print(f"  原始 {raw}（提交 {sub}）: 正例 {n_pos} 条, "
              f"验证 precision={p:.3f} recall={r:.3f} f1={f:.3f}")
        models[sub] = clf

    joblib.dump(models, args.out)
    print(f"\n模型 -> {args.out}（{len(models)} 个类）")


if __name__ == "__main__":
    main()
