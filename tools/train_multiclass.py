"""训练 35 类线级分类器（LightGBM 或 sklearn）。

用法（云机）：
    python3 train_multiclass.py --data data/multiclass --out models/multiclass.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    args = ap.parse_args()

    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report, f1_score

    data = Path(args.data)
    X = np.load(data/"X.npy")
    y = np.load(data/"y.npy")
    print(f"X={X.shape}, y={y.shape}")
    print(f"类别数: {len(np.unique(y))}")

    # 保留 ignore（35），让模型学会「不属于任何物体」
    print(f"保留 ignore，共 {len(np.unique(y))} 类")

    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=args.val_ratio,
                                           random_state=20261130, stratify=y)
    print(f"训练 {len(Xtr)} / 验证 {len(Xva)}")

    print("\n训练 RandomForest（300 树）...", flush=True)
    clf = RandomForestClassifier(
        n_estimators=300, max_depth=None, min_samples_leaf=5,
        n_jobs=-1, random_state=20261130, verbose=0,
    )
    clf.fit(Xtr, ytr)

    yp = clf.predict(Xva)
    acc = (yp == yva).mean()
    f1m = f1_score(yva, yp, average="macro", zero_division=0)
    f1w = f1_score(yva, yp, average="weighted", zero_division=0)
    print(f"\n验证: acc={acc:.4f}, macro-F1={f1m:.4f}, weighted-F1={f1w:.4f}")

    # top 类
    from collections import Counter
    cnt = Counter(yva.tolist())
    print("\n验证集类别分布（Top 10）:")
    for k, v in cnt.most_common(10):
        print(f"  类{k}: {v}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"clf": clf, "classes": clf.classes_.tolist()}, f)
    print(f"\n已保存: {out}")


if __name__ == "__main__":
    main()
