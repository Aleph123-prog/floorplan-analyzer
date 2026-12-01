"""线级二分类器训练：判断候选线是不是评分图元。

输入：data/line_cls/line_dataset.npz（X 特征、Y 标签、S 语义）
输出：models/line_cls.pkl（二分类）+ models/line_sem.pkl（正例的 35 类分类）

用法：
    python3 tools/train_line_cls.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import classification_report, precision_recall_fscore_support  # noqa: E402

import joblib                                                 # noqa: E402


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "line_cls" / "line_dataset.npz"))
    args = ap.parse_args()
    npz = Path(args.data)
    d = np.load(npz)
    X, Y, S = d["X"], d["Y"], d["S"]
    print(f"数据: {X.shape}  正样本 {Y.sum()} ({Y.mean():.1%})  负样本 {(1-Y).sum()}")

    # 按原图分组切分（GPT 要求：避免同一张图的线同时进训练和验证）
    G = d["G"]
    img_ids = np.unique(G)
    rng = np.random.RandomState(42)
    val_imgs = set(rng.choice(img_ids, size=max(1, len(img_ids) // 4), replace=False).tolist())
    va_mask = np.array([g in val_imgs for g in G])
    tr_mask = ~va_mask
    Xtr, Ytr, Str = X[tr_mask], Y[tr_mask], S[tr_mask]
    Xva, Yva, Sva = X[va_mask], Y[va_mask], S[va_mask]
    print(f"按图切分：训练 {len(np.unique(G[tr_mask]))} 图 / {len(Ytr)} 线，"
          f"验证 {len(val_imgs)} 图 / {len(Yva)} 线")

    # 1) 二分类：是/不是评分图元
    clf = RandomForestClassifier(n_estimators=40, max_depth=12, n_jobs=-1, random_state=42,
                                 class_weight="balanced")
    clf.fit(Xtr, Ytr)
    pred = clf.predict(Xva)
    p, r, f1, _ = precision_recall_fscore_support(Yva, pred, average="binary")
    print(f"\n二分类（验证集）: precision={p:.3f} recall={r:.3f} f1={f1:.3f}")
    print(classification_report(Yva, pred, target_names=["非评分线", "评分图元"], digits=3))

    # 2) 正例的类别分类（35 类）
    mask = Ytr == 1
    sem_clf = RandomForestClassifier(n_estimators=40, max_depth=14, n_jobs=-1, random_state=42)
    sem_clf.fit(Xtr[mask], Str[mask])
    sem_pred = sem_clf.predict(Xva[Yva == 1])
    acc = (sem_pred == Sva[Yva == 1]).mean()
    print(f"正例类别分类（验证集）: top1 准确率={acc:.3f}")

    # 保存
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    joblib.dump(clf, models / "line_cls.pkl")
    joblib.dump(sem_clf, models / "line_sem.pkl")
    print(f"\n模型 -> {models}/line_cls.pkl, line_sem.pkl")

    # HGB 没有 feature_importances_，用 permutation importance（可选，跳过）


if __name__ == "__main__":
    main()
