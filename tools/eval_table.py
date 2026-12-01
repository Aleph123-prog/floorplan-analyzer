"""表格检测的 COCO AP50/AP75 评估（官方 evaluate.py 缺失时的替代实现）。

按 README_版面.md 的规则：
- 按 image_id + category_id 分组
- 预测框与真值框算 IoU
- 一个预测最多匹配一个真值，一个真值最多被匹配一次
- IoU ≥ 阈值 → TP；无合格真值可匹配 → FP；未匹配真值 → FN
- AP = PR 曲线下面积（COCO 101 点插值）

用法：
    python3 tools/eval_table.py --gt annotations/test.json --pred results_table_test
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def iou(b1, b2):
    """bbox = [x, y, w, h]"""
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ax2, ay2 = x1 + w1, y1 + h1
    bx2, by2 = x2 + w2, y2 + h2
    iw = max(0.0, min(ax2, bx2) - max(x1, x2))
    ih = max(0.0, min(ay2, by2) - max(y1, y2))
    inter = iw * ih
    union = w1 * h1 + w2 * h2 - inter
    return inter / union if union > 0 else 0.0


def evaluate(gt_data, pred_list, iou_thr):
    """返回每个类别的 AP（101 点插值）。"""
    # GT 按 (image_id, category_id) 分组
    gt_by = defaultdict(list)
    for a in gt_data["annotations"]:
        gt_by[(a["image_id"], a["category_id"])].append(a)
    # 预测按类别收集
    pred_by = defaultdict(list)
    for a in pred_list:
        pred_by[a["category_id"]].append(a)

    results = {}
    for cid in sorted(set(a["category_id"] for a in gt_data["annotations"])):
        preds = sorted(pred_by.get(cid, []), key=lambda x: -x["score"])
        n_gt = sum(len(v) for k, v in gt_by.items() if k[1] == cid)
        if n_gt == 0:
            results[cid] = None
            continue

        used = set()
        tp_flags = []
        for p in preds:
            key = (p["image_id"], cid)
            best_iou, best_idx = 0.0, -1
            for j, g in enumerate(gt_by.get(key, [])):
                if (key, j) in used:
                    continue
                v = iou(p["bbox"], g["bbox"])
                if v > best_iou:
                    best_iou, best_idx = v, j
            if best_iou >= iou_thr and best_idx >= 0:
                used.add((key, best_idx))
                tp_flags.append(0)  # 0 = TP
            else:
                tp_flags.append(1)  # 1 = FP

        # 累积 TP/FP → PR 曲线
        tps, fps = 0, 0
        recs, precs = [], []
        for f in tp_flags:
            if f == 0: tps += 1
            else: fps += 1
            recs.append(tps / n_gt)
            precs.append(tps / max(1, tps + fps))

        # 101 点插值
        ap = 0.0
        for t in [i / 100 for i in range(101)]:
            pi = max([precs[k] for k in range(len(recs)) if recs[k] >= t], default=0.0)
            ap += pi / 101
        results[cid] = {"AP": ap, "n_gt": n_gt, "n_pred": len(preds),
                        "TP": sum(1 for f in tp_flags if f == 0)}

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True, help="预测 JSON 目录或单个 JSON")
    args = ap.parse_args()

    gt = json.loads(Path(args.gt).read_text())
    pred_path = Path(args.pred)
    if pred_path.is_dir():
        preds = []
        for f in sorted(pred_path.glob("*.json")):
            d = json.loads(f.read_text())
            preds.extend(d.get("annotations", []))
    else:
        preds = json.loads(pred_path.read_text()).get("annotations", [])

    names = {c["id"]: c["name"] for c in gt["categories"]}
    for thr, label in ((0.5, "AP50"), (0.75, "AP75")):
        res = evaluate(gt, preds, thr)
        valid = [v["AP"] for v in res.values() if v]
        mAP = sum(valid) / len(valid) if valid else 0
        print(f"\n=== {label} (IoU≥{thr}) ===")
        for cid, v in res.items():
            if v is None:
                print(f"  {names[cid]:8s}: 无 GT")
            else:
                print(f"  {names[cid]:8s}: AP={v['AP']:.3f}  GT={v['n_gt']:5d}  预测={v['n_pred']:5d}  TP={v['TP']}")
        print(f"  mAP 平均: {mAP:.3f}")


if __name__ == "__main__":
    main()
