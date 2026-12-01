#!/usr/bin/env python3
"""Approximate PQ/SQ/RQ from two four-field vector JSON files."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment


FIELDS = ("semanticIds", "instanceIds", "commands", "args")
IGNORE_ID = 35
THING_CLASS_COUNT = 30
MATCH_THRESHOLD = 0.5


def load_json(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    missing = [field for field in FIELDS if field not in data]
    if missing:
        raise ValueError(f"{path}: missing fields: {', '.join(missing)}")
    n = len(data["commands"])
    if any(len(data[field]) != n for field in FIELDS):
        raise ValueError(f"{path}: four field lengths must match")
    for semantic_id, instance_id, command, coordinates in zip(*(data[k] for k in FIELDS)):
        if command not in (0, 1, 2, 3):
            raise ValueError(f"{path}: unsupported command {command}")
        if len(coordinates) != 8 or not all(math.isfinite(float(x)) for x in coordinates):
            raise ValueError(f"{path}: each args row must contain eight finite numbers")
        if not isinstance(semantic_id, int) or not 0 <= semantic_id <= IGNORE_ID:
            raise ValueError(f"{path}: invalid semantic ID {semantic_id}")
        if not isinstance(instance_id, int) or instance_id < -1:
            raise ValueError(f"{path}: invalid instance ID {instance_id}")
    return {field: data[field] for field in FIELDS}


def _segments(data, canvas_size, raster_size):
    sx = raster_size / canvas_size[0]
    sy = raster_size / canvas_size[1]
    segments = defaultdict(lambda: np.zeros((raster_size, raster_size), dtype=bool))
    skipped = 0
    for class_id, instance_id, command, coords in zip(*(data[k] for k in FIELDS)):
        if class_id == IGNORE_ID:
            skipped += 1
            continue
        if class_id < THING_CLASS_COUNT:
            if instance_id == -1:
                skipped += 1
                continue
            key = (class_id, instance_id)
        else:
            key = (class_id, -1)
        points = [(coords[i] * sx, coords[i + 1] * sy) for i in range(0, 8, 2)]
        image = Image.new("1", (raster_size, raster_size), 0)
        draw = ImageDraw.Draw(image)
        if command in (0, 1):
            draw.line(points, fill=1, width=1, joint="curve")
        else:
            xs, ys = zip(*points)
            draw.ellipse((min(xs), min(ys), max(xs), max(ys)), outline=1, width=1)
        segments[key] |= np.asarray(image, dtype=bool)
    return segments, skipped


def _metrics(tp, fp, fn, iou_sum):
    denominator = tp + 0.5 * (fp + fn)
    return {
        "PQ": iou_sum / denominator if denominator else 0.0,
        "SQ": iou_sum / tp if tp else 0.0,
        "RQ": tp / denominator if denominator else 0.0,
    }


def evaluate(gt, pred, canvas_size=(100, 100), raster_size=1000):
    """Match same-class segments one-to-one at IoU > 0.5."""
    if min(*canvas_size, raster_size) <= 0:
        raise ValueError("canvas size and raster size must be positive")
    gt_segments, skipped_gt = _segments(gt, canvas_size, raster_size)
    pred_segments, skipped_pred = _segments(pred, canvas_size, raster_size)
    classes = sorted({key[0] for key in gt_segments} | {key[0] for key in pred_segments})
    totals = {"TP": 0, "FP": 0, "FN": 0, "sum_iou": 0.0}
    per_class = {}

    for class_id in classes:
        gt_masks = [mask for (label, _), mask in gt_segments.items() if label == class_id]
        pred_masks = [mask for (label, _), mask in pred_segments.items() if label == class_id]
        matches = []
        if gt_masks and pred_masks:
            ious = np.zeros((len(gt_masks), len(pred_masks)), dtype=float)
            for i, gt_mask in enumerate(gt_masks):
                for j, pred_mask in enumerate(pred_masks):
                    union = np.count_nonzero(gt_mask | pred_mask)
                    if union:
                        ious[i, j] = np.count_nonzero(gt_mask & pred_mask) / union
            # Zero weight for ineligible pairs; dummy rows/columns permit unmatched segments.
            eligible = np.where(ious > MATCH_THRESHOLD, ious, 0.0)
            size = len(gt_masks) + len(pred_masks)
            weights = np.zeros((size, size), dtype=float)
            weights[:len(gt_masks), :len(pred_masks)] = eligible
            rows, cols = linear_sum_assignment(weights, maximize=True)
            matches = [ious[i, j] for i, j in zip(rows, cols)
                       if i < len(gt_masks) and j < len(pred_masks) and ious[i, j] > MATCH_THRESHOLD]
        tp = len(matches)
        fp = len(pred_masks) - tp
        fn = len(gt_masks) - tp
        iou_sum = float(sum(matches))
        per_class[class_id] = {"TP": tp, "FP": fp, "FN": fn,
                               "sum_iou": iou_sum, **_metrics(tp, fp, fn, iou_sum)}
        for key, value in (("TP", tp), ("FP", fp), ("FN", fn), ("sum_iou", iou_sum)):
            totals[key] += value

    micro = _metrics(totals["TP"], totals["FP"], totals["FN"], totals["sum_iou"])
    macro = {name: float(np.mean([row[name] for row in per_class.values()])) if classes else 0.0
             for name in ("PQ", "SQ", "RQ")}
    return {**totals, "micro": micro, "macro": macro, "per_class": per_class,
            "skipped_gt": skipped_gt, "skipped_pred": skipped_pred}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gt_json", type=Path, help="ground-truth JSON")
    parser.add_argument("pred_json", type=Path, help="prediction JSON")
    parser.add_argument("--canvas-width", type=float, default=100)
    parser.add_argument("--canvas-height", type=float, default=100)
    parser.add_argument("--raster-size", type=int, default=1000)
    args = parser.parse_args()
    result = evaluate(load_json(args.gt_json), load_json(args.pred_json),
                      (args.canvas_width, args.canvas_height), args.raster_size)
    print(f"TP={result['TP']} FP={result['FP']} FN={result['FN']}; "
          f"skipped GT/pred primitives={result['skipped_gt']}/{result['skipped_pred']}")
    for label in ("micro", "macro"):
        values = result[label]
        print(f"{label}: PQ={values['PQ'] * 100:.3f}% "
              f"SQ={values['SQ'] * 100:.3f}% RQ={values['RQ'] * 100:.3f}%")
    for class_id, row in result["per_class"].items():
        print(f"class {class_id:02d}: TP={row['TP']} FP={row['FP']} FN={row['FN']} "
              f"PQ={row['PQ'] * 100:.3f}% SQ={row['SQ'] * 100:.3f}% RQ={row['RQ'] * 100:.3f}%")


if __name__ == "__main__":
    main()
