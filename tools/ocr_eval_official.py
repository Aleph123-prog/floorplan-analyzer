#!/usr/bin/env python3
"""Evaluate text anchor localization and end-to-end text spotting F1."""

import argparse
import json
import math
import unicodedata
from pathlib import Path

DEFAULT_THRESHOLDS = (5.0, 10.0, 20.0)


def _threshold_key(threshold):
    value = float(threshold)
    return str(int(value) if value.is_integer() else value)


def normalize_text(text):
    return unicodedata.normalize("NFC", str(text)).strip()


def _load(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for field in ("image_width", "image_height", "svg_viewBox", "annotations"):
        if field not in data:
            raise ValueError(f"{path}: missing field {field!r}")
    if len(data["svg_viewBox"]) != 4:
        raise ValueError(f"{path}: svg_viewBox must have four numbers")
    data.setdefault("coordinate_space", "svg_native")
    if data["coordinate_space"] not in ("svg_native", "pixel"):
        raise ValueError(f"{path}: coordinate_space must be 'svg_native' or 'pixel'")
    return data


def _usable_annotations(data):
    valid, skipped = [], 0
    for annotation in data["annotations"]:
        x, y = annotation.get("x"), annotation.get("y")
        if x is None or y is None:
            skipped += 1
            continue
        x, y = float(x), float(y)
        if not math.isfinite(x) or not math.isfinite(y):
            skipped += 1
            continue
        valid.append({**annotation, "x": x, "y": y})
    return valid, skipped


def _point_to_pixel(point, view_box, image_width, image_height, coordinate_space):
    min_x, min_y, view_width, view_height = map(float, view_box)
    if min(view_width, view_height, image_width, image_height) <= 0:
        raise ValueError("viewBox and image dimensions must be positive")
    if coordinate_space == "pixel":
        return float(point[0]), float(point[1])
    if coordinate_space != "svg_native":
        raise ValueError("coordinate space must be 'svg_native' or 'pixel'")
    return ((point[0] - min_x) * image_width / view_width,
            (point[1] - min_y) * image_height / view_height)


def point_distance_px(point_a, point_b, view_box, image_width, image_height,
                      coordinate_space_a="svg_native", coordinate_space_b="svg_native"):
    pixel_a = _point_to_pixel(point_a, view_box, image_width, image_height, coordinate_space_a)
    pixel_b = _point_to_pixel(point_b, view_box, image_width, image_height, coordinate_space_b)
    return math.hypot(pixel_a[0] - pixel_b[0], pixel_a[1] - pixel_b[1])


def match_points(gt, pred, view_box, image_width, image_height, threshold_px,
                 require_equal_text=False, gt_coordinate_space="svg_native",
                 pred_coordinate_space="svg_native"):
    """Maximum-cardinality, minimum-distance one-to-one radius matching."""
    if not gt or not pred:
        return []
    distances = []
    for i, truth in enumerate(gt):
        row = []
        for j, candidate in enumerate(pred):
            distance = point_distance_px(
                (truth["x"], truth["y"]), (candidate["x"], candidate["y"]),
                view_box, image_width, image_height,
                gt_coordinate_space, pred_coordinate_space)
            if require_equal_text and normalize_text(truth.get("text", "")) != normalize_text(
                    candidate.get("text", "")):
                distance = math.inf
            row.append(distance)
        distances.append(row)

    # Successive shortest augmenting paths on a bipartite residual graph.
    # Augment until no valid path remains: this maximizes match cardinality;
    # edge cost then minimizes total point distance for that cardinality.
    n_gt, n_pred = len(gt), len(pred)
    source, gt_base, pred_base, sink = 0, 1, 1 + n_gt, 1 + n_gt + n_pred
    graph = [[] for _ in range(sink + 1)]

    def add_edge(start, end, capacity, cost, pair=None):
        forward = [end, len(graph[end]), capacity, cost, pair]
        reverse = [start, len(graph[start]), 0, -cost, None]
        graph[start].append(forward)
        graph[end].append(reverse)

    for i in range(n_gt):
        add_edge(source, gt_base + i, 1, 0.0)
    for j in range(n_pred):
        add_edge(pred_base + j, sink, 1, 0.0)
    for i in range(n_gt):
        for j in range(n_pred):
            distance = distances[i][j]
            if distance <= threshold_px:
                add_edge(gt_base + i, pred_base + j, 1, distance, (i, j, distance))

    while True:
        dist = [math.inf] * len(graph)
        parent = [None] * len(graph)
        in_queue = [False] * len(graph)
        queue = [source]
        dist[source] = 0.0
        in_queue[source] = True
        head = 0
        while head < len(queue):
            node = queue[head]
            head += 1
            in_queue[node] = False
            for edge_index, edge in enumerate(graph[node]):
                nxt, _, capacity, cost, _ = edge
                candidate = dist[node] + cost
                if capacity and candidate < dist[nxt] - 1e-12:
                    dist[nxt] = candidate
                    parent[nxt] = (node, edge_index)
                    if not in_queue[nxt]:
                        queue.append(nxt)
                        in_queue[nxt] = True
        if parent[sink] is None:
            break
        node = sink
        while node != source:
            previous, edge_index = parent[node]
            edge = graph[previous][edge_index]
            edge[2] -= 1
            graph[node][edge[1]][2] += 1
            node = previous

    matches = []
    for i in range(n_gt):
        for edge in graph[gt_base + i]:
            if edge[4] is not None and edge[2] == 0:
                matches.append((edge[4][0], edge[4][1], float(edge[4][2])))
    return sorted(matches)


def _f1(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluate_image(gt_data, pred_data, thresholds=DEFAULT_THRESHOLDS):
    if any(not math.isfinite(float(threshold)) or float(threshold) <= 0
           for threshold in thresholds):
        raise ValueError("pixel thresholds must be finite and positive")
    gt, skipped_gt = _usable_annotations(gt_data)
    pred, skipped_pred = _usable_annotations(pred_data)
    if skipped_pred:
        raise ValueError("prediction annotations must all have finite x/y coordinates")
    view_box = gt_data["svg_viewBox"]
    width, height = int(gt_data["image_width"]), int(gt_data["image_height"])
    if (int(pred_data["image_width"]) != width or
            int(pred_data["image_height"]) != height):
        raise ValueError("GT and prediction image dimensions differ")
    if any(abs(float(a) - float(b)) > 1e-8
           for a, b in zip(pred_data["svg_viewBox"], view_box)):
        raise ValueError("GT and prediction svg_viewBox differ")
    gt_space = gt_data.get("coordinate_space", "svg_native")
    pred_space = pred_data.get("coordinate_space", "svg_native")
    if gt_space not in ("svg_native", "pixel") or pred_space not in ("svg_native", "pixel"):
        raise ValueError("coordinate_space must be 'svg_native' or 'pixel'")

    results = {}
    for threshold in thresholds:
        matches = match_points(gt, pred, view_box, width, height, threshold,
                               gt_coordinate_space=gt_space,
                               pred_coordinate_space=pred_space)
        location_tp = len(matches)
        exact_matches = match_points(gt, pred, view_box, width, height, threshold,
                                     require_equal_text=True,
                                     gt_coordinate_space=gt_space,
                                     pred_coordinate_space=pred_space)
        exact_tp = len(exact_matches)
        results[_threshold_key(threshold)] = {
            "location": {"TP": location_tp, "FP": len(pred) - location_tp,
                         "FN": len(gt) - location_tp,
                         **_f1(location_tp, len(pred) - location_tp, len(gt) - location_tp)},
            "end_to_end": {"TP": exact_tp, "FP": len(pred) - exact_tp,
                           "FN": len(gt) - exact_tp,
                           **_f1(exact_tp, len(pred) - exact_tp, len(gt) - exact_tp)},
            "matched_text_correct": exact_tp,
            "matched_text_incorrect": location_tp - exact_tp,
            "mean_matched_distance_px": (sum(item[2] for item in matches) / location_tp
                                         if location_tp else None),
        }
    return {"gt_annotations": len(gt), "pred_annotations": len(pred),
            "skipped_gt_missing_coordinates": skipped_gt,
            "skipped_pred_missing_coordinates": skipped_pred,
            "thresholds": results}


def evaluate_dirs(gt_dir, pred_dir, thresholds=DEFAULT_THRESHOLDS):
    gt_dir, pred_dir = Path(gt_dir), Path(pred_dir)
    gt_files = {p.name: p for p in gt_dir.glob("*.json") if p.name != "summary.json"}
    pred_files = {p.name: p for p in pred_dir.glob("*.json") if p.name != "summary.json"}
    missing = sorted(gt_files.keys() - pred_files.keys())
    extra = sorted(pred_files.keys() - gt_files.keys())
    if missing or extra:
        raise ValueError(f"JSON filename mismatch; missing predictions={missing[:10]}, "
                         f"extra predictions={extra[:10]}")

    per_image = {}
    totals = {_threshold_key(t): {
        "location": [0, 0, 0], "end_to_end": [0, 0, 0], "distance_sum": 0.0,
        "distance_count": 0, "correct_text": 0, "incorrect_text": 0}
        for t in thresholds}
    skipped_gt = skipped_pred = 0
    for name in sorted(gt_files):
        result = evaluate_image(_load(gt_files[name]), _load(pred_files[name]), thresholds)
        per_image[name] = result
        skipped_gt += result["skipped_gt_missing_coordinates"]
        skipped_pred += result["skipped_pred_missing_coordinates"]
        for threshold, metrics in result["thresholds"].items():
            total = totals[threshold]
            for key, index in (("TP", 0), ("FP", 1), ("FN", 2)):
                total["location"][index] += metrics["location"][key]
                total["end_to_end"][index] += metrics["end_to_end"][key]
            if metrics["mean_matched_distance_px"] is not None:
                count = metrics["location"]["TP"]
                total["distance_sum"] += metrics["mean_matched_distance_px"] * count
                total["distance_count"] += count
            total["correct_text"] += metrics["matched_text_correct"]
            total["incorrect_text"] += metrics["matched_text_incorrect"]

    summary = {}
    for threshold, total in totals.items():
        loc_tp, loc_fp, loc_fn = total["location"]
        e2e_tp, e2e_fp, e2e_fn = total["end_to_end"]
        summary[threshold] = {
            "location": {"TP": loc_tp, "FP": loc_fp, "FN": loc_fn,
                         **_f1(loc_tp, loc_fp, loc_fn)},
            "end_to_end": {"TP": e2e_tp, "FP": e2e_fp, "FN": e2e_fn,
                           **_f1(e2e_tp, e2e_fp, e2e_fn)},
            "matched_text_correct": total["correct_text"],
            "matched_text_incorrect": total["incorrect_text"],
            "mean_matched_distance_px": (total["distance_sum"] / total["distance_count"]
                                         if total["distance_count"] else None),
        }
    return {"images": len(per_image), "skipped_gt_missing_coordinates": skipped_gt,
            "skipped_pred_missing_coordinates": skipped_pred,
            "overall": summary, "per_image": per_image}


def evaluate_paths(gt_path, pred_path, thresholds=DEFAULT_THRESHOLDS):
    """Score one JSON pair or two directories of paired JSON files."""
    gt_path, pred_path = Path(gt_path), Path(pred_path)
    if gt_path.is_file() and pred_path.is_file():
        result = evaluate_image(_load(gt_path), _load(pred_path), thresholds)
        return {"images": 1,
                "skipped_gt_missing_coordinates": result["skipped_gt_missing_coordinates"],
                "skipped_pred_missing_coordinates": result["skipped_pred_missing_coordinates"],
                "overall": result["thresholds"], "per_image": {gt_path.name: result}}
    if gt_path.is_dir() and pred_path.is_dir():
        return evaluate_dirs(gt_path, pred_path, thresholds)
    raise ValueError("GT and prediction must both be JSON files or both be directories")


def format_console_summary(result):
    """Format only the fused end-to-end F1 as the primary reported metric."""
    lines = []
    for threshold, scores in result["overall"].items():
        row = scores["end_to_end"]
        lines.append(
            f"F1@{threshold}px: TP={row['TP']} FP={row['FP']} FN={row['FN']} "
            f"Precision={row['precision']:.6f} Recall={row['recall']:.6f} "
            f"F1={row['f1']:.6f}"
        )
    lines.append(
        f"Images={result['images']}; skipped missing-coordinate GT/pred="
        f"{result['skipped_gt_missing_coordinates']}/"
        f"{result['skipped_pred_missing_coordinates']}"
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gt_dir", type=Path)
    parser.add_argument("pred_dir", type=Path)
    parser.add_argument("--thresholds", type=float, nargs="+", default=DEFAULT_THRESHOLDS)
    parser.add_argument("--output", type=Path, help="optional JSON report path")
    args = parser.parse_args()
    result = evaluate_paths(args.gt_dir, args.pred_dir, tuple(args.thresholds))
    serialized = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(format_console_summary(result))


if __name__ == "__main__":
    main()

