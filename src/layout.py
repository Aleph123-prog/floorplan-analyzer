"""文档版面分析 —— 规则版（企业赛任务之一）。

不训模型，用「OCR 文字框 + 检测框」的几何分布推断版面结构：
  - 标题栏：右下角、小尺寸、文字成组
  - 明细栏：右上角、多行多列、等高行
  - 视图区：图元/图形密集的大面积区域
  - 说明区：左上角长文本

这条路线在图纸上通常够用，而且零训练成本、离线可跑。
企业赛若要求版面类别预测为独立任务，再考虑加轻量分类器。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Block:
    kind: str                      # title / bom / view / note
    bbox: tuple[float, float, float, float]
    item_ids: list[int]            # 归属于该块的文字/检测项下标


def _boxes_to_array(items, get_box):
    arr = []
    for it in items:
        arr.append(get_box(it))
    return np.array(arr, dtype=np.float32) if arr else np.zeros((0, 4), np.float32)


def text_bboxes(items):
    def g(it):
        xs = [p[0] for p in it["box"]]
        ys = [p[1] for p in it["box"]]
        return [min(xs), min(ys), max(xs), max(ys)]
    return _boxes_to_array(items, g)


def cluster_rows(boxes: np.ndarray, tol: float = 10.0) -> list[list[int]]:
    """按 y 中心分桶聚行。"""
    if len(boxes) == 0:
        return []
    yc = (boxes[:, 1] + boxes[:, 3]) / 2
    buckets: dict[int, list[int]] = {}
    for i, y in enumerate(yc):
        buckets.setdefault(int(y // tol), []).append(i)
    keys = sorted(buckets)
    return [sorted(buckets[k]) for k in keys]


def analyze(ocr_items: list[dict], image_w: int, image_h: int) -> list[Block]:
    if not ocr_items:
        return []

    boxes = text_bboxes(ocr_items)
    rows = cluster_rows(boxes)
    blocks: list[Block] = []

    for row in rows:
        row_boxes = boxes[row]
        x0, y0 = row_boxes[:, 0].min(), row_boxes[:, 1].min()
        x1, y1 = row_boxes[:, 2].max(), row_boxes[:, 3].max()
        w, h = x1 - x0, y1 - y0
        nx, ny = x0 / image_w, y0 / image_h

        texts = [ocr_items[i]["text"] for i in row]
        avg_len = np.mean([len(t) for t in texts]) if texts else 0

        # 右下角：标题栏
        if nx > 0.60 and ny > 0.70:
            kind = "title"
        # 右上角、多列、行内短文本：明细栏
        elif nx > 0.45 and ny < 0.40 and len(row) >= 2 and avg_len <= 8:
            kind = "bom"
        # 左侧、长文本、多字：说明区
        elif nx < 0.35 and avg_len >= 6:
            kind = "note"
        else:
            kind = "view"
        blocks.append(Block(kind, (x0, y0, x1, y1), [int(i) for i in row]))

    return _merge_adjacent(blocks, gap=12.0)


def _merge_adjacent(blocks: list[Block], gap: float = 12.0) -> list[Block]:
    """把同类且垂直相邻的块合并（明细栏往往跨很多行）。"""
    merged: list[Block] = []
    for b in blocks:
        if merged and merged[-1].kind == b.kind:
            pb = merged[-1].bbox
            same_x = abs(pb[0] - b.bbox[0]) < 40
            close_y = (b.bbox[1] - pb[3]) < gap
            if same_x and close_y:
                merged[-1] = Block(
                    b.kind,
                    (min(pb[0], b.bbox[0]), min(pb[1], b.bbox[1]),
                     max(pb[2], b.bbox[2]), max(pb[3], b.bbox[3])),
                    merged[-1].item_ids + b.item_ids,
                )
                continue
        merged.append(b)
    return merged


def to_json(blocks: list[Block]) -> list[dict]:
    return [{"kind": b.kind, "bbox": [round(v, 2) for v in b.bbox], "items": b.item_ids} for b in blocks]


if __name__ == "__main__":
    demo = [
        {"text": "技术要求：", "box": [[10, 10], [120, 10], [120, 30], [10, 30]]},
        {"text": "1. 未注圆角 R2。", "box": [[10, 40], [180, 40], [180, 60], [10, 60]]},
        {"text": "2. 未注公差按 GB/T 1804-m。", "box": [[10, 70], [230, 70], [230, 90], [10, 90]]},
        {"text": "序号", "box": [[600, 60], [640, 60], [640, 80], [600, 80]]},
        {"text": "名称", "box": [[660, 60], [700, 60], [700, 80], [660, 80]]},
        {"text": "数量", "box": [[720, 60], [760, 60], [760, 80], [720, 80]]},
        {"text": "1", "box": [[600, 90], [620, 90], [620, 110], [600, 110]]},
        {"text": "端盖", "box": [[660, 90], [700, 90], [700, 110], [660, 110]]},
        {"text": "2", "box": [[720, 90], [740, 90], [740, 110], [720, 110]]},
        {"text": "标题栏", "box": [[650, 800], [780, 800], [780, 820], [650, 820]]},
        {"text": "图号 A-01", "box": [[650, 830], [780, 830], [780, 850], [650, 850]]},
    ]
    for b in to_json(analyze(demo, 1000, 1000)):
        print(b)
