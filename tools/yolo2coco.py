"""把 YOLO 的预测 txt 转成官方 COCO JSON 格式。

YOLO txt 格式（每行）：
    class_id cx cy w h [conf]      # 全部归一化 0-1

官方 JSON 格式：
{
  "categories": [{"id": 1, "name": "table", "supercategory": ""}, ...],
  "annotations": [
    {"id": 1, "image_id": "00001.png", "category_id": 3,
     "bbox": [x, y, w, h], "score": 0.93}
  ]
}

用法：
    python3 tools/yolo2coco.py --labels <YOLO labels 目录> \
        --images <原图目录> --outdir results_table
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

# YOLO class_id (0-4) → 官方 category_id (1-5)
CAT_MAP = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}

CATEGORIES = [
    {"id": 1, "name": "table", "supercategory": ""},
    {"id": 2, "name": "row", "supercategory": ""},
    {"id": 3, "name": "cell", "supercategory": ""},
    {"id": 4, "name": "header", "supercategory": ""},
    {"id": 5, "name": "column", "supercategory": ""},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="YOLO predict 输出的 labels 目录")
    ap.add_argument("--images", required=True, help="原图目录（用于读宽高）")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--conf", type=float, default=0.25,
                    help="置信度下限（save_conf 才有；没 conf 时忽略）")
    args = ap.parse_args()

    labels, images = Path(args.labels), Path(args.images)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    ann_id = 0
    n_img, n_box = 0, 0
    for txt in sorted(labels.glob("*.txt")):
        stem = txt.stem
        # 找原图（png/jpg 都试）
        img_path = None
        for ext in (".png", ".jpg", ".jpeg", ".PNG"):
            p = images / f"{stem}{ext}"
            if p.exists():
                img_path = p; break
        if img_path is None:
            continue
        with Image.open(img_path) as im:
            W, H = im.size

        annotations = []
        for line in txt.read_text(encoding="utf-8").strip().split("\n"):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            cls = int(float(parts[0]))
            cx, cy, w, h = [float(v) for v in parts[1:5]]
            conf = float(parts[5]) if len(parts) > 5 else 1.0
            if conf < args.conf:
                continue
            if cls not in CAT_MAP:
                continue
            # 归一化 → 像素（左上角）
            px = (cx - w / 2) * W
            py = (cy - h / 2) * H
            pw = w * W
            ph = h * H
            # 裁剪到图内
            px = max(0.0, min(px, W))
            py = max(0.0, min(py, H))
            pw = max(0.0, min(pw, W - px))
            ph = max(0.0, min(ph, H - py))
            if pw <= 0 or ph <= 0:
                continue
            ann_id += 1
            annotations.append({
                "id": ann_id,
                "image_id": img_path.name,
                "category_id": CAT_MAP[cls],
                "bbox": [round(px, 2), round(py, 2), round(pw, 2), round(ph, 2)],
                "score": round(conf, 4),
            })
            n_box += 1

        (out / f"{stem}.json").write_text(
            json.dumps({"categories": CATEGORIES, "annotations": annotations},
                       ensure_ascii=False),
            encoding="utf-8")
        n_img += 1

    print(f"转换 {n_img} 张，{n_box} 个框 -> {out}")


if __name__ == "__main__":
    main()
