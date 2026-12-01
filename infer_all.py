"""企业赛统一推理入口：三个任务一次跑完。

用法：
    python3 infer_all.py --cad-dir <dev_final> --ocr-dir <dev_final> \
        --table-dir <工程表格/images/dev> --outdir <输出目录>

输出：
    <outdir>/results/          CAD 图元（1000 个，PQ 评估）
    <outdir>/results_ocr/      OCR 文本（1000 个，F1 评估）
    <outdir>/results_table/    表格检测（135 个，AP50/AP75 评估）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def run_cad(src, out):
    from infer_line import load_models, infer_one
    clf, sem_clf, cnn = load_models(direct_wall=True)
    pngs = sorted(Path(src).glob("*.png"))
    print(f"[CAD] {len(pngs)} 张", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for i, png in enumerate(pngs, 1):
        d = infer_one(png, clf, sem_clf, threshold=0.6, stuff_only=True,
                      min_out_len=50.0, cnn=None)
        (out / f"{png.stem}.json").write_text(
            json.dumps(d, ensure_ascii=False), encoding="utf-8")
        if i % 200 == 0:
            print(f"  {i}/{len(pngs)}", flush=True)


def run_ocr(src, out):
    from infer_ocr import ocr_one
    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()
    pngs = sorted(Path(src).glob("*.png"))
    print(f"[OCR] {len(pngs)} 张", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for i, png in enumerate(pngs, 1):
        d = ocr_one(png, ocr)
        d["annotations"] = [a for a in d["annotations"] if a["score"] >= 0.3]
        (out / f"{png.stem}.json").write_text(
            json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        if i % 200 == 0:
            print(f"  {i}/{len(pngs)}", flush=True)


def run_table_yolo(src, out, weights):
    """YOLO 表格推理（如果装了 ultralytics）。"""
    from ultralytics import YOLO
    model = YOLO(weights)
    pngs = sorted(Path(src).glob("*.png"))
    print(f"[表格] {len(pngs)} 张（YOLO）", flush=True)
    results = model.predict(source=str(src), imgsz=640, conf=0.25, max_det=1000, save_txt=False)
    # 转官方格式
    CAT_MAP = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}
    CATS = [{"id": 1, "name": "table", "supercategory": ""},
            {"id": 2, "name": "row", "supercategory": ""},
            {"id": 3, "name": "cell", "supercategory": ""},
            {"id": 4, "name": "header", "supercategory": ""},
            {"id": 5, "name": "column", "supercategory": ""}]
    out.mkdir(parents=True, exist_ok=True)
    for r in results:
        img_name = Path(r.path).name
        W, H = r.orig_shape[1], r.orig_shape[0]
        anns = []
        for i, (box, cls, conf) in enumerate(zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf), 1):
            cid = CAT_MAP.get(int(cls), None)
            if cid is None: continue
            x1, y1, x2, y2 = [float(v) for v in box]
            anns.append({"id": i, "image_id": img_name, "category_id": cid,
                         "bbox": [round(x1,2), round(y1,2), round(x2-x1,2), round(y2-y1,2)],
                         "score": round(float(conf), 4)})
        (out / f"{Path(img_name).stem}.json").write_text(
            json.dumps({"categories": CATS, "annotations": anns}, ensure_ascii=False),
            encoding="utf-8")
    print(f"  完成 {len(results)} 张", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cad-dir")
    ap.add_argument("--ocr-dir")
    ap.add_argument("--table-dir")
    ap.add_argument("--table-weights", default=str(ROOT/"weights"/"table_yolov8s.pt"))
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    out = Path(args.outdir)
    t0 = time.time()
    if args.cad_dir:
        run_cad(args.cad_dir, out / "results")
    if args.ocr_dir:
        run_ocr(args.ocr_dir, out / "results_ocr")
    if args.table_dir:
        run_table_yolo(args.table_dir, out / "results_table", args.table_weights)
    print(f"\n全部完成，用时 {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
