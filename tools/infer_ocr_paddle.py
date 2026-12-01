"""OCR 推理（PaddleOCR）→ 官方格式 JSON。

关键：锚点 = 边界框左下角（SVG 的 y 是基线）。

用法：
    python3 tools/infer_ocr_paddle.py --dir <png目录> --outdir results_ocr_paddle
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from paddleocr import PaddleOCR
    print("初始化 PaddleOCR...", flush=True)
    ocr = PaddleOCR(lang='ch')
    print("OK", flush=True)

    src = Path(args.dir)
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)
    pngs = sorted(src.glob("*.png"))
    if args.limit:
        pngs = pngs[:args.limit]
    print(f"{len(pngs)} 张", flush=True)

    t0 = time.time()
    for i, png in enumerate(pngs, 1):
        from PIL import Image
        with Image.open(png) as im:
            W, H = im.size
        d = {"image_width": W, "image_height": H,
             "svg_viewBox": [0.0, 0.0, 100.0, 100.0],
             "coordinate_space": "svg_native",
             "anchor_definition": "OCR bbox bottom-left (baseline-aligned), scaled to svg_native 0-100",
             "annotations": []}
        try:
            r = ocr.predict(str(png))
        except Exception as e:
            print(f"  {png.stem}: 失败 {e}", flush=True)
            r = []
        if r:
            res = r[0]
            texts = res.get("rec_texts", [])
            scores = res.get("rec_scores", [])
            boxes = res.get("rec_boxes", [])
            pass
            for txt, sc, box in zip(texts, scores, boxes):
                if float(sc) < args.conf:
                    continue
                txt = txt.strip()
                if not txt:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box[:4]]
                # 锚点：左下角（SVG y = 基线）
                px = (x1 + x2) / 2
                py = y2
                # 归一化到 svg_native 0-100
                d["annotations"].append({
                    "text": txt,
                    "score": round(float(sc), 4),
                    "x": round(px / W * 100, 2),
                    "y": round(py / H * 100, 2),
                })
        (out / f"{png.stem}.json").write_text(
            json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        if i % 50 == 0:
            print(f"  {i}/{len(pngs)} ({time.time()-t0:.0f}s)", flush=True)

    print(f"完成 {len(pngs)} 张，用时 {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
