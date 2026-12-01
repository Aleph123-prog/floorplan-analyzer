"""OCR 推理：PNG → 文本 + SVG 原生坐标 JSON（企业赛任务 2）。

关键：官方 GT 的 coordinate_space 是 "svg_native"（0-100），
而 rapidocr 输出像素坐标（0-1000），必须除以 10。

用法：
    python3 src/infer_ocr.py --dir <dev_final> --outdir results_ocr
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

# 图纸 PNG 是 1000×1000，SVG viewBox 通常是 0-100
PIXEL_SIZE = 1000
SVG_SIZE = 100.0


def ocr_one(png: Path, ocr):
    """对一张图做 OCR，返回官方格式的 JSON。"""
    # 关键（2026-11-20 修正）：读实际 PNG 尺寸，不能写死 1000
    # 实测有 999×1000 的图，写死会导致官方评估报尺寸不匹配
    from PIL import Image
    with Image.open(png) as im:
        W, H = im.size
    result, _ = ocr(str(png))
    annotations = []
    if result:
        for item in result:
            bbox, text, score = item[0], item[1], item[2]
            # 锚点用 bbox 左下角（本队 50 张校准集验证，2026-11-20）：
            # SVG <text> 的 y 是基线，左下角比左上角对齐好得多。
            # 50 张校准集实测 F1@10: 左上 0.001 vs 左下 0.369
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            px_x = float(min(xs))
            px_y = float(max(ys))
            # 像素 → SVG 原生坐标（按实际宽高缩放）
            x = px_x / W * SVG_SIZE
            y = px_y / H * SVG_SIZE
            annotations.append({
                "text": text,
                "x": round(x, 4),
                "y": round(y, 4),
                "source_tag": "text",
                "x_source": "ocr",
                "y_source": "ocr",
                "has_coordinates": True,
                "score": round(float(score), 4),
            })
    return {
        "image_width": W,
        "image_height": H,
        "svg_viewBox": [0.0, 0.0, SVG_SIZE, SVG_SIZE],
        "coordinate_space": "svg_native",
        "anchor_definition": "OCR bbox bottom-left (baseline-aligned), scaled to svg_native 0-100",
        "annotations": annotations,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="输入 PNG 目录")
    ap.add_argument("--outdir", required=True, help="输出结果目录")
    ap.add_argument("--min-score", type=float, default=0.3, help="OCR 置信度下限")
    args = ap.parse_args()

    from rapidocr_onnxruntime import RapidOCR
    ocr = RapidOCR()

    src, out = Path(args.dir), Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    pngs = sorted(src.glob("*.png"))
    print(f"输入 {len(pngs)} 张 PNG", flush=True)

    n_total, n_text = 0, 0
    for i, png in enumerate(pngs, 1):
        data = ocr_one(png, ocr)
        # 按置信度过滤
        data["annotations"] = [a for a in data["annotations"] if a["score"] >= args.min_score]
        (out / f"{png.stem}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        n_total += 1
        n_text += len(data["annotations"])
        if i % 100 == 0:
            print(f"  {i}/{len(pngs)}", flush=True)

    print(f"完成：{n_total} 个 JSON，共 {n_text} 个文本条目 -> {out}")


if __name__ == "__main__":
    main()
