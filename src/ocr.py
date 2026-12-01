"""文字识别（OCR）—— 多后端降级封装（企业赛任务之一）。

为什么要多后端：
  - 国产卡（BI-V100）上 PaddlePaddle 未必适配，直接依赖有风险
  - EasyOCR / PaddleOCR-ONNX 都在 CPU 上就能跑，图纸文字量不大，CPU 够用
  - 评测环境离线，ONNX 最稳

优先级：rapidocr(onnx) → paddleocr → easyocr → 都没有就报错并给安装命令。

推荐 rapidocr-onnxruntime：
  - 纯 onnxruntime，不需要 paddlepaddle（国产卡装不上）
  - 不碰 numpy 版本
  - PaddleOCR 模型的 ONNX 版，中文效果一致

用法：
    python3 src/ocr.py --images data/images/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _try_import(name):
    try:
        return __import__(name)
    except Exception:  # noqa: BLE001
        return None


def get_backend(prefer: str = "auto"):
    order = ["rapidocr", "paddleocr", "easyocr"] if prefer == "auto" else [prefer]
    for name in order:
        mod = _try_import(name)
        if mod is not None:
            return name, mod
    return None, None


class OCR:
    def __init__(self, backend: str = "auto", lang: str = "ch", model_dir: str | None = None):
        name, mod = get_backend(backend)
        if name is None:
            raise RuntimeError(
                "没有可用的 OCR 后端。二选一安装：\n"
                "  pip install paddleocr onnxruntime   # 推荐，CPU 可跑\n"
                "  pip install easyocr                  # 备选，torch 后端"
            )
        self.name = name
        if name == "rapidocr":
            try:
                from rapidocr_onnxruntime import RapidOCR
                kw = {}
                if model_dir and Path(model_dir).exists():
                    # 离线：从本地目录加载三个 ONNX（容器里模型在 /app/models/rapidocr）
                    md = Path(model_dir)
                    det = next(md.glob("*det*.onnx"), None)
                    rec = next(md.glob("*rec*.onnx"), None)
                    cls = next(md.glob("*cls*.onnx"), None)
                    if det:
                        kw["det_model_path"] = str(det)
                    if rec:
                        kw["rec_model_path"] = str(rec)
                    if cls:
                        kw["cls_model_path"] = str(cls)
                self.engine = RapidOCR(**kw)
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"rapidocr 初始化失败: {e}") from e
        elif name == "paddleocr":
            try:
                from paddleocr import PaddleOCR
                kw = dict(use_angle_cls=True, lang=lang, show_log=False)
                if model_dir and Path(model_dir).exists():
                    # 离线：从本地目录加载 det/rec/cls 模型，避免联网下载
                    md = Path(model_dir)
                    for key, pat in (("det_model_dir", "det"), ("rec_model_dir", "rec"), ("cls_model_dir", "cls")):
                        hit = next(md.rglob(pat), None)
                        if hit:
                            kw[key] = str(hit)
                self.engine = PaddleOCR(**kw)
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"paddleocr 初始化失败: {e}") from e
        else:
            self.engine = mod.Reader(["ch_sim", "en"], gpu=False)

    def read(self, image_path: str) -> list[dict]:
        out = []
        if self.name == "rapidocr":
            result, _ = self.engine(image_path)
            for item in result or []:
                box, text, conf = item[0], item[1], item[2]
                out.append({"text": text, "conf": float(conf),
                            "box": [[float(p[0]), float(p[1])] for p in box]})
        elif self.name == "paddleocr":
            res = self.engine.ocr(image_path, cls=True)
            for page in res or []:
                for line in page or []:
                    box, (text, conf) = line[0], line[1]
                    out.append({"text": text, "conf": float(conf), "box": [[float(p[0]), float(p[1])] for p in box]})
        else:
            for box, text, conf in self.engine.readtext(image_path):
                out.append({"text": text, "conf": float(conf), "box": [[float(x), float(y)] for x, y in box]})
        return out


def bbox_of(item) -> tuple[float, float, float, float]:
    xs = [p[0] for p in item["box"]]
    ys = [p[1] for p in item["box"]]
    return min(xs), min(ys), max(xs), max(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--backend", default="auto", choices=["auto", "paddleocr", "easyocr"])
    ap.add_argument("--out", default=str(ROOT / "results" / "ocr.json"))
    args = ap.parse_args()

    eng = OCR(args.backend)
    print("后端:", eng.name)
    imgs = sorted(Path(args.images).glob("*.[pjJ][npPN][gG]*"))
    res = {}
    for p in imgs[:50]:
        items = eng.read(str(p))
        res[p.name] = items
        print(f"  {p.name}: {len(items)} 段文字")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print("->", args.out)


if __name__ == "__main__":
    main()
