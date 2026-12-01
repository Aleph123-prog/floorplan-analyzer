"""符号目标检测 —— YOLOv8 模板（企业赛任务之一）。

企业赛任务：符号目标检测、文档版面检测、文字识别。
本模块只管「符号/目标检测」，数据来自官方提供的目标框真值。

为什么选 YOLOv8：
  - 基于 torch 后端，天数智芯适配版 torch 能跑
  - ultralytics 一条命令训练，不造轮子
  - 支持导出 ONNX，评测环境离线也能跑

用法：
    python3 src/detect.py --data data/yolo/data.yaml --epochs 50
    python3 src/detect.py --predict data/images/ --weights runs/detect/train/weights/best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _require_ultralytics():
    try:
        from ultralytics import YOLO  # noqa: F401
        return True
    except ImportError:
        print("[!] 没装 ultralytics。在 py310 环境里执行：")
        print("    /data/software/Anaconda3/2024.10-1/envs/py310/bin/pip install ultralytics")
        print("    注意：装完先 python -c 'import torch;print(torch.cuda.is_available())' 确认没把 torch 覆盖成官方版")
        return False


def coco_to_yolo(coco_json: Path, out_dir: Path, img_w: int, img_h: int):
    """把 COCO 格式的 bbox 标注转成 YOLO 的 txt（每张图一个）。"""
    data = json.loads(coco_json.read_text())
    cat_id2idx = {c["id"]: i for i, c in enumerate(data["categories"])}
    names = [c["name"] for c in data["categories"]]

    out_dir.mkdir(parents=True, exist_ok=True)
    by_img: dict[int, list[str]] = {}
    for ann in data["annotations"]:
        x, y, w, h = ann["bbox"]
        cx, cy = (x + w / 2) / img_w, (y + h / 2) / img_h
        by_img.setdefault(ann["image_id"], []).append(
            f"{cat_id2idx[ann['category_id']]} {cx:.6f} {cy:.6f} {w/img_w:.6f} {h/img_h:.6f}"
        )
    id2file = {im["id"]: im["file_name"] for im in data["images"]}
    for iid, lines in by_img.items():
        (out_dir / (Path(id2file[iid]).stem + ".txt")).write_text("\n".join(lines))
    return names


def make_yaml(root: Path, names: list[str]) -> Path:
    y = root / "data.yaml"
    y.write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
    )
    return y


def train(data_yaml: str, epochs: int, imgsz: int, model: str = "models/yolov8n.pt"):
    from ultralytics import YOLO
    mp = Path(model)
    if not mp.exists() and not str(model).endswith(".yaml"):
        raise FileNotFoundError(f"权重不存在: {mp}，先跑 tools/fetch_models.sh")
    m = YOLO(str(mp) if mp.exists() else model)
    m.train(data=data_yaml, epochs=epochs, imgsz=imgsz, device=0, workers=4, patience=20)
    return m


def predict(images: str, weights: str, imgsz: int = 1024, conf: float = 0.25):
    from ultralytics import YOLO
    # 评测环境断网：只接受本地权重，绝不让 ultralytics 联网下载
    wp = Path(weights)
    if not wp.exists():
        raise FileNotFoundError(
            f"权重不存在: {wp}。离线评测环境不能自动下载，"
            f"请先跑 tools/fetch_models.sh 把模型拉到本地。"
        )
    m = YOLO(str(wp))
    results = m.predict(images, imgsz=imgsz, conf=conf, device=0, save=True)
    out = []
    for r in results:
        for b in r.boxes:
            out.append({
                "image": Path(r.path).name,
                "cls": int(b.cls),
                "conf": float(b.conf),
                "xyxy": [float(v) for v in b.xyxy[0]],
            })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--predict", help="图片目录，做推理")
    ap.add_argument("--weights", default="runs/detect/train/weights/best.pt")
    ap.add_argument("--coco2yolo", help="COCO json 路径，先转 YOLO txt")
    ap.add_argument("--out", default=str(ROOT / "data" / "yolo"))
    args = ap.parse_args()

    if not _require_ultralytics():
        sys.exit(1)

    if args.coco2yolo:
        names = coco_to_yolo(Path(args.coco2yolo), Path(args.out) / "labels", 1024, 1024)
        print("类别:", names)
        print("YAML:", make_yaml(Path(args.out), names))
        return

    if args.predict:
        res = predict(args.predict, args.weights, args.imgsz)
        out = ROOT / "results" / "detect.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False, indent=1))
        print(f"检测到 {len(res)} 个目标 -> {out}")
        return

    if not args.data:
        sys.exit("要么 --data 训练，要么 --predict 推理")
    train(args.data, args.epochs, args.imgsz)


if __name__ == "__main__":
    main()
