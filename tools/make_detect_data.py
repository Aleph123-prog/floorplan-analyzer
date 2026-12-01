"""合成检测数据 —— 验证 YOLO 在国产卡上能不能训、训多快。

生成 640×640 的"图纸式"图片：矩形、圆、折线三类符号，
同时输出 YOLO 格式标签（归一化 bbox）。

输出结构：
    data/detect/images/train/*.jpg
    data/detect/images/val/*.jpg
    data/detect/labels/train/*.txt
    data/detect/labels/val/*.txt
    data/detect/data.yaml
"""
from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "detect"
CLASSES = ["rect", "circle", "polyline"]


def gen_one(idx: int, split: str, img_dir: Path, lbl_dir: Path):
    rng = random.Random(idx * 7919 + (0 if split == "train" else 1))
    W = H = 640
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    labels = []

    for _ in range(rng.randint(3, 8)):
        cls = rng.randrange(3)
        w = rng.randint(40, 140)
        h = rng.randint(40, 140)
        x = rng.randint(10, W - w - 10)
        y = rng.randint(10, H - h - 10)

        if cls == 0:      # 矩形框
            d.rectangle([x, y, x + w, y + h], outline="black", width=4)
        elif cls == 1:    # 圆
            d.ellipse([x, y, x + w, y + h], outline="black", width=4)
        else:             # 折线
            pts = [(x, y + h // 2), (x + w // 2, y), (x + w, y + h)]
            d.line(pts, fill="black", width=4)

        cx, cy = (x + w / 2) / W, (y + h / 2) / H
        labels.append(f"{cls} {cx:.6f} {cy:.6f} {w/W:.6f} {h/H:.6f}")

    img_path = img_dir / f"{idx:04d}.jpg"
    img.save(img_path, quality=92)
    (lbl_dir / f"{idx:04d}.txt").write_text("\n".join(labels))


def main(n_train: int = 40, n_val: int = 10):
    for split, n in (("train", n_train), ("val", n_val)):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            gen_one(i, split, OUT / "images" / split, OUT / "labels" / split)

    yaml = OUT / "data.yaml"
    yaml.write_text(
        f"path: {OUT}\ntrain: images/train\nval: images/val\n"
        + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    )
    print(f"已生成 {n_train} 张训练 / {n_val} 张验证 -> {OUT}")
    print("data.yaml ->", yaml)


if __name__ == "__main__":
    main()
