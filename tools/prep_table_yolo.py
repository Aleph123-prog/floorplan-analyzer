"""把工程表格数据转成 YOLO 格式。

COCO（[x,y,w,h] 像素）→ YOLO（class cx cy w h，归一化 0-1）

用法：
    python3 tools/prep_table_yolo.py --data <工程表格目录> --out data/table_yolo
"""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path

# YOLO 的类别必须从 0 开始
CAT_MAP = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}
NAMES = ["table", "row", "cell", "header", "column"]


def convert(coco_json: Path, images_dir: Path, out_dir: Path, split: str):
    d = json.loads(coco_json.read_text())
    # 按图分组
    by_img = {}
    for a in d["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)

    img_out = out_dir / "images" / split
    lbl_out = out_dir / "labels" / split
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    n_img, n_box = 0, 0
    for img_name, anns in by_img.items():
        src = images_dir / img_name
        if not src.exists():
            continue
        # 读图尺寸
        from PIL import Image
        with Image.open(src) as im:
            W, H = im.size
        lines = []
        for a in anns:
            cid = a["category_id"]
            if cid not in CAT_MAP:
                continue
            x, y, w, h = a["bbox"]
            cx = (x + w / 2) / W
            cy = (y + h / 2) / H
            nw = w / W
            nh = h / H
            # 裁剪到 [0,1]
            cx, cy, nw, nh = [max(0.0, min(1.0, v)) for v in (cx, cy, nw, nh)]
            lines.append(f"{CAT_MAP[cid]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            n_box += 1
        # 软链接图片
        dst = img_out / img_name
        if not dst.exists():
            dst.symlink_to(src.resolve())
        (lbl_out / f"{Path(img_name).stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        n_img += 1
    print(f"  {split}: {n_img} 张图，{n_box} 个框")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root, out = Path(args.data), Path(args.out)

    print("转换 train...")
    convert(root/"annotations"/"train.json", root/"images"/"train", out, "train")
    print("转换 test...")
    convert(root/"annotations"/"test.json", root/"images"/"test", out, "test")

    # 生成 data.yaml
    yaml = out / "data.yaml"
    yaml.write_text(f"""path: {out.resolve()}
train: images/train
val: images/test

names:
{chr(10).join(f'  {i}: {n}' for i, n in enumerate(NAMES))}
""", encoding="utf-8")
    print(f"\n完成 -> {out}")
    print(f"data.yaml: {yaml}")


if __name__ == "__main__":
    main()
