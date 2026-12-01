"""生成工程表格的固定验证集（可复现）。

用法：
    python3 tools/make_table_val_split.py --data <工程表格目录> --out data/table_val

输出：
    <out>/val_imgs.txt    验证集图片名清单（80 张）
    <out>/val_gt.json     验证集 GT 标注（11,425 个）
    <out>/images/         验证集图片软链接（可选）
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

# 固定种子（GPT 复核用）
SEED = 20261120
VAL_RATIO = 0.2
MIN_VAL = 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="工程表格数据集根目录（含 images/annotations）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--link-images", action="store_true", help="同时建图片软链接")
    args = ap.parse_args()

    root = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    d = json.loads((root / "annotations" / "train.json").read_text())
    imgs = sorted({a["image_id"] for a in d["annotations"]})
    rng = random.Random(SEED)
    rng.shuffle(imgs)
    n_val = max(MIN_VAL, int(len(imgs) * VAL_RATIO))
    val_imgs = set(imgs[:n_val])

    (out / "val_imgs.txt").write_text("\n".join(sorted(val_imgs)), encoding="utf-8")
    val_ann = [a for a in d["annotations"] if a["image_id"] in val_imgs]
    (out / "val_gt.json").write_text(
        json.dumps({"categories": d["categories"], "annotations": val_ann},
                   ensure_ascii=False), encoding="utf-8")

    if args.link_images:
        vdir = out / "images"
        vdir.mkdir(exist_ok=True)
        for img in sorted(val_imgs):
            src = root / "images" / "train" / img
            if src.exists() and not (vdir / img).exists():
                (vdir / img).symlink_to(src.resolve())

    print(f"train 图 {len(imgs)} -> 验证 {n_val} 张（seed={SEED}, ratio={VAL_RATIO}）")
    print(f"验证标注 {len(val_ann)} 个")
    print(f"输出 -> {out}")


if __name__ == "__main__":
    main()
