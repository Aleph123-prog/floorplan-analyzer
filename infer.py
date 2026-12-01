#!/usr/bin/env python3
"""提交入口：对 dev_final 中每张 PNG 生成同名预测 JSON。

用法：
    python infer.py --dir <dev_final> --outdir results

评测平台可直接调用：
    python infer.py --dir /path/to/dev_final --outdir /path/to/results
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from infer_line import load_models, infer_one  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="输入 PNG 目录")
    ap.add_argument("--outdir", required=True, help="输出 JSON 目录")
    ap.add_argument("--threshold", type=float, default=0.6)
    ap.add_argument("--min-len", type=float, default=50.0)
    args = ap.parse_args()

    src = Path(args.dir)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    clf, sem_clf, cnn = load_models(direct_wall=True)
    pngs = sorted(src.glob("*.png"))
    print(f"输入 {len(pngs)} 张 PNG", flush=True)

    for i, png in enumerate(pngs, 1):
        data = infer_one(png, clf, sem_clf,
                         threshold=args.threshold, stuff_only=True,
                         min_out_len=args.min_len, cnn=None)
        import json
        (out / (png.stem + ".json")).write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf-8")
        if i % 100 == 0:
            print(f"  {i}/{len(pngs)}", flush=True)

    print(f"完成 -> {out}")


if __name__ == "__main__":
    main()
