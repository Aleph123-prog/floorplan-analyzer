"""预生成 U-Net 训练数据（内存优化版）。

问题（2026-11-19 踩坑）：
- 原版每轮都重新读 PNG + SVG + 栅格化 + 高斯模糊
- 200 张 × 15 轮 = 3000 次重复计算，PyTorch 张量累积不释放
- 内存涨到 7.4GB，系统只剩 85MB 可用，训练在 swap 里爬

方案：一次性预生成所有 (输入, 标签)，存成 npy，训练时直接内存映射读取。

用法：
    python3 tools/prep_unet_data.py --limit 200
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

RES = 1000


def gt_wall_binary(png: Path):
    from json_pq_eval import load_json, _segments
    tmp = "/tmp/_prep_gt.json"
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "svg2json.py"),
                        "--svg", str(png.with_suffix(".svg")), "--out", tmp],
                       capture_output=True)
    if r.returncode != 0:
        return None
    g = load_json(tmp)
    gs, _ = _segments(g, (100, 100), RES)
    w = gs.get((32, -1))
    return None if w is None else w.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "Desktop" / "datasets" / "train_final"))
    ap.add_argument("--out", default=str(ROOT / "data" / "unet_data"))
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--start", type=int, default=0, help="从第几张开始（用于切训练/验证）")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.data).glob("*.png"))[args.start:args.start + args.limit]

    X_list, Y_list, names = [], [], []
    for i, png in enumerate(files, 1):
        if not png.with_suffix(".svg").exists():
            continue
        wall = gt_wall_binary(png)
        if wall is None:
            # 关键（GPT 2026-11-19）：无 wall 的图要保留为全零标签，它们是重要负例
            wall = np.zeros((RES, RES), dtype=np.float32)
        im = Image.open(png)
        a = np.array(im)[:, :, 3] if im.mode == "RGBA" else np.array(im.convert("L"))
        a = np.array(Image.fromarray(a).resize((RES, RES), Image.BILINEAR), dtype=np.float32) / 255.0
        soft = gaussian_filter(wall, sigma=1.5)
        if soft.max() > 0:
            soft = soft / soft.max()
        X_list.append(a.astype(np.float16))       # 半精度省一半内存
        Y_list.append(soft.astype(np.float16))
        names.append(png.stem)
        if i % 20 == 0:
            print(f"  {i}/{len(files)}", flush=True)

    X = np.stack(X_list); Y = np.stack(Y_list)
    # 关键修正（GPT 2026-11-19）：npz_compressed 里的数组无法 mmap（会被解压成 ndarray）
    # 必须分开存 .npy，训练时才能真正 mmap
    np.save(out / "X.npy", X)
    np.save(out / "Y.npy", Y)
    (out / "names.txt").write_text("\n".join(names), encoding="utf-8")
    n_zero = int((Y.reshape(len(Y), -1).sum(axis=1) == 0).sum())
    print(f"\n完成：{len(names)} 张（其中 {n_zero} 张无 wall 的负例）")
    print(f"  X: {X.shape} ({X.nbytes/1e6:.0f} MB) -> {out}/X.npy")
    print(f"  Y: {Y.shape} ({Y.nbytes/1e6:.0f} MB) -> {out}/Y.npy")


if __name__ == "__main__":
    main()
