"""一键生成提交包：推理 dev_final 1000 张 -> 校验 -> 打包。

用法：
    python3 tools/make_submission.py --model models/unet_patch.pt

产出：
    results/<id>.json        1000 个预测
    fpc-submission.zip       提交包（results/ + README + 代码 + 权重）
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def validate_results(results: Path, dev_dir: Path) -> bool:
    """按 README 4.4 节校验。"""
    ids = {p.stem for p in dev_dir.glob("*.png")}
    js = {p.stem for p in results.glob("*.json")}
    print(f"dev PNG {len(ids)} / 预测 JSON {len(js)} / 缺失 {len(ids - js)} / 多余 {len(js - ids)}")
    if ids != js:
        print("  ✗ 文件名不匹配")
        return False

    fields = ["commands", "args", "lengths", "semanticIds", "instanceIds",
              "rgb", "layerIds", "widths"]
    bad = 0
    for p in results.glob("*.json"):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            bad += 1
            continue
        n = len(d.get("commands", []))
        if any(len(d.get(f, [])) != n for f in fields):
            bad += 1
            continue
        if any(len(a) != 8 for a in d.get("args", [])):
            bad += 1
            continue
        if any(not (0 <= s <= 35) for s in d.get("semanticIds", [])):
            bad += 1
            continue
        if any(i < -1 for i in d.get("instanceIds", [])):
            bad += 1
    print(f"格式异常 {bad}")
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(Path.home() / "Desktop" / "datasets" / "dev_final"))
    ap.add_argument("--model", default=str(ROOT / "models" / "unet_patch.pt"))
    ap.add_argument("--outdir", default=str(ROOT / "results"))
    ap.add_argument("--skip-infer", action="store_true", help="只校验打包，不重新推理")
    args = ap.parse_args()

    results = Path(args.outdir)
    dev_dir = Path(args.dir)

    if not args.skip_infer:
        import subprocess
        cmd = [sys.executable, "-u", str(ROOT / "src" / "infer_final.py"),
               "--dir", str(dev_dir), "--model", args.model, "--outdir", str(results)]
        print("推理中…", " ".join(cmd))
        subprocess.run(cmd, check=True)

    if not validate_results(results, dev_dir):
        sys.exit("校验未通过，先修再打包")

    # 打包
    pack = Path("/tmp/fpc_sub_pack")
    if pack.exists():
        shutil.rmtree(pack)
    (pack / "results").mkdir(parents=True)
    (pack / "models").mkdir()
    (pack / "src").mkdir()

    for p in results.glob("*.json"):
        shutil.copy(p, pack / "results" / p.name)
    for f in ("id_map.py", "infer_final.py", "train_seg.py", "vectorize2.py",
              "vectorize.py", "aggregate_instances.py", "hatch.py"):
        src = ROOT / "src" / f
        if src.exists():
            shutil.copy(src, pack / "src" / f)
    model = Path(args.model)
    if model.exists():
        shutil.copy(model, pack / "models" / model.name)
    for f in ("README.md", "requirements.txt"):
        src = ROOT / f
        if src.exists():
            shutil.copy(src, pack / "requirements.txt" if f == "requirements.txt" else pack / f)

    zip_path = ROOT.parent / "fpc-submission.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in pack.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(pack))
    print(f"提交包 -> {zip_path}  ({zip_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
