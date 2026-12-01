"""固定留出集评测：20 张，固定 seed，逐图记录 TP/FP/FN/PQ。

为什么固定：避免用单张图（如 iwepa）调参后错误推广到全部。

用法：
    python3 tools/holdout_eval.py --model models/unet_patch.pt
    python3 tools/holdout_eval.py --model models/unet_patch.pt --bias 0
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from json_pq_eval import evaluate, load_json  # noqa: E402


def validate_format(results: Path, dev_dir: Path):
    """按 README 4.4 节的完整校验（含 Stuff 实例号规则）。"""
    import json as _j
    ids = {p.stem for p in dev_dir.glob("*.png")}
    js = {p.stem for p in results.glob("*.json")}
    errs = []
    if ids != js:
        errs.append(f"文件名不匹配: 缺失 {len(ids-js)} 多余 {len(js-ids)}")
    fields = ["commands","args","lengths","semanticIds","instanceIds","rgb","layerIds","widths"]
    for p in results.glob("*.json"):
        try:
            d = _j.loads(p.read_text())
        except Exception:
            errs.append(f"{p.name}: JSON 解析失败"); continue
        n = len(d.get("commands", []))
        if any(len(d.get(f, [])) != n for f in fields):
            errs.append(f"{p.name}: 字段长度不一致"); continue
        for i, (s, inst) in enumerate(zip(d.get("semanticIds", []), d.get("instanceIds", []))):
            if not (0 <= s <= 35):
                errs.append(f"{p.name}#{i}: semanticId {s} 越界"); break
            # README 4.4：0-29 是 Thing（实例号 >=0），30-34 是 Stuff（必须 -1）
            if 0 <= s <= 29 and inst < 0:
                errs.append(f"{p.name}#{i}: Thing(class {s}) 实例号 {inst} 应为非负"); break
            if 30 <= s <= 34 and inst != -1:
                errs.append(f"{p.name}#{i}: Stuff(class {s}) 实例号 {inst} 应为 -1"); break
    return errs


def pick_holdout(base: Path, n: int = 20, seed: int = 20261111):
    files = sorted(base.glob("*.png"))
    rng = random.Random(seed)
    return rng.sample(files, min(n, len(files)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "Desktop" / "datasets" / "test_final"))
    ap.add_argument("--model", default=str(ROOT / "models" / "unet_patch.pt"))
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--bias", default=None, help="覆盖 bg_bias（不填用模型默认）")
    ap.add_argument("--no-hatch", action="store_true", help="关闭 hatch 过滤")
    ap.add_argument("--out", default=str(ROOT / "holdout_result.json"))
    args = ap.parse_args()

    base = Path(args.data)
    files = pick_holdout(base, args.n)

    rows = []
    tot = {"TP": 0, "FP": 0, "FN": 0, "sum_iou": 0.0}

    for i, png in enumerate(files):
        svg = png.with_suffix(".svg")
        if not svg.exists():
            continue
        # 真值
        subprocess.run([sys.executable, str(ROOT / "tools" / "svg2json.py"),
                        "--svg", str(svg), "--out", "/tmp/_ho_gt.json"], capture_output=True)
        gt = load_json("/tmp/_ho_gt.json")

        # 预测
        cmd = [sys.executable, "-u", str(ROOT / "src" / "infer_final.py"),
               "--png", str(png), "--model", args.model, "--out", "/tmp/_ho_pred.json"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"  {png.name}: 推理失败 {r.stderr[-100:]}")
            continue
        pred = load_json("/tmp/_ho_pred.json")

        res = evaluate(gt, pred, (100, 100), 1000)
        # 跳过无有效真值的图（全 ignore 的标注图，任何预测都是 FP）
        n_gt = len(gt["commands"]) - res["skipped_gt"]
        if n_gt == 0:
            print(f"  {png.name}: 无有效真值，跳过")
            continue
        row = {
            "name": png.name,
            "TP": res["TP"], "FP": res["FP"], "FN": res["FN"],
            "PQ": round(res["micro"]["PQ"] * 100, 3),
            "SQ": round(res["micro"]["SQ"] * 100, 3),
            "RQ": round(res["micro"]["RQ"] * 100, 3),
        }
        rows.append(row)
        tot["TP"] += res["TP"]; tot["FP"] += res["FP"]; tot["FN"] += res["FN"]
        tot["sum_iou"] += res["micro"]["SQ"] * res["TP"] if res["TP"] else 0
        if (i + 1) % 5 == 0:
            print(f"  {i+1}/{len(files)}  {png.name}: PQ={row['PQ']:.2f}%")

    denom = tot["TP"] + 0.5 * (tot["FP"] + tot["FN"])
    print("\n=== 汇总 ===")
    print(f"图数 {len(rows)}  TP={tot['TP']} FP={tot['FP']} FN={tot['FN']}")
    print(f"总体 PQ={100*tot['sum_iou']/denom if denom else 0:.2f}%")
    pos = [r for r in rows if r["PQ"] > 0]
    print(f"非零 PQ 的图: {len(pos)}/{len(rows)}")
    if pos:
        print(f"  最好: {max(pos, key=lambda r: r['PQ'])['name']} {max(r['PQ'] for r in pos):.2f}%")

    Path(args.out).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"明细 -> {args.out}")


if __name__ == "__main__":
    main()
