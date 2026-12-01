"""企业赛四任务整合入口。

把四个模块串成一条流水线，统一输出结构化 JSON：

    图纸文件
      ├─ 矢量分支 → features.py / graph.py / l0|l1 → 图元类别 + 实例
      ├─ 栅格分支 → detect.py（YOLO）→ 符号/目标 bbox
      ├─ 文字分支 → ocr.py → 文字块
      └─ 版面分支 → layout.py → title / bom / view / note 区域

输出 schema 在官方接口文档公布前先按下面的结构写，
拿到文档后只需要改 `to_submission()`。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_vector(svg_path: str, model=None, device="cpu"):
    """矢量分支：图元解析 + 分类 + 聚合。"""
    import torch
    from features import load_svg
    from aggregate import aggregate

    prims = load_svg(svg_path)
    if model is None:
        labels = ["wall"] * len(prims)   # 占位：无模型时全部判墙
    else:
        from graph import build_edges
        import numpy as np
        X = np.stack([p.feature_vector() for p in prims])
        ei, _ = build_edges(prims)
        n = len(prims)
        adj = torch.zeros(n, n, dtype=torch.bool)
        if ei.shape[1]:
            adj[ei[0], ei[1]] = True
        with torch.no_grad():
            logits = model(torch.tensor(X, dtype=torch.float32), adj)
        names = ["wall", "door", "window", "furniture"]
        labels = [names[int(i)] for i in logits.argmax(-1)]
    insts = aggregate(prims, labels, eps=3.0)
    return {
        "primitives": [{"id": p.pid, "category": lab} for p, lab in zip(prims, labels)],
        "instances": [{"category": c, "primitives": sorted(s)} for c, s in insts],
    }


def run_raster(image_path: str, det_weights: str | None = None, det_conf: float = 0.25):
    """栅格分支：目标检测。没有权重时返回空。"""
    if not det_weights:
        return {"detections": []}
    from detect import predict
    res = predict(image_path, det_weights, conf=det_conf)
    return {"detections": res}


def run_text(image_path: str, ocr_engine=None):
    """文字分支 + 版面分支。"""
    if ocr_engine is None:
        return {"text": [], "layout": []}
    from layout import analyze, to_json
    items = ocr_engine.read(image_path)
    # 需要图片尺寸，交给调用方传；这里用最大坐标兜底
    w = max((max(p[0] for p in it["box"]) for it in items), default=1000)
    h = max((max(p[1] for p in it["box"]) for it in items), default=1000)
    return {"text": items, "layout": to_json(analyze(items, w, h))}


def to_submission(page: dict) -> dict:
    """官方接口文档到手后，只改这个函数。"""
    return page


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--vector", help="对应 SVG 路径（若该页是矢量）")
    ap.add_argument("--det-weights")
    ap.add_argument("--out", default=str(ROOT / "results" / "page.json"))
    args = ap.parse_args()

    page = {"image": Path(args.image).name}
    if args.vector:
        page.update(run_vector(args.vector))
    page.update(run_raster(args.image, args.det_weights))
    page.update(run_text(args.image))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(to_submission(page), ensure_ascii=False, indent=1))
    print("->", args.out)


if __name__ == "__main__":
    main()
