"""统一数据加载接口 —— 官方数据到手后只改这个文件。

现在支持：SVG + 同名 JSON 标注（合成数据 / 官方若给矢量图元）。
待补：官方若给 JSON 图元列表、DXF、或带 bbox 的 COCO 格式，在这里加分支。

设计目标：上层（l0 / l1 / search / multitask）只依赖 `load_page` 的返回结构，
换数据源时不动它们。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from features import load_svg


@dataclass
class Page:
    path: Path
    prims: list                       # list[Primitive]
    X: np.ndarray                     # (N, F) 特征
    gt_labels: list | None = None     # 每图元类别
    gt_instances: list[tuple] | None = None   # [(category, set(pid))]
    image_size: tuple[float, float] | None = None
    meta: dict = field(default_factory=dict)

    @property
    def diag(self) -> float:
        if not self.prims:
            return 1.0
        pts = np.vstack([p.points for p in self.prims])
        return float(np.linalg.norm(np.ptp(pts, axis=0))) or 1.0


def load_page(path: str | Path, label_path: str | Path | None = None) -> Page:
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".svg":
        prims = load_svg(str(path))
        X = np.stack([p.feature_vector() for p in prims]) if prims else np.zeros((0, 12))
        lp = Path(label_path) if label_path else path.with_suffix(".json")
        gt_labels, gt_insts = None, None
        if lp.exists():
            ann = json.loads(lp.read_text())
            gt_labels = [p["category"] for p in ann["primitives"]]
            tmp: dict[str, set] = {}
            cats: dict[str, str] = {}
            for p in ann["primitives"]:
                tmp.setdefault(p["instance"], set()).add(p["id"])
                cats[p["instance"]] = p["category"]
            gt_insts = [(cats[k], v) for k, v in tmp.items()]
        return Page(path, prims, X, gt_labels, gt_insts)

    if suffix == ".json":
        return _load_json_primitives(path)

    raise NotImplementedError(
        f"暂不支持 {suffix}。官方数据若给 DXF/COCO/PNG，在 loader.py 里加一个分支即可。"
    )


def _load_json_primitives(path: Path) -> Page:
    """假设官方给的是「图元列表」JSON，字段尽力兼容。

    期望结构（容错）：
        {"primitives": [{"id":0, "type":"line", "points":[[x,y],...]}, ...],
         "instances": [...]}
    """
    data = json.loads(path.read_text())
    raw = data.get("primitives") or data.get("entities") or data.get("shapes") or []
    from features import Primitive
    prims = []
    for i, item in enumerate(raw):
        pts = item.get("points") or item.get("vertices") or []
        arr = np.array(pts, dtype=np.float64).reshape(-1, 2) if pts else np.zeros((0, 2))
        prims.append(Primitive(item.get("id", i), item.get("type", "path"), arr))
    X = np.stack([p.feature_vector() for p in prims]) if prims else np.zeros((0, 12))
    return Page(path, prims, X, meta={"raw_keys": list(data.keys())})


if __name__ == "__main__":
    import sys
    p = load_page(sys.argv[1] if len(sys.argv) > 1 else
                  str(Path(__file__).resolve().parent.parent / "data" / "synthetic" / "0000.svg"))
    print("图元", len(p.prims), "特征", p.X.shape, "对角线", round(p.diag, 1))
    print("真值类别数", len(p.gt_labels or []), "真值实例数", len(p.gt_instances or []))
