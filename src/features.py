"""SVG 图元解析 + 几何特征提取。

FloorPlanCAD 原始数据是矢量 SVG：一张平面图 = 一组图元（path/line/arc/circle），
每个图元有类别标签与实例归属。校赛的「图元语义 + 实例解析」就是：
    给每个图元分类  +  把属于同一物件的图元聚成实例。

本模块只依赖 numpy，用来把 SVG 拆成图元列表并算几何特征。
拿到官方数据后，只要把 `load_svg` 换成官方 loader 即可，下游不用动。
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

SVG_NS = "{http://www.w3.org/2000/svg}"

TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
CMD_ARGC = {"M": 2, "L": 2, "H": 1, "V": 1, "C": 6, "S": 4, "Q": 4, "T": 2, "A": 7, "Z": 0}


@dataclass
class Primitive:
    pid: int
    kind: str                 # path / line / circle / ellipse / polyline
    points: np.ndarray        # (N,2) 采样点
    n_cmds: int = 0           # 路径命令数
    is_closed: bool = False
    layer: str = ""           # SVG 里可能带 class / id / stroke，可用于弱监督
    extra: dict = field(default_factory=dict)

    # ---- 几何特征 ----
    @property
    def bbox(self) -> tuple[float, float, float, float]:
        x, y = self.points[:, 0], self.points[:, 1]
        return float(x.min()), float(y.min()), float(x.max()), float(y.max())

    @property
    def length(self) -> float:
        if len(self.points) < 2:
            return 0.0
        d = np.diff(self.points, axis=0)
        return float(np.hypot(d[:, 0], d[:, 1]).sum())

    @property
    def area(self) -> float:
        if len(self.points) < 3:
            return 0.0
        x, y = self.points[:, 0], self.points[:, 1]
        return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    def feature_vector(self) -> np.ndarray:
        x0, y0, x1, y1 = self.bbox
        w, h = max(x1 - x0, 1e-9), max(y1 - y0, 1e-9)
        diag = math.hypot(w, h)
        L = self.length
        # 端点方向（首尾连线角度）
        if len(self.points) >= 2:
            dx = self.points[-1, 0] - self.points[0, 0]
            dy = self.points[-1, 1] - self.points[0, 1]
            chord = math.hypot(dx, dy)
            ang = math.atan2(dy, dx)
        else:
            chord, ang = 0.0, 0.0
        straightness = chord / L if L > 0 else 0.0
        compactness = 4 * math.pi * self.area / (L * L) if L > 0 else 0.0
        return np.array([
            w, h, diag, L, self.area, straightness, compactness,
            math.sin(ang), math.cos(ang), math.log1p(self.n_cmds),
            float(self.is_closed), float(len(self.points)),
        ], dtype=np.float64)


def _tokenize(d: str) -> list[str]:
    return TOKEN_RE.findall(d)


def parse_path(d: str, samples_per_seg: int = 8) -> tuple[np.ndarray, int, bool]:
    """把 SVG path 的 d 属性采样成点序列。返回 (points, n_cmds, is_closed)。"""
    toks = _tokenize(d)
    pts: list[tuple[float, float]] = []
    cur = np.array([0.0, 0.0])
    start = np.array([0.0, 0.0])
    i, n_cmds, closed = 0, 0, False
    prev_cmd = ""

    while i < len(toks):
        tok = toks[i]
        if tok.isalpha():
            cmd = tok
            i += 1
        else:
            cmd = "L" if prev_cmd in ("M", "L") else prev_cmd  # 隐式重复
        n_cmds += 1
        up = cmd.upper()

        def nums(k):
            nonlocal i
            v = [float(x) for x in toks[i:i + k]]
            i += k
            return v

        if up == "Z":
            pts.append(tuple(start))
            cur = start.copy()
            closed = True
        elif up == "M":
            x, y = nums(2)
            cur = np.array([x, y]); start = cur.copy()
            pts.append(tuple(cur))
        elif up == "L":
            x, y = nums(2)
            cur = np.array([x, y]); pts.append(tuple(cur))
        elif up == "H":
            (x,) = nums(1)
            cur = np.array([x, cur[1]]); pts.append(tuple(cur))
        elif up == "V":
            (y,) = nums(1)
            cur = np.array([cur[0], y]); pts.append(tuple(cur))
        elif up in ("C", "S", "Q", "T"):
            argc = CMD_ARGC[up]
            v = nums(argc)
            if up in ("C", "S"):
                if len(v) == 6:
                    c1 = np.array(v[0:2]); c2 = np.array(v[2:4]); end = np.array(v[4:6])
                else:  # S
                    c2 = np.array(v[0:2]); end = np.array(v[2:4])
                    c1 = cur + (cur - pts[-1]) if len(pts) > 1 else cur
                for t in np.linspace(0, 1, samples_per_seg)[1:]:
                    p = (1 - t) ** 3 * cur + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t ** 2 * c2 + t ** 3 * end
                    pts.append(tuple(p))
                cur = end
            else:  # Q / T
                ctrl = np.array(v[0:2]); end = np.array(v[2:4])
                for t in np.linspace(0, 1, samples_per_seg)[1:]:
                    p = (1 - t) ** 2 * cur + 2 * (1 - t) * t * ctrl + t ** 2 * end
                    pts.append(tuple(p))
                cur = end
        elif up == "A":
            v = nums(7)
            rx, ry, phi, large, sweep, x, y = v
            end = np.array([x, y])
            # 圆弧用中点直线近似（够用于特征统计）
            for t in np.linspace(0, 1, samples_per_seg)[1:]:
                pts.append(tuple(cur + (end - cur) * t))
            cur = end
        else:
            i += 1
        prev_cmd = cmd

    arr = np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2))
    return arr, n_cmds, closed


def load_svg(path: str) -> list[Primitive]:
    """解析一个 SVG 文件 -> 图元列表。"""
    tree = ET.parse(path)
    root = tree.getroot()
    prims: list[Primitive] = []
    pid = 0
    for el in root.iter():
        tag = el.tag.replace(SVG_NS, "")
        layer = el.get("class") or el.get("id") or el.get("stroke") or ""
        if tag == "path" and el.get("d"):
            pts, n_cmds, closed = parse_path(el.get("d"))
            if len(pts):
                prims.append(Primitive(pid, "path", pts, n_cmds, closed, layer)); pid += 1
        elif tag == "line":
            x1, y1 = float(el.get("x1", 0)), float(el.get("y1", 0))
            x2, y2 = float(el.get("x2", 0)), float(el.get("y2", 0))
            prims.append(Primitive(pid, "line", np.array([[x1, y1], [x2, y2]]), 1, False, layer)); pid += 1
        elif tag == "circle":
            cx, cy, r = float(el.get("cx", 0)), float(el.get("cy", 0)), float(el.get("r", 0))
            th = np.linspace(0, 2 * math.pi, 24)
            prims.append(Primitive(pid, "circle", np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], 1), 1, True, layer)); pid += 1
        elif tag == "polyline" and el.get("points"):
            nums = [float(x) for x in re.split(r"[,\s]+", el.get("points").strip()) if x]
            arr = np.array(nums).reshape(-1, 2)
            prims.append(Primitive(pid, "polyline", arr, len(arr), False, layer)); pid += 1
    return prims


if __name__ == "__main__":
    demo = '<svg xmlns="http://www.w3.org/2000/svg"><path class="wall" d="M0 0 L100 0 L100 50 Z"/><line x1="0" y1="0" x2="0" y2="50"/><circle cx="30" cy="30" r="5"/></svg>'
    open("/tmp/_demo.svg", "w").write(demo)
    ps = load_svg("/tmp/_demo.svg")
    for p in ps:
        print(p.pid, p.kind, "len=%.1f" % p.length, "area=%.1f" % p.area, "closed=", p.is_closed, "feat=", np.round(p.feature_vector(), 3).tolist())
