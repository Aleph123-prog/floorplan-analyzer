"""合成图纸生成器 —— 在官方数据到手前，先把 L0 全链路跑通。

生成内容：一张"房间平面图" = 4 条外墙 + 2 扇门（每条门 = 2 竖线 + 1 横线 + 1 弧）
+ 2 扇窗（矩形 4 条线）+ 若干家具线。
同时输出标注 JSON：每个图元的类别 + 归属实例。

这样 features.py / aggregate.py / pq.py 都能被真实跑一遍，
官方数据一到，只需要换 loader。
"""
from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "synthetic"


def _path_d(pts, close=False) -> str:
    d = f"M {pts[0][0]} {pts[0][1]}"
    for x, y in pts[1:]:
        d += f" L {x} {y}"
    return d + (" Z" if close else "")


def _arc_d(p0, p1, r) -> str:
    """门扇：从 p0 画四分之一圆弧到 p1。"""
    (x0, y0), (x1, y1) = p0, p1
    return f"M {x0} {y0} A {r} {r} 0 0 1 {x1} {y1}"


def generate(idx: int, seed: int | None = None) -> dict:
    rng = random.Random(seed if seed is not None else idx)
    W, H = 1000, 800
    m = rng.randint(30, 60)
    corners = [(m, m), (W - m, m), (W - m, H - m), (m, H - m)]

    shapes: list[dict] = []

    def add(kind, d, cat, inst):
        shapes.append({"kind": kind, "d": d, "category": cat, "instance": inst})

    # 外墙：4 条线，同属一个 wall 实例
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        add("line", _path_d([a, b]), "wall", "wall_0")

    # 门：2 竖线 + 1 横线 + 1 弧
    for k in range(2):
        x = rng.randint(150, W - 300)
        y = rng.randint(120, H - 350)
        w, h = rng.randint(70, 110), rng.randint(140, 180)
        add("line", _path_d([(x, y), (x, y + h)]), "door", f"door_{k}")
        add("line", _path_d([(x + w, y), (x + w, y + h)]), "door", f"door_{k}")
        add("line", _path_d([(x, y), (x + w, y)]), "door", f"door_{k}")
        add("arc", _arc_d((x + w, y), (x + w, y + h), h), "door", f"door_{k}")

    # 窗：矩形 4 条线
    for k in range(2):
        x = rng.randint(120, W - 400)
        y = rng.randint(100, H - 300)
        w, h = rng.randint(120, 220), rng.randint(40, 70)
        pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)]
        for i in range(4):
            add("line", _path_d([pts[i], pts[i + 1]]), "window", f"window_{k}")

    # 家具：零散短线（噪声，不成实例）
    for k in range(rng.randint(3, 7)):
        x, y = rng.randint(100, W - 200), rng.randint(100, H - 200)
        w, h = rng.randint(20, 90), rng.randint(20, 90)
        add("line", _path_d([(x, y), (x + w, y + h)]), "furniture", f"furn_{k}")

    # ---- 写 SVG ----
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d">' % (W, H)]
    for s in shapes:
        svg.append(f'<path class="{s["category"]}" d="{s["d"]}" fill="none" stroke="black"/>')
    svg.append("</svg>")
    (OUT / f"{idx:04d}.svg").write_text("\n".join(svg))

    # ---- 写标注 ----
    ann = {"image": f"{idx:04d}.svg", "primitives": []}
    for pid, s in enumerate(shapes):
        ann["primitives"].append({"id": pid, "category": s["category"], "instance": s["instance"]})
    (OUT / f"{idx:04d}.json").write_text(json.dumps(ann, ensure_ascii=False, indent=1))
    return ann


def main(n: int = 60) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        generate(i)
    print(f"已生成 {n} 张合成图纸 -> {OUT}")


if __name__ == "__main__":
    main()
