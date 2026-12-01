"""类别编号三层转换（2026-11-11 更新）。

来源优先级：
  1. CADTransformer config/anno_config.py 的 RemapDict.mapping（公开源码，权威）
     https://github.com/VITA-Group/CADTransformer/blob/main/config/anno_config.py
  2. 我们对 FloorPlanCAD mask 的像素级核验（97%+ 置信度，但存在版本差异）
  3. README 的类别表（已确认与数据不一致，不可直接用）

三层编号：
  - 数据侧（SVG 里的 semantic-id）：RAW，1-35，其中 1=wall
  - 官方标准类别（论文/评测用）：STANDARD，1-35，其中 33=wall
  - 提交 JSON：submission = STANDARD - 1，范围 0-34；35 表示 ignore

注意：显式 semantic-id=35 是**真实类别**（parking spot），不是 ignore；
     只有「缺少 semantic-id 属性」才是 ignore=35。
"""
from __future__ import annotations

# 原始（数据侧）ID -> 官方标准 ID（1-35）
RAW_TO_STANDARD = {
    1: 33, 2: 34, 3: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 10: 8,
    11: 9, 12: 10, 13: 11, 14: 12, 15: 13, 16: 14, 17: 15,
    18: 16, 19: 17, 20: 20, 21: 21, 22: 18, 23: 19, 24: 22,
    25: 23, 26: 24, 27: 25, 28: 26, 29: 27, 30: 28,
    31: 29, 32: 30, 33: 35, 34: 31, 35: 32,
}

STANDARD_NAMES = {
    1: "single door", 2: "double door", 3: "sliding door", 4: "folding door",
    5: "revolving door", 6: "rolling door", 7: "window", 8: "bay window",
    9: "blind window", 10: "opening symbol", 11: "sofa", 12: "bed",
    13: "chair", 14: "table", 15: "TV cabinet", 16: "wardrobe", 17: "cabinet",
    18: "gas stove", 19: "sink", 20: "refrigerator", 21: "airconditioner",
    22: "bath", 23: "bath tub", 24: "washing machine", 25: "squat toilet",
    26: "urinal", 27: "toilet", 28: "stairs", 29: "elevator", 30: "escalator",
    31: "row chairs", 32: "parking spot", 33: "wall", 34: "curtain wall",
    35: "railing",
}

IGNORE_ID = 35          # 提交 JSON 里的 ignore
THING_MAX = 30          # 官方标准 1-30 是 Thing，31-35 是 Stuff


def to_official(raw_id: int) -> int:
    """数据侧 semantic-id -> 官方标准 ID（1-35）。"""
    return RAW_TO_STANDARD[int(raw_id)]


def to_submission_id(raw_id: int) -> int:
    """数据侧 semantic-id -> 提交 JSON 的 semanticIds（0-34）。"""
    return RAW_TO_STANDARD[int(raw_id)] - 1


def to_name(raw_id: int) -> str:
    return STANDARD_NAMES.get(RAW_TO_STANDARD.get(int(raw_id), 0), "unknown")


def is_thing(standard_id: int) -> bool:
    """官方标准 ID 是否属于 Thing（1-30）。"""
    return 1 <= int(standard_id) <= THING_MAX


def confidence(raw_id: int) -> str:
    """该映射的可信度标签。"""
    if int(raw_id) in (1, 2, 35):
        return "high"      # wall / curtain wall / parking spot，实测与源码一致
    return "medium"


if __name__ == "__main__":
    assert set(RAW_TO_STANDARD) == set(range(1, 36))
    assert set(RAW_TO_STANDARD.values()) == set(range(1, 36)), "必须是双射"
    for r in range(1, 36):
        assert 0 <= to_submission_id(r) <= 34
    print("映射表自检通过（35 项双射）")
    for r in (1, 2, 3, 33, 34, 35):
        print(f"  raw {r:2d} -> standard {RAW_TO_STANDARD[r]:2d} ({STANDARD_NAMES[RAW_TO_STANDARD[r]]}) "
              f"-> submission {to_submission_id(r)}")
