# 图纸智析（FloorPlanAnalyzer）

> 建筑平面图的多模态智能解析与结构化提取
> 第二届北京市大学生"人工智能+"创新大赛 · 企业赛参赛项目

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## 项目简介

输入建筑平面图 PNG（1000×1000），输出三类结构化数据：

| 任务 | 输入 | 输出 | 指标 |
|---|---|---|---|
| **CAD 图元解析** | 平面图 PNG | 矢量图元 JSON | PQ 2.87%（本地） |
| **OCR 文本提取** | 平面图 PNG | 文本 + 坐标 JSON | F1@10px 0.386（本地） |
| **工程表格检测** | 表格 PNG（2480×3509） | 5 类检测框 JSON | mAP50 **0.906**（本地） |

**权威结果**：企业赛官方排行榜 **表格 79.45%（第 44/55）**，CAD 0%（见 [docs/复盘](docs/复盘_企业赛_2026-11-30.md)）。

---

## 快速开始

### 环境

```bash
pip install -r requirements.txt
```

### 推理

```bash
# 三任务一次跑完
python3 infer_all.py \
  --cad-dir <平面图目录> \
  --ocr-dir <平面图目录> \
  --table-dir <表格图目录> \
  --outdir <输出目录>

# 单任务
python3 infer.py --dir <平面图目录> --outdir results --threshold 0.7 --min-len 30
python3 src/infer_ocr.py --dir <平面图目录> --outdir results_ocr --min-score 0.1
```

### 模型

模型文件较大（12MB + 21MB），不随仓库分发。见 [models/README.md](models/README.md)。

---

## 技术方案

### CAD 图元解析

```
PNG → 骨架化 → RDP 折线简化(eps=0.5) → 候选线（几百条）
    → wall-vs-rest 二分类（RandomForest 40 棵，13 维特征）
    → 共线合并(angle_tol=2, dist_tol=3) → 长度过滤(>=50px)
    → 输出 class 32 (wall)
```

**关键洞察**：任务不是"识别线的类别"，而是"从几百条候选线里挑出被标注的评分图元"。
训练集只有 35.75% 的图元被标注。

**⚠️ 已知局限**：只输出 wall，PQ 天花板约 9.2%（wall 只占 9.2% 的目标组）。

### OCR 文本提取

```
PNG → rapidocr 检测 + 识别
    → bbox 左下角作为锚点（SVG 的 y 是基线，不是顶部）
    → 归一化到 svg_native 0-100
    → 置信度阈值 0.1
```

**关键发现**：锚点必须用 bbox **左下角**。
- 左上角：F1@10 = 0.001
- 左下角：F1@10 = **0.369**（369 倍差异）

### 工程表格检测

```
PNG(2480×3509) → YOLOv8s 检测（5 类）
    → COCO JSON: [x, y, w, h] + score
```

**训练**：RTX 4090 上 100 轮，6 分钟。

**关键发现**：`max_det` 参数。
- 默认 300：mAP50 = 0.830（cell 被截断）
- **max_det=1000**：mAP50 = **0.906**（cell 0.771 → 0.966）

---

## 类别映射

建筑平面图的标签体系有三层编号（数据侧 / 官方 / 提交），必须做映射。

详见 [docs/类别映射表.md](docs/类别映射表.md) 和 `src/id_map.py`：

```python
# 数据侧 raw 1 (wall) → 官方标准 33 → 提交 32
RAW_TO_STANDARD = {1: 33, 2: 34, 3: 1, ...}
```

---

## 评估

```bash
# CAD：本地近似 PQ（非官方）
python3 src/json_pq_eval.py --gt <gt.json> --pred <pred.json>

# OCR：官方评估脚本
python3 tools/ocr_eval_official.py <gt_dir> <pred_dir>

# 表格：COCO AP50/AP75
python3 tools/eval_table.py --gt <gt.json> --pred <pred_dir>
```

**⚠️ 重要**：所有本地指标都是近似评估（`Approximate PQ`），**不是官方分数**。

---

## 项目结构

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── infer.py                  # CAD 单任务
├── infer_all.py              # 三任务统一入口
├── src/
│   ├── infer_line.py         # CAD 管线
│   ├── infer_ocr.py          # OCR 管线
│   ├── infer_table.py        # 表格启发式（旧）
│   ├── json_pq_eval.py       # PQ 评估（近似）
│   └── id_map.py             # 35 类三层编号映射
├── tools/
│   ├── svg2json.py           # SVG → GT JSON
│   ├── ocr_eval_official.py  # 官方 OCR 评估
│   ├── eval_table.py         # COCO AP 评估
│   ├── yolo2coco.py          # YOLO txt → COCO JSON
│   └── ...
├── docs/
│   ├── 复盘_企业赛_2026-11-30.md   # ⭐ 最值得读
│   ├── 技术报告.md
│   └── 类别映射表.md
└── models/
    └── README.md             # 模型下载说明
```

---

## 重要教训（摘自复盘）

1. **先确认任务定义，再动手** — 我们花 3 周优化 wall，最后发现天花板只有 9%
2. **模型指标 ≠ 端到端指标** — U-Net 像素 IoU 0.307，转 PQ 不显著
3. **同口径对比** — 不同样本量/评估器混着说，自己都糊涂
4. **通用 ≠ 多个专用** — 35 类通用分类器把 wall 精度稀释了
5. **提交前必须用官方评估器自测**

完整复盘见 [docs/复盘_企业赛_2026-11-30.md](docs/复盘_企业赛_2026-11-30.md)。

---

## 引用

如果这个项目对你有帮助：

```bibtex
@misc{floorplananalyzer2026,
  author = {北京联合大学 热敏电组},
  title = {图纸智析: 建筑平面图的多模态智能解析},
  year = {2026},
  url = {https://github.com/<your-username>/floorplan-analyzer}
}
```

## 参考

- [CADTransformer (CVPR 2022)](https://github.com/VITA-Group/CADTransformer)
- [FloorPlanCAD (ICCV 2021)](https://floorplancad.github.io/)
- [RapidOCR](https://github.com/RapidAI/RapidOCR)
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)

## License

MIT License - 见 [LICENSE](LICENSE)
