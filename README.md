# 建筑平面图多模态解析 / FloorPlanAnalyzer

建筑平面图的结构化信息提取工具，将工程图纸从位图转换为可用的结构化数据。

本项目为 2026 年第二届北京市大学生"人工智能+"创新大赛企业赛参赛作品，赛题由中国电信北京分公司提供。项目涵盖三个子任务：

- CAD 图元解析：从平面图中提取矢量线段
- OCR 文本提取：识别图纸中的文字及其坐标
- 工程表格检测：检测表格、行、单元格、表头与列

## 评测结果

| 任务 | 本地评测 | 官方评测 |
| --- | --- | --- |
| CAD 图元解析 | PQ 2.87% | 0.00% |
| OCR 文本提取 | F1@10px 38.6% | F1@5px 11.36% |
| 工程表格检测 | mAP50 90.6% | mAP50 79.45% |

官方总排名 44 / 55，总分 30.27。

表格检测在官方评测中达到 79.45%，位居参赛队伍中上游。CAD 官方评测为 0%，原因在于提交格式与官方评测器的坐标空间约定不一致，而非模型未产生输出。该问题源于提交前未使用官方评测器进行验证。

完整的技术复盘见 [docs/复盘_企业赛_2026-11-30.md](docs/复盘_企业赛_2026-11-30.md)。

## 方法概述

### CAD 图元解析

流程如下：

1. 对输入 PNG 做骨架化，将线条压为单像素中心线
2. 使用 RDP 折线简化（eps=0.5），将曲线拆分为直线段
3. 为每条候选线提取 13 维特征（长度、方向、颜色、平行线指示等）
4. 使用 RandomForest 二分类器判断线段是否为墙体
5. 共线合并，过滤长度小于 50px 的线段
6. 输出类别 32（wall）

统计表明，训练集中仅 35.75% 的图元被标注，因此本任务本质是从候选线中筛选被标注的图元。当前实现仅输出 wall 单一类别，而 wall 仅占全部目标组的 9.2%，构成 PQ 的理论上限。已尝试 35 类通用分类器、实例聚合、FloorCAD 预训练模型等方案，均未能超过当前效果，具体分析见复盘文档。

### OCR 文本提取

采用 rapidocr（ONNX 版本，不依赖 PaddlePaddle）。

关键问题在于锚点选择。官方标注使用 SVG text 元素的 x/y 坐标，对应文字基线，而非包围框左上角。以包围框左上角为锚点时 F1@10 为 0.001，改用左下角后达到 0.369，提升约 369 倍。

坐标归一化至 svg_native 空间（0-100），与标注的 viewBox 一致。置信度阈值最终取 0.1。

另曾尝试 PaddleOCR，其检测框在竖排文字上存在 30-45 像素的偏差，效果不如 rapidocr，故未采用。

### 工程表格检测

采用 YOLOv8s，训练五类目标：table、row、cell、header、column，在 RTX 4090 上训练 100 轮，耗时约 6 分钟。

关键参数为 max_det。默认值 300 会截断单图多达 1500 余个的单元格预测，调整为 1000 后，cell 类 AP 由 0.771 提升至 0.966，整体 mAP50 由 0.830 提升至 0.906。

header 类 AP 为 0.68，尝试调整 NMS 的 IoU 阈值未见改善，判断为模型自身能力限制。

## 代码结构

```
infer.py            CAD 单任务入口
infer_all.py        三任务统一入口
src/infer_line.py   CAD 管线
src/infer_ocr.py    OCR 管线
src/json_pq_eval.py PQ 评测（近似实现）
src/id_map.py       35 类编号映射
tools/svg2json.py   SVG 转标注 JSON
tools/eval_table.py COCO AP50/AP75 评测
```

模型权重（12MB 与 21MB）未包含在仓库中，见 [models/README.md](models/README.md)。

## 环境与使用

```bash
pip install -r requirements.txt
```

三任务统一推理：

```bash
python3 infer_all.py \
  --cad-dir <平面图目录> \
  --ocr-dir <平面图目录> \
  --table-dir <表格目录> \
  --outdir <输出目录>
```

单任务推理：

```bash
python3 infer.py --dir <目录> --outdir results --threshold 0.7 --min-len 30
python3 src/infer_ocr.py --dir <目录> --outdir results_ocr --min-score 0.1
```

## 评测说明

仓库中的 `src/json_pq_eval.py` 与 `tools/eval_table.py` 均为自行实现的近似评测，非官方脚本。官方评测脚本未随仓库分发（规避版权问题）。因此上文的"本地评测"数据仅用于相对比较，不可等同于官方成绩。

## 类别编号

数据集的标签体系存在三层编号，容易混淆：

- 数据侧（SVG 的 semantic-id）：1-35，其中 1 为 wall
- 官方标准类别：1-35，其中 33 为 wall
- 提交 JSON：标准编号减一，wall 提交为 32

完整映射见 `src/id_map.py`，为 35 类双射。编号映射错误将导致 PQ 归零。

## 经验教训

1. 仅输出单一类别存在理论上限。wall 仅占目标组的 9.2%，无论如何优化都无法突破该上限。
2. 模型内部指标与端到端指标不等价。U-Net 的像素 IoU 达到 0.307，但转换为矢量 PQ 后提升并不显著。
3. 不同评测需保证口径一致，样本量、评测器与坐标空间的不一致会显著干扰结论。
4. 提交前必须使用官方评测器验证，本项目的 CAD 官方评测为 0% 即源于此。

## 参考

- [CADTransformer (CVPR 2022)](https://github.com/VITA-Group/CADTransformer)
- [FloorPlanCAD (ICCV 2021)](https://floorplancad.github.io/)
- [RapidOCR](https://github.com/RapidAI/RapidOCR)
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)

## License

MIT
