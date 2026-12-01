# 图纸智析 / FloorPlanAnalyzer

把建筑平面图变成结构化数据。

这个项目是 2026 年第二届北京市大学生"人工智能+"创新大赛企业赛的参赛作品，赛题由
中国电信北京分公司给出。任务是把工程图纸从"一张图片"变成"能用的数据"，具体分三块：

- CAD 图元解析：从平面图里提取矢量线段
- OCR 文本提取：识别图纸上的文字和坐标
- 工程表格检测：找出表格、行、单元格、表头、列

我们三个任务都跑完了，结果也提交了。但成绩不算好，后面会老实说清楚。

## 结果

先放成绩，免得看完一堆技术细节才发现没用。

| 任务 | 本地评测 | 官方评测 |
| --- | --- | --- |
| CAD 图元解析 | PQ 2.87% | 0.00% |
| OCR 文本提取 | F1@10px 38.6% | F1@5px 11.36% |
| 工程表格检测 | mAP50 90.6% | mAP50 79.45% |

官方总排名 44 / 55，总分 30.27。

表格这块做得还不错，官方 79.45% 排在参赛队里中上。CAD 官方 0% 是因为提交格式没对上，
不是模型完全没跑出来 —— 这事儿我们没有在提交前用官方评估器验证，代价很大。

详细复盘在 [docs/复盘_企业赛_2026-11-30.md](docs/复盘_企业赛_2026-11-30.md)。

## 三个任务怎么做

### CAD 图元解析

思路是从 PNG 里用骨架化提取候选线段，然后用一个二分类器判断"这条线是不是墙"。

具体流程：

1. 骨架化，把线条压成一像素宽的中心线
2. RDP 折线简化（eps=0.5），把曲线拆成直线段
3. 每条候选线提 13 维特征（长度、方向、颜色、平行线指示等）
4. RandomForest 判断是不是 wall
5. 共线合并，长度小于 50px 的丢掉
6. 输出 class 32

一开始以为这是分类任务，后来统计才发现训练集里只有 35.75% 的图元被标注。所以本质是
"从几百条候选线里挑出被标注的那部分"。这个理解是对的，但我们只做了 wall 一个类 ——
而 wall 只占全部目标组的 9.2%，所以 PQ 天花板就在 9% 左右，怎么优化也上不去。

试过 35 类通用分类器、实例聚合、FloorCAD 预训练模型，都没跑通。教训写在复盘里了。

### OCR 文本提取

用 rapidocr（ONNX 版本，不依赖 PaddlePaddle）。

这里面最大的坑是锚点。官方 GT 用的是 SVG text 元素的 x/y，那是文字基线（baseline），
不是左上角。我们一开始用 bbox 左上角算，F1@10 只有 0.001；改成 bbox 左下角之后
F1@10 到 0.369，差了 369 倍。

坐标要归一化到 svg_native（0-100），因为 GT 的 viewBox 是 0-100。

置信度阈值最后定在 0.1（一开始用 0.3，漏了太多）。

也试过 PaddleOCR，但它的检测框在这批竖排文字上偏 30-45 像素，比 rapidocr 差很多，
所以最后没用。

### 工程表格检测

用 YOLOv8s 训练，5 个类：table / row / cell / header / column。

训练只花了 6 分钟（4090 上 100 轮）。

这里最值钱的经验是 max_det 参数。默认 max_det=300，但一张图最多有 1500 多个单元格，
300 会截断。改成 max_det=1000 之后：

- cell AP：0.771 → 0.966
- 整体 mAP50：0.830 → 0.906

header 一直不太行（AP 0.68），试过调 NMS 的 IoU 阈值，但调高反而更差，说明是模型本身
的问题，不是后处理。

## 代码结构

```
infer.py            CAD 单任务入口
infer_all.py        三任务统一入口
src/infer_line.py   CAD 管线
src/infer_ocr.py    OCR 管线
src/json_pq_eval.py PQ 评测（近似实现，不是官方脚本）
src/id_map.py       35 类三层编号映射
tools/svg2json.py   SVG 转 GT JSON
tools/eval_table.py COCO AP50/AP75 评测
```

模型文件比较大（12MB + 21MB），没放仓库里，见 [models/README.md](models/README.md)。

## 环境和用法

```bash
pip install -r requirements.txt
```

三任务一起跑：

```bash
python3 infer_all.py \
  --cad-dir <平面图目录> \
  --ocr-dir <平面图目录> \
  --table-dir <表格目录> \
  --outdir <输出目录>
```

单独跑：

```bash
python3 infer.py --dir <目录> --outdir results --threshold 0.7 --min-len 30
python3 src/infer_ocr.py --dir <目录> --outdir results_ocr --min-score 0.1
```

## 关于评测

仓库里的 `src/json_pq_eval.py` 和 `tools/eval_table.py` 都是我们自己写的近似实现，
**不是官方脚本**。官方脚本没有随仓库分发（避免版权问题），跑官方评测请用赛事方
提供的脚本。

所以上面的"本地评测"数字只能用来做相对比较，不能当官方成绩看。我们就是因为这一点
吃亏的。

## 类别编号

这个数据集的标签体系有三层编号，很容易搞错：

- 数据侧（SVG 的 semantic-id）：1-35，其中 1 是 wall
- 官方标准类别：1-35，其中 33 是 wall
- 提交 JSON：标准编号 - 1，所以 wall 提交 32

完整映射在 `src/id_map.py`，35 类双射。搞错这个会导致 PQ 直接归零。

## 踩过的坑

写在这里，可能对做类似任务的人有用：

1. **只做一个类别是死路。** wall 只占 9.2% 的目标组，做完也就 9 分。
2. **模型指标和端到端指标不是一回事。** 我们训的 U-Net 像素 IoU 0.307 看着还行，
   但转成矢量 PQ 只有 2.8%，统计上不显著。
3. **所有对比必须同口径。** 我们自己就被 25 张、200 张、400 张的样本混着说搞糊涂过。
4. **提交前必须用官方评估器自测。** 我们的 CAD 本地 2.87%，官方 0%，就是因为没做这一步。

## 参考

- [CADTransformer (CVPR 2022)](https://github.com/VITA-Group/CADTransformer)
- [FloorPlanCAD (ICCV 2021)](https://floorplancad.github.io/)
- [RapidOCR](https://github.com/RapidAI/RapidOCR)
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)

## License

MIT
