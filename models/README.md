# 模型文件

本仓库不包含模型权重（太大）。以下是获取方式：

## 1. CAD wall 分类器（12MB）

`direct_wall.pkl` — wall-vs-rest RandomForest 40 棵，13 维特征。

**训练方法**：

```bash
# 1. 生成候选线特征
python3 tools/make_line_dataset.py --out data/line_cls --limit 1000

# 2. 训练
python3 tools/train_line_cls.py --data data/line_cls --out models/direct_wall.pkl
```

## 2. 表格 YOLOv8s（21MB）

`table_yolov8s.pt` — 5 类检测（table/row/cell/header/column）。

**训练方法**：

```bash
# 1. COCO → YOLO 格式
python3 tools/prep_table_yolo.py \
  --coco <train.json> --images <train_images> --out data/table_yolo

# 2. 训练
yolo detect train data=data/table_yolo/data.yaml model=yolov8s.pt epochs=100 imgsz=640
```

## 3. OCR 模型

无需下载 — `rapidocr-onnxruntime` 自带模型，pip 安装即可。

```bash
pip install rapidocr-onnxruntime
```

## License 说明

模型权重由本项目训练，遵循 MIT License。
