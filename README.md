# 舌诊 AI（Tongue Diagnosis）

基于舌象图像的中医脏腑分类项目，包含舌体分割、数据清洗、模型训练与集成、评估等完整流程代码。

## 目录说明

本仓库只包含**代码与文档**。数据集（`dataset*/`）、模型权重（`*.pth`/`*.pt`）、第三方分割仓库（`TongueSAM/`）等大文件未纳入版本控制，详见 `.gitignore`。

### 分割（Segmentation）
- `download_sam.py` / `parallel_download.py` — 下载 SAM / MobileSAM 权重
- `segment_all.py`、`segment_tonguesam.py`、`segment_v3_center.py`、`segment_v4_hsv.py` — 多种舌体分割方案
- `verify_tonguesam.py`、`check_v3.py` — 分割结果检查
- `SAM分割重训方案.md` — 分割重训设计文档

### 数据处理（Data）
- `generate_labels.py` — 生成标签（`labels_276.json`）
- `remove_text.py` / `remove_text_smart.py` — 去除图像水印文字
- `visualize_data.py` — 数据可视化
- `table_ocr_batch.py`、`setup_table_ocr.sh` — 表格 OCR 批处理
- `表格OCR模型对比.md`、`下载指南.md` — 相关文档

### 训练（Training）
- `train_general.py`、`train_improved.py`、`train_sam_v2.py` — 基础训练
- `train_ensemble.py`、`train_ensemble_attn.py`、`train_ensemble_attn_honest.py` — 集成 / 注意力模型训练
- `train_attn_v2.py`、`train_attn_v3.py` — 注意力模型迭代版本

### 评估与诊断（Eval / Inference）
- `eval_ensemble.py` — 集成模型评估
- `diagnose.py` — 推理诊断

## 复现

模型权重与数据集需另行获取后放置到对应目录（参见各脚本内路径配置）。
