#!/bin/bash
# 表格OCR环境安装脚本

echo "========================================="
echo "表格OCR批量处理环境安装"
echo "========================================="

# 方案1：RapidTable (推荐优先尝试，速度快)
echo ""
echo "方案1: 安装 RapidTable (PaddleOCR核心)..."
pip install rapidocr-onnxruntime rapid-table openpyxl pandas tabulate -q
echo "✓ RapidTable 安装完成"

# 方案2：GOT-OCR2.0 (高精度方案)
echo ""
echo "方案2: 安装 GOT-OCR2.0 依赖 (需要时再下载模型)..."
pip install transformers>=4.30.0 einops timm pillow -q
echo "✓ GOT-OCR 依赖安装完成"

echo ""
echo "========================================="
echo "安装完成！"
echo "========================================="
echo ""
echo "使用方法："
echo ""
echo "【快速方案】RapidTable (推荐优先使用):"
echo "  python table_ocr_batch.py <输入目录> <输出目录> --engine rapid --format excel"
echo ""
echo "【高精度方案】GOT-OCR2.0 (准确率更高):"
echo "  python table_ocr_batch.py <输入目录> <输出目录> --engine got --format excel"
echo ""
echo "示例："
echo "  python table_ocr_batch.py ./mineru_output/tables ./ocr_results --engine rapid"
echo ""
