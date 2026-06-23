#!/usr/bin/env python3
"""
批量表格OCR处理脚本
支持两种引擎：
1. RapidTable (PaddleOCR) - 快速，适合简单表格
2. GOT-OCR2.0 - 高精度，适合复杂表格
"""

import os
import json
import argparse
from pathlib import Path
from tqdm import tqdm
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import torch

class TableOCRProcessor:
    def __init__(self, engine='rapid', output_format='excel', device='cuda'):
        self.engine = engine
        self.output_format = output_format
        self.device = device
        self.model = None
        self._init_model()

    def _init_model(self):
        if self.engine == 'rapid':
            self._init_rapid_table()
        elif self.engine == 'got':
            self._init_got_ocr()
        else:
            raise ValueError(f"Unknown engine: {self.engine}")

    def _init_rapid_table(self):
        """初始化 RapidTable (基于 PaddleOCR)"""
        try:
            from rapidocr_onnxruntime import RapidOCR
            from rapid_table import RapidTable, VisTable

            self.ocr_engine = RapidOCR()
            self.table_engine = RapidTable()
            print("✓ RapidTable initialized")
        except ImportError:
            print("❌ RapidTable not installed. Installing...")
            os.system("pip install rapidocr-onnxruntime rapid-table -q")
            from rapidocr_onnxruntime import RapidOCR
            from rapid_table import RapidTable
            self.ocr_engine = RapidOCR()
            self.table_engine = RapidTable()

    def _init_got_ocr(self):
        """初始化 GOT-OCR2.0"""
        try:
            from transformers import AutoModel, AutoTokenizer

            model_name = "stepfun-ai/GOT-OCR2_0"
            print(f"Loading GOT-OCR model from {model_name}...")

            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )
            self.model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                device_map=self.device,
                use_safetensors=True,
                pad_token_id=self.tokenizer.eos_token_id
            ).eval()

            if torch.cuda.is_available():
                self.model = self.model.to(torch.float16)

            print(f"✓ GOT-OCR initialized on {self.device}")
        except ImportError:
            print("❌ Transformers not installed. Installing...")
            os.system("pip install transformers>=4.30.0 einops timm -q")
            raise RuntimeError("Please restart after installation")

    def process_single_rapid(self, img_path):
        """使用 RapidTable 处理单张表格"""
        try:
            # OCR识别
            ocr_result, _ = self.ocr_engine(img_path)

            # 表格结构识别
            table_html_str, table_cell_bboxes, _ = self.table_engine(
                img_path, ocr_result
            )

            # 解析HTML为DataFrame
            if table_html_str:
                df = pd.read_html(table_html_str)[0]
                return {
                    'success': True,
                    'data': df,
                    'html': table_html_str,
                    'method': 'rapid'
                }
        except Exception as e:
            return {'success': False, 'error': str(e), 'method': 'rapid'}

    def process_single_got(self, img_path):
        """使用 GOT-OCR 处理单张表格"""
        try:
            # GOT-OCR 推理
            result = self.model.chat(
                self.tokenizer,
                img_path,
                ocr_type='format',  # 'format' 模式输出结构化表格
                render=False,
                gradio_input=False
            )

            # GOT-OCR 输出为 Markdown 格式
            # 解析为 DataFrame
            lines = result.strip().split('\n')
            table_data = []
            for line in lines:
                if '|' in line:
                    row = [cell.strip() for cell in line.split('|')[1:-1]]
                    if row and not all(cell in ['---', '--', '-', ''] for cell in row):
                        table_data.append(row)

            if table_data:
                df = pd.DataFrame(table_data[1:], columns=table_data[0])
                return {
                    'success': True,
                    'data': df,
                    'markdown': result,
                    'method': 'got'
                }
        except Exception as e:
            return {'success': False, 'error': str(e), 'method': 'got'}

    def process_single(self, img_path):
        """处理单张图片"""
        if self.engine == 'rapid':
            return self.process_single_rapid(img_path)
        elif self.engine == 'got':
            return self.process_single_got(img_path)

    def save_result(self, result, img_path, output_dir):
        """保存结果"""
        if not result['success']:
            return False

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        stem = Path(img_path).stem
        df = result['data']

        # 保存为不同格式
        if self.output_format == 'excel':
            output_path = output_dir / f"{stem}.xlsx"
            df.to_excel(output_path, index=False, engine='openpyxl')
        elif self.output_format == 'csv':
            output_path = output_dir / f"{stem}.csv"
            df.to_csv(output_path, index=False, encoding='utf-8-sig')
        elif self.output_format == 'html':
            output_path = output_dir / f"{stem}.html"
            df.to_html(output_path, index=False)
        elif self.output_format == 'markdown':
            output_path = output_dir / f"{stem}.md"
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(df.to_markdown(index=False))

        return True

    def batch_process(self, input_dir, output_dir, num_workers=4):
        """批量处理"""
        input_dir = Path(input_dir)
        img_files = list(input_dir.glob('*.jpg')) + list(input_dir.glob('*.png'))

        print(f"Found {len(img_files)} images")

        success_count = 0
        fail_count = 0

        # 单线程处理（GPU推理不适合多线程）
        if self.engine == 'got' or torch.cuda.is_available():
            for img_path in tqdm(img_files, desc="Processing"):
                result = self.process_single(str(img_path))
                if result['success']:
                    self.save_result(result, str(img_path), output_dir)
                    success_count += 1
                else:
                    fail_count += 1
                    print(f"✗ Failed: {img_path.name} - {result.get('error', 'Unknown')}")
        else:
            # CPU模式可以多线程
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                futures = {
                    executor.submit(self.process_single, str(img)): img
                    for img in img_files
                }

                for future in tqdm(as_completed(futures), total=len(img_files)):
                    img_path = futures[future]
                    result = future.result()
                    if result['success']:
                        self.save_result(result, str(img_path), output_dir)
                        success_count += 1
                    else:
                        fail_count += 1
                        print(f"✗ Failed: {img_path.name}")

        print(f"\n{'='*50}")
        print(f"✓ Success: {success_count}")
        print(f"✗ Failed: {fail_count}")
        print(f"Output directory: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Batch Table OCR Processing')
    parser.add_argument('input_dir', help='Input directory containing table images')
    parser.add_argument('output_dir', help='Output directory for results')
    parser.add_argument('--engine', choices=['rapid', 'got'], default='rapid',
                        help='OCR engine: rapid (fast) or got (accurate)')
    parser.add_argument('--format', choices=['excel', 'csv', 'html', 'markdown'],
                        default='excel', help='Output format')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device for inference')
    parser.add_argument('--workers', type=int, default=4,
                        help='Number of worker threads (CPU mode only)')

    args = parser.parse_args()

    processor = TableOCRProcessor(
        engine=args.engine,
        output_format=args.format,
        device=args.device
    )

    processor.batch_process(
        args.input_dir,
        args.output_dir,
        num_workers=args.workers
    )


if __name__ == '__main__':
    main()
