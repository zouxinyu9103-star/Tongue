#!/usr/bin/env python3
"""
去除文字标注 - 裁掉顶部200像素
生成干净数据集用于公平训练
"""
import cv2
from pathlib import Path
from tqdm import tqdm

INPUT_DIR = Path('dataset')
OUTPUT_DIR = Path('dataset_no_text')
CLASSES = ['心', '肝', '脾', '肺', '肾']

print("="*60)
print("生成无文字标注的干净数据集")
print("="*60)

OUTPUT_DIR.mkdir(exist_ok=True)

for cls in CLASSES:
    (OUTPUT_DIR / cls).mkdir(exist_ok=True)
    files = list((INPUT_DIR / cls).glob('*.bmp')) + list((INPUT_DIR / cls).glob('*.jpg'))

    print(f"\n[{cls}] {len(files)}张")
    for f in tqdm(files, desc=f"  {cls}"):
        img = cv2.imread(str(f))

        # 裁掉顶部200像素（文字区域）
        img_clean = img[200:, :, :]

        # 保存
        out_path = OUTPUT_DIR / cls / (f.stem + '.jpg')
        cv2.imwrite(str(out_path), img_clean, [cv2.IMWRITE_JPEG_QUALITY, 95])

print(f"\n{'='*60}")
print(f"完成！输出: {OUTPUT_DIR.absolute()}")
print("="*60)
