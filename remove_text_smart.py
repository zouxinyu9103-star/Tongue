#!/usr/bin/env python3
"""
智能检测并移除文字标注
自适应检测每张图的文字区域位置
"""
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

INPUT_DIR = Path('dataset')
OUTPUT_DIR = Path('dataset_clean')
CLASSES = ['心', '肝', '脾', '肺', '肾']

def detect_text_region(img):
    """
    检测图片中的文字区域
    返回：应该裁剪的起始行（如果没检测到文字返回0）
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 检查顶部、底部、左侧、右侧是否有深色文字
    # 策略：按行扫描，找到第一行"正常"的图像内容

    # 从上往下扫描
    for y in range(0, min(h//3, 400), 10):  # 最多检查前1/3或400像素
        row_slice = gray[y:y+50, :]

        # 检查这一行是否是"正常"舌象内容
        # 特征：均值在50-200之间，方差较大（有纹理）
        mean_val = row_slice.mean()
        std_val = row_slice.std()

        # 如果这一行看起来像正常内容（不是纯黑文字，也不是纯白背景）
        if 40 < mean_val < 220 and std_val > 15:
            # 找到正常内容起始位置，返回这之前的区域
            return max(0, y - 20)  # 留一点余地

    # 如果没检测到明显文字区域，返回0（不裁剪）
    return 0


print("="*60)
print("智能检测并移除文字标注")
print("="*60)

OUTPUT_DIR.mkdir(exist_ok=True)
stats = {'cropped': 0, 'unchanged': 0}

for cls in CLASSES:
    (OUTPUT_DIR / cls).mkdir(exist_ok=True)
    files = list((INPUT_DIR / cls).glob('*.bmp')) + list((INPUT_DIR / cls).glob('*.jpg'))

    print(f"\n[{cls}] {len(files)}张")
    for f in tqdm(files, desc=f"  {cls}"):
        img = cv2.imread(str(f))

        # 检测文字区域
        crop_start = detect_text_region(img)

        if crop_start > 0:
            # 裁掉文字区域
            img_clean = img[crop_start:, :, :]
            stats['cropped'] += 1
        else:
            # 没有文字，保持原样
            img_clean = img
            stats['unchanged'] += 1

        # 保存
        out_path = OUTPUT_DIR / cls / (f.stem + '.jpg')
        cv2.imwrite(str(out_path), img_clean, [cv2.IMWRITE_JPEG_QUALITY, 95])

print(f"\n{'='*60}")
print(f"完成: 裁剪{stats['cropped']}张, 保持{stats['unchanged']}张")
print(f"输出: {OUTPUT_DIR.absolute()}")
print("="*60)
