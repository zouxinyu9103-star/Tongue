#!/usr/bin/env python3
"""可视化数据集样本 - 快速预览各类图片"""

import cv2
import numpy as np
from pathlib import Path

def create_grid(images, grid_size=(3, 5), resize=(300, 200)):
    """创建图片网格"""
    rows, cols = grid_size
    h, w = resize
    grid = np.ones((rows * h, cols * w, 3), dtype=np.uint8) * 255

    for i, img in enumerate(images[:rows*cols]):
        if img is None:
            continue
        row = i // cols
        col = i % cols
        img_resized = cv2.resize(img, (w, h))
        grid[row*h:(row+1)*h, col*w:(col+1)*w] = img_resized

    return grid

# 收集每类前15张图
output_dir = Path('visualization')
output_dir.mkdir(exist_ok=True)

for cls in ['心', '肝', '脾', '肺', '肾']:
    img_files = list(Path(f'dataset/{cls}').glob('*'))[:15]
    images = []

    for f in img_files:
        img = cv2.imread(str(f))
        if img is not None:
            images.append(img)

    grid = create_grid(images, grid_size=(3, 5), resize=(360, 270))
    output_path = output_dir / f'{cls}_grid.jpg'
    cv2.imwrite(str(output_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f'✅ {cls}: {len(images)}张 -> {output_path}')

# 创建混合预览（每类3张）
mixed_images = []
for cls in ['心', '肝', '脾', '肺', '肾']:
    files = list(Path(f'dataset/{cls}').glob('*'))[:3]
    for f in files:
        img = cv2.imread(str(f))
        if img is not None:
            mixed_images.append(img)

mixed_grid = create_grid(mixed_images, grid_size=(3, 5), resize=(360, 270))
cv2.imwrite(str(output_dir / 'mixed_preview.jpg'), mixed_grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f'\n✅ 混合预览: {len(mixed_images)}张 -> visualization/mixed_preview.jpg')
