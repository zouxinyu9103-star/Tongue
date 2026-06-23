#!/usr/bin/env python3
"""
快速验证TongueSAM分割质量
生成对比图：原图 vs 分割结果
"""
import cv2
import numpy as np
from pathlib import Path

print("验证TongueSAM分割质量")

orig_dir = Path('dataset')
seg_dir = Path('segmented_tonguesam')

if not seg_dir.exists():
    print(f"❌ {seg_dir} 不存在，分割可能未完成")
    exit(1)

panels = []
for cls in ['心', '肝', '脾', '肺', '肾']:
    orig_file = list((orig_dir / cls).glob('*.bmp'))[0]
    seg_file = seg_dir / cls / (orig_file.stem + '.jpg')

    if not seg_file.exists():
        print(f"⚠️  {cls} 类分割文件不存在")
        continue

    orig = cv2.imread(str(orig_file))
    seg = cv2.imread(str(seg_file))

    # 统一高度
    H = 300
    orig = cv2.resize(orig, (int(orig.shape[1]*H/orig.shape[0]), H))
    seg = cv2.resize(seg, (int(seg.shape[1]*H/seg.shape[0]), H))

    # 拼接
    row = np.hstack([orig, seg])

    # 标注
    cv2.putText(row, f'{cls}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1.5, (0, 255, 0), 3)
    cv2.putText(row, 'Original', (orig.shape[1]//2-80, H-20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(row, 'TongueSAM', (orig.shape[1] + seg.shape[1]//2-100, H-20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    panels.append(row)

# 对齐宽度
maxw = max(p.shape[1] for p in panels)
panels = [cv2.copyMakeBorder(p, 0, 0, 0, maxw-p.shape[1],
                             cv2.BORDER_CONSTANT, value=(0,0,0))
          for p in panels]

# 拼接
grid = np.vstack(panels)
cv2.imwrite('tonguesam_check.jpg', grid, [cv2.IMWRITE_JPEG_QUALITY, 90])

print(f"✅ 保存对比图: tonguesam_check.jpg")

# 统计
total = 0
for cls in ['心', '肝', '脾', '肺', '肾']:
    count = len(list((seg_dir / cls).glob('*.jpg')))
    print(f"   {cls}: {count}张")
    total += count
print(f"   总计: {total}张")
