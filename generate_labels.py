#!/usr/bin/env python3
"""生成labels_276.json标签文件"""

import json
from pathlib import Path

dataset_dir = Path('dataset')
classes = ['心', '肝', '脾', '肺', '肾']

labels = {}
for cls in classes:
    cls_dir = dataset_dir / cls
    for img_file in cls_dir.glob('*'):
        if img_file.suffix.lower() in ['.jpg', '.bmp', '.png']:
            labels[img_file.name] = cls

data = {
    'classes': classes,
    'labels': labels
}

with open('labels_276.json', 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print(f"✅ 生成标签文件: labels_276.json")
print(f"   总计 {len(labels)} 张图片")
for cls in classes:
    count = sum(1 for v in labels.values() if v == cls)
    print(f"   {cls}: {count}张")
