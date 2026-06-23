#!/usr/bin/env python3
"""可视化检查v3分割效果 - 原图/mask/结果三联图"""
import cv2
import numpy as np
import torch
from pathlib import Path
from mobile_sam import sam_model_registry, SamPredictor
from segment_v3_center import segment_tongue_center_point

device = 'cuda' if torch.cuda.is_available() else 'cpu'
sam = sam_model_registry['vit_t'](checkpoint='mobile_sam.pt')
sam = sam.to(device).eval()
predictor = SamPredictor(sam)

panels = []
for cls in ['心', '肝', '脾', '肺', '肾']:
    f = list(Path(f'dataset/{cls}').glob('*.bmp'))[0]
    img = cv2.imread(str(f))
    result, mask = segment_tongue_center_point(str(f), predictor)
    result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)

    # mask可视化
    mask_vis = np.stack([mask*255]*3, axis=-1).astype(np.uint8)

    # 缩放到统一高度
    H = 240
    def rz(im):
        h, w = im.shape[:2]
        return cv2.resize(im, (int(w*H/h), H))

    row = np.hstack([rz(img), rz(mask_vis), rz(result_bgr)])
    # 计算mask占比
    coverage = mask.sum() / (img.shape[0]*img.shape[1]) * 100
    cv2.putText(row, f'{cls} mask={coverage:.0f}%', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    panels.append(row)

# 对齐宽度
maxw = max(p.shape[1] for p in panels)
panels = [cv2.copyMakeBorder(p, 0,0,0,maxw-p.shape[1], cv2.BORDER_CONSTANT, value=(255,255,255)) for p in panels]
grid = np.vstack(panels)
cv2.imwrite('v3_check.jpg', grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
print('保存: v3_check.jpg (左=原图, 中=mask, 右=分割结果)')
for cls in ['心', '肝', '脾', '肺', '肾']:
    pass
