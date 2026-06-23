#!/usr/bin/env python3
"""诊断SAM分割质量 - 检查mask覆盖比例和位置"""

import cv2
import numpy as np
import torch
from pathlib import Path
from mobile_sam import sam_model_registry, SamPredictor

device = 'cuda' if torch.cuda.is_available() else 'cpu'
sam = sam_model_registry['vit_t'](checkpoint='mobile_sam.pt')
sam = sam.to(device).eval()
predictor = SamPredictor(sam)

def diagnose(image_path):
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    # HSV bbox检测
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask_red1 = cv2.inRange(hsv, (0, 50, 50), (15, 255, 255))
    mask_red2 = cv2.inRange(hsv, (160, 50, 50), (180, 255, 255))
    mask_pink = cv2.inRange(hsv, (0, 20, 100), (20, 200, 255))
    tongue_mask = mask_red1 | mask_red2 | mask_pink

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tongue_mask = cv2.morphologyEx(tongue_mask, cv2.MORPH_CLOSE, kernel)
    tongue_mask = cv2.dilate(tongue_mask, kernel, iterations=2)

    hsv_coverage = tongue_mask.sum() / 255 / (h * w) * 100

    contours, _ = cv2.findContours(tongue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, w_box, h_box = cv2.boundingRect(largest)
        pad_x, pad_y = int(w_box * 0.15), int(h_box * 0.15)
        x1 = max(0, x - pad_x); y1 = max(0, y - pad_y)
        x2 = min(w, x + w_box + pad_x); y2 = min(h, y + h_box + pad_y)
        bbox = np.array([x1, y1, x2, y2])
        bbox_area = (x2-x1)*(y2-y1)/(h*w)*100
    else:
        bbox = np.array([int(w*0.2), int(h*0.2), int(w*0.8), int(h*0.8)])
        bbox_area = 36.0
        x1=y1=x2=y2=-1

    # SAM分割
    predictor.set_image(img_rgb)
    masks, scores, _ = predictor.predict(box=bbox, multimask_output=True)
    best_mask = masks[scores.argmax()]
    sam_coverage = best_mask.sum() / (h * w) * 100

    return {
        'file': Path(image_path).name,
        'hsv_coverage': hsv_coverage,
        'bbox': (x1,y1,x2,y2),
        'bbox_area': bbox_area,
        'sam_coverage': sam_coverage,
        'sam_score': scores.max()
    }

print("诊断SAM分割质量")
print("="*80)
print(f"{'文件':<20}{'HSV占比':>10}{'bbox占比':>10}{'SAM占比':>10}{'SAM分数':>10}")
print("-"*80)

for cls in ['心','肝','脾','肺','肾']:
    files = list(Path(f'dataset/{cls}').glob('*.bmp'))[:2]
    for f in files:
        r = diagnose(str(f))
        print(f"{cls+'/'+r['file']:<20}{r['hsv_coverage']:>9.1f}%{r['bbox_area']:>9.1f}%{r['sam_coverage']:>9.1f}%{r['sam_score']:>10.3f}")
