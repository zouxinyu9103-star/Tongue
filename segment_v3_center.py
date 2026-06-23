#!/usr/bin/env python3
"""
SAM分割v3 - 中心点prompt策略
舌头始终在图片中心偏下，用中心点prompt分割
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from mobile_sam import sam_model_registry, SamPredictor
from tqdm import tqdm


def segment_tongue_center_point(image_path, sam_predictor):
    """用中心点prompt分割舌头"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取: {image_path}")

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    # 舌头通常在中心偏下位置，给多个中心点prompt
    center_points = np.array([
        [w // 2, int(h * 0.55)],      # 中心稍下
        [w // 2, int(h * 0.5)],       # 正中心
        [int(w * 0.45), int(h * 0.55)],  # 左偏
        [int(w * 0.55), int(h * 0.55)],  # 右偏
    ])
    point_labels = np.array([1, 1, 1, 1])  # 全是前景点

    sam_predictor.set_image(img_rgb)
    masks, scores, _ = sam_predictor.predict(
        point_coords=center_points,
        point_labels=point_labels,
        multimask_output=True
    )

    # 选最高分的mask
    best_mask = masks[scores.argmax()]

    # 后处理：只保留中心连通区域
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    best_mask = cv2.morphologyEx(best_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)

    # 找最大连通域（确保是中心的舌头）
    contours, _ = cv2.findContours(best_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        # 选择面积最大且接近中心的区域
        center_y, center_x = h // 2, w // 2
        best_contour = max(contours, key=lambda c: cv2.contourArea(c))
        M = cv2.moments(best_contour)
        if M['m00'] > 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
            # 如果质心太偏离中心，重新选择
            if abs(cx - center_x) > w * 0.3 or abs(cy - center_y) > h * 0.3:
                # 选择离中心最近的大区域
                candidates = sorted(contours, key=cv2.contourArea, reverse=True)[:3]
                best_dist = float('inf')
                for c in candidates:
                    M = cv2.moments(c)
                    if M['m00'] > 0:
                        cx = int(M['m10'] / M['m00'])
                        cy = int(M['m01'] / M['m00'])
                        dist = (cx - center_x)**2 + (cy - center_y)**2
                        if dist < best_dist:
                            best_dist = dist
                            best_contour = c

        final_mask = np.zeros_like(best_mask)
        cv2.drawContours(final_mask, [best_contour], -1, 1, -1)
        best_mask = final_mask

    # 背景高斯模糊
    blurred = cv2.GaussianBlur(img_rgb, (51, 51), 0)
    mask_3ch = np.stack([best_mask]*3, axis=-1)
    result = np.where(mask_3ch, img_rgb, blurred)

    return result, best_mask


def main():
    print("="*60)
    print("SAM分割v3 - 中心点Prompt")
    print("="*60)

    IMG_DIR = Path('dataset')
    OUT_DIR = Path('segmented_v3')
    SAM_CHECKPOINT = 'mobile_sam.pt'

    OUT_DIR.mkdir(exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    sam = sam_model_registry['vit_t'](checkpoint=SAM_CHECKPOINT)
    sam = sam.to(device).eval()
    predictor = SamPredictor(sam)
    print(f"✅ 模型加载成功 (设备: {device.upper()})")

    success = 0
    errors = 0

    for cls in ['心', '肝', '脾', '肺', '肾']:
        (OUT_DIR / cls).mkdir(exist_ok=True)
        img_files = list((IMG_DIR / cls).glob('*.[bB][mM][pP]')) + \
                    list((IMG_DIR / cls).glob('*.[jJ][pP][gG]'))

        print(f"\n[{cls}] 处理 {len(img_files)} 张")
        for img_path in tqdm(img_files, desc=f"  {cls}"):
            try:
                result, mask = segment_tongue_center_point(str(img_path), predictor)
                out_path = OUT_DIR / cls / (img_path.stem + '.jpg')
                cv2.imwrite(str(out_path), cv2.cvtColor(result, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 90])
                success += 1
            except Exception as e:
                errors += 1
                print(f"  ❌ {img_path.name}: {e}")

    print(f"\n{'='*60}")
    print(f"分割完成: 成功{success}张, 失败{errors}张")
    print(f"输出目录: {OUT_DIR.absolute()}")
    print("="*60)


if __name__ == '__main__':
    main()
