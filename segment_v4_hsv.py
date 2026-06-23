#!/usr/bin/env python3
"""
v4精准舌头分割 - HSV颜色+位置约束，无需SAM
策略：舌头=中心下方+粉红色+最大连通域
"""
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm


def segment_tongue_hsv_precise(image_path):
    """HSV精准分割舌头"""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取: {image_path}")

    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 精准舌头颜色阈值（基于统计）
    lower = np.array([0, 55, 80])      # H:0-15, S>55, V>80
    upper = np.array([18, 160, 230])
    tongue_mask = cv2.inRange(hsv, lower, upper)

    # 位置约束：只保留中心下方区域 (舌头总在这)
    roi_mask = np.zeros((h, w), dtype=np.uint8)
    # 中心矩形区域：x: 25%-75%, y: 35%-75%
    x1, x2 = int(w * 0.25), int(w * 0.75)
    y1, y2 = int(h * 0.35), int(h * 0.75)
    roi_mask[y1:y2, x1:x2] = 255

    # 合并颜色和位置约束
    tongue_mask = cv2.bitwise_and(tongue_mask, roi_mask)

    # 形态学处理
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tongue_mask = cv2.morphologyEx(tongue_mask, cv2.MORPH_CLOSE, kernel)
    tongue_mask = cv2.dilate(tongue_mask, kernel, iterations=1)

    # 选择最大连通域（舌头主体）
    contours, _ = cv2.findContours(tongue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        final_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(final_mask, [largest], -1, 255, -1)

        # 适度膨胀确保边缘完整
        final_mask = cv2.dilate(final_mask, kernel, iterations=1)
    else:
        final_mask = tongue_mask

    # 创建分割结果：舌头清晰裁剪，背景填充均值灰
    mask_bool = (final_mask > 0)
    result = img.copy()
    # 背景填充图片边缘颜色均值
    border_color = [
        int(np.mean([img[:20,:,:].mean(), img[-20:,:,:].mean(), img[:,:20,:].mean(), img[:,-20:,:].mean()]))
        for _ in range(3)
    ]
    result[~mask_bool] = border_color

    return result, final_mask


def main():
    print("="*60)
    print("v4精准HSV舌头分割 (颜色+位置)")
    print("="*60)

    IMG_DIR = Path('dataset')
    OUT_DIR = Path('segmented_v4')
    OUT_DIR.mkdir(exist_ok=True)

    success, errors = 0, 0

    for cls in ['心', '肝', '脾', '肺', '肾']:
        (OUT_DIR / cls).mkdir(exist_ok=True)
        files = list((IMG_DIR / cls).glob('*.[bB][mM][pP]')) + \
                list((IMG_DIR / cls).glob('*.[jJ][pP][gG]'))

        print(f"\n[{cls}] 处理 {len(files)} 张")
        for f in tqdm(files, desc=f"  {cls}"):
            try:
                result, mask = segment_tongue_hsv_precise(str(f))
                out_path = OUT_DIR / cls / (f.stem + '.jpg')
                cv2.imwrite(str(out_path), result, [cv2.IMWRITE_JPEG_QUALITY, 92])
                success += 1
            except Exception as e:
                errors += 1
                print(f"  ❌ {f.name}: {e}")

    print(f"\n{'='*60}")
    print(f"完成: 成功{success}, 失败{errors}")
    print(f"输出: {OUT_DIR.absolute()}")
    print("="*60)


if __name__ == '__main__':
    main()
