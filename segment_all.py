#!/usr/bin/env python3
"""
SAM分割脚本 - 批量处理舌象图片
用HSV检测生成精确bbox，SAM分割舌体，背景高斯模糊
"""

import os
import cv2
import numpy as np
import torch
from pathlib import Path
from mobile_sam import sam_model_registry, SamPredictor
from tqdm import tqdm


def segment_tongue(image_path, sam_predictor):
    """
    用SAM分割舌体，背景高斯模糊

    Args:
        image_path: 输入图片路径
        sam_predictor: SAM预测器

    Returns:
        result: 分割后的RGB图(舌体清晰+背景模糊)
        best_mask: 二值mask
    """
    # 读取图片
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图片: {image_path}")

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    # Step 1: HSV肤色检测生成bbox
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 舌头颜色范围：红色+粉色区域
    mask_red1 = cv2.inRange(hsv, (0, 50, 50), (15, 255, 255))
    mask_red2 = cv2.inRange(hsv, (160, 50, 50), (180, 255, 255))
    mask_pink = cv2.inRange(hsv, (0, 20, 100), (20, 200, 255))
    tongue_mask = mask_red1 | mask_red2 | mask_pink

    # 形态学处理：闭合+膨胀
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    tongue_mask = cv2.morphologyEx(tongue_mask, cv2.MORPH_CLOSE, kernel)
    tongue_mask = cv2.dilate(tongue_mask, kernel, iterations=2)

    # 找最大连通区域的bbox
    contours, _ = cv2.findContours(tongue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, w_box, h_box = cv2.boundingRect(largest)

        # 扩展bbox 15%
        pad_x, pad_y = int(w_box * 0.15), int(h_box * 0.15)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + w_box + pad_x)
        y2 = min(h, y + h_box + pad_y)
        bbox = np.array([x1, y1, x2, y2])
    else:
        # fallback: 中间60%区域
        bbox = np.array([int(w*0.2), int(h*0.2), int(w*0.8), int(h*0.8)])

    # Step 2: SAM分割
    sam_predictor.set_image(img_rgb)
    masks, scores, _ = sam_predictor.predict(
        box=bbox,
        multimask_output=True
    )

    # 选最高分的mask
    best_mask = masks[scores.argmax()]

    # Step 3: 后处理mask
    # 形态学闭合填洞
    best_mask = cv2.morphologyEx(best_mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)

    # 只保留最大连通区域
    contours, _ = cv2.findContours(best_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        final_mask = np.zeros_like(best_mask)
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(final_mask, [largest], -1, 1, -1)
        best_mask = final_mask

    # Step 4: 背景高斯模糊（不填黑色！）
    blurred = cv2.GaussianBlur(img_rgb, (51, 51), 0)
    mask_3ch = np.stack([best_mask]*3, axis=-1)
    result = np.where(mask_3ch, img_rgb, blurred)

    return result, best_mask


def main():
    print("=" * 60)
    print("SAM舌象分割工具 v2")
    print("=" * 60)

    # 配置路径
    IMG_DIR = Path('dataset')
    OUT_DIR = Path('segmented_v2')
    SAM_CHECKPOINT = 'mobile_sam.pt'

    # 检查输入目录
    if not IMG_DIR.exists():
        print(f"❌ 错误: 输入目录不存在: {IMG_DIR}")
        return

    # 创建输出目录
    OUT_DIR.mkdir(exist_ok=True)
    print(f"✅ 输出目录: {OUT_DIR}")

    # 加载MobileSAM
    print(f"\n📦 加载MobileSAM模型: {SAM_CHECKPOINT}")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"   设备: {device.upper()}")

    try:
        sam = sam_model_registry['vit_t'](checkpoint=SAM_CHECKPOINT)
        sam = sam.to(device).eval()
        predictor = SamPredictor(sam)
        print("✅ 模型加载成功")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 统计图片数量
    classes = [d.name for d in IMG_DIR.iterdir() if d.is_dir()]
    if not classes:
        print(f"❌ 错误: {IMG_DIR} 下没有找到类别子目录")
        return

    print(f"\n📊 发现 {len(classes)} 个类别: {', '.join(classes)}")

    total_images = 0
    for cls in classes:
        count = len(list((IMG_DIR / cls).glob('*.[bB][mM][pP]'))) + \
                len(list((IMG_DIR / cls).glob('*.[jJ][pP][gG]'))) + \
                len(list((IMG_DIR / cls).glob('*.[pP][nN][gG]')))
        total_images += count
        print(f"   {cls}: {count}张")

    print(f"\n🎯 总计: {total_images}张图片")

    # 批量分割
    print("\n" + "=" * 60)
    print("开始分割...")
    print("=" * 60)

    success_count = 0
    error_count = 0
    error_files = []

    for cls in classes:
        # 创建输出子目录
        (OUT_DIR / cls).mkdir(exist_ok=True)

        # 获取所有图片
        img_files = list((IMG_DIR / cls).glob('*.[bB][mM][pP]')) + \
                    list((IMG_DIR / cls).glob('*.[jJ][pP][gG]')) + \
                    list((IMG_DIR / cls).glob('*.[pP][nN][gG]'))

        print(f"\n[{cls}] 处理 {len(img_files)} 张图片")

        for img_path in tqdm(img_files, desc=f"  {cls}"):
            try:
                # 分割
                result, mask = segment_tongue(str(img_path), predictor)

                # 保存为JPG（节省空间）
                out_path = OUT_DIR / cls / (img_path.stem + '.jpg')
                cv2.imwrite(str(out_path), cv2.cvtColor(result, cv2.COLOR_RGB2BGR))

                success_count += 1

            except Exception as e:
                error_count += 1
                error_files.append((img_path.name, str(e)))
                print(f"  ❌ 失败: {img_path.name} - {e}")

    # 汇总
    print("\n" + "=" * 60)
    print("分割完成")
    print("=" * 60)
    print(f"✅ 成功: {success_count}张")
    print(f"❌ 失败: {error_count}张")

    if error_files:
        print("\n失败文件列表:")
        for fname, err in error_files:
            print(f"  - {fname}: {err}")

    print(f"\n📁 输出目录: {OUT_DIR.absolute()}")
    print("\n💡 建议: 抽查3-5张分割结果，确认舌体完整、背景模糊")


if __name__ == '__main__':
    main()
