#!/usr/bin/env python3
"""
使用TongueSAM批量分割舌头
输出：干净的舌头图片（背景填充均匀颜色）
"""
import numpy as np
import os, cv2, torch
from tqdm import tqdm
from pathlib import Path
from skimage import io, transform
from segment_anything import sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide
import sys
sys.path.insert(0, 'TongueSAM')
sys.path.insert(0, 'TongueSAM/segment_anything')
from segment.yolox import YOLOX

# 配置
INPUT_DIR = Path('dataset')
OUTPUT_DIR = Path('segmented_tonguesam')
CHECKPOINT = 'TongueSAM/pretrained_model/sam_vit_b.pth'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CLASSES = ['心', '肝', '脾', '肺', '肾']

print("="*60)
print("TongueSAM 舌头分割")
print("="*60)

# 加载模型
print(f"加载模型: {CHECKPOINT}")
sam_model = sam_model_registry['vit_b'](checkpoint=CHECKPOINT).to(DEVICE)
sam_model.eval()
segment_detector = YOLOX()
print(f"✅ 模型加载成功 ({DEVICE.upper()})")

OUTPUT_DIR.mkdir(exist_ok=True)
success, errors = 0, 0

for cls in CLASSES:
    (OUTPUT_DIR / cls).mkdir(exist_ok=True)
    img_files = list((INPUT_DIR / cls).glob('*.bmp')) + \
                list((INPUT_DIR / cls).glob('*.jpg'))

    print(f"\n[{cls}] 处理 {len(img_files)} 张")
    for img_path in tqdm(img_files, desc=f"  {cls}"):
        try:
            with torch.no_grad():
                # 读取图片
                image = io.imread(str(img_path))
                if image.shape[-1] > 3 and len(image.shape) == 3:
                    image = image[:, :, :3]
                if len(image.shape) == 2:
                    image = np.repeat(image[:, :, None], 3, axis=-1)

                # 预处理
                lower, upper = np.percentile(image, 0.5), np.percentile(image, 99.5)
                image_pre = np.clip(image, lower, upper)
                image_pre = (image_pre - image_pre.min()) / (image_pre.max() - image_pre.min()) * 255.0
                image_pre[image == 0] = 0
                image_pre = transform.resize(image_pre, (400, 400), order=3,
                                            preserve_range=True, mode='constant',
                                            anti_aliasing=True)
                image_pre = np.uint8(image_pre)

                # SAM编码
                H, W = 400, 400
                sam_transform = ResizeLongestSide(sam_model.image_encoder.img_size)
                resize_img = sam_transform.apply_image(image_pre)
                resize_img_tensor = torch.as_tensor(resize_img.transpose(2, 0, 1)).to(DEVICE)
                input_image = sam_model.preprocess(resize_img_tensor[None, :, :, :])
                image_embedding = sam_model.image_encoder(input_image)

                # YOLOX检测bbox
                boxes = segment_detector.get_prompt(image_pre)

                if boxes is not None:
                    box = sam_transform.apply_boxes(boxes, (H, W))
                    box_torch = torch.as_tensor(box, dtype=torch.float, device=DEVICE)
                else:
                    # 回退：使用中心区域
                    box_torch = torch.tensor([[W*0.2, H*0.3, W*0.8, H*0.8]],
                                            dtype=torch.float, device=DEVICE)

                # SAM解码mask
                sparse_emb, dense_emb = sam_model.prompt_encoder(
                    points=None, boxes=box_torch, masks=None
                )
                seg_prob, _ = sam_model.mask_decoder(
                    image_embeddings=image_embedding,
                    image_pe=sam_model.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_emb,
                    dense_prompt_embeddings=dense_emb,
                    multimask_output=False
                )

                mask = (seg_prob.cpu().squeeze().numpy() > 0.5).astype(np.uint8)
                mask = cv2.resize(mask, (W, H))

                # 应用mask：舌头清晰，背景填充灰色
                result = image_pre.copy()
                bg_color = np.array([128, 128, 128])
                result[mask == 0] = bg_color

                # 保存
                out_path = OUTPUT_DIR / cls / (img_path.stem + '.jpg')
                cv2.imwrite(str(out_path), cv2.cvtColor(result, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 92])
                success += 1

        except Exception as e:
            errors += 1
            print(f"\n  ❌ {img_path.name}: {e}")

print(f"\n{'='*60}")
print(f"完成: 成功 {success}, 失败 {errors}")
print(f"输出: {OUTPUT_DIR.absolute()}")
print("="*60)
