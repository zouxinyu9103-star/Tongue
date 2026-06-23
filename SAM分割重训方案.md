# SAM舌诊v2 全流程方案

**日期**: 2026-06-10
**目标**: 用SAM分割替代粗暴裁剪，重新训练分类模型，准确率≥93.9%
**运行环境**: AutoDL GPU服务器

---

## 背景：为什么要重做

### 当前方案的问题
- `smart_crop` 用HSV检测橙色水印→裁剪顶部25-45%
- 训练集有水印所以能裁对，但**推理时用户上传的图没水印**，裁剪逻辑失效
- 即使训练集裁剪也太粗暴：砍掉了舌根/舌苔/部分有效区域
- 实测：两张新图预测��脾/心，实际有一张是肾（肾的特征在舌苔，被裁了）

### 之前SAM失败的复盘（40.4% vs 62.8%）
| 失败点 | 原因 | 本次修复 |
|--------|------|---------|
| point prompt精度差 | 中心点不一定在舌体上 | → 用bbox prompt |
| bbox不准 | 用的是固定比例 | → HSV肤色检测生成精确bbox |
| 黑色填充 | ResNet把黑色当特征 | → 高斯模糊替代黑色填充 |
| 紧凑裁剪 | 改变舌体宽高比 | → 保留原图尺寸，只模糊背景 |
| CPU精度 | MobileSAM在CPU上精度降低 | → AutoDL GPU解决 |

---

## 技术方案

### Phase 1: SAM分割优化

```python
# 核心思路：保留原图尺寸，舌体清晰+背景模糊
def segment_tongue(image_path, sam_predictor):
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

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
        x, y, w, h = cv2.boundingRect(largest)
        # 扩展bbox 15%
        pad_x, pad_y = int(w * 0.15), int(h * 0.15)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(img.shape[1], x + w + pad_x)
        y2 = min(img.shape[0], y + h + pad_y)
        bbox = np.array([x1, y1, x2, y2])
    else:
        # fallback: 中间60%区域
        h, w = img.shape[:2]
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

    # Step 4: 背景模糊（不填黑色！）
    blurred = cv2.GaussianBlur(img_rgb, (51, 51), 0)
    mask_3ch = np.stack([best_mask]*3, axis=-1)
    result = np.where(mask_3ch, img_rgb, blurred)

    return result, best_mask
```

### Phase 2: 批量分割312张

```python
# segment_all.py
import os, cv2, numpy as np, torch
from pathlib import Path
from mobile_sam import sam_model_registry, SamPredictor

# 加载MobileSAM
device = 'cuda' if torch.cuda.is_available() else 'cpu'
sam = sam_model_registry['vit_t'](checkpoint='mobile_sam.pt')
sam = sam.to(device).eval()
predictor = SamPredictor(sam)

IMG_DIR = Path('分类结果')
OUT_DIR = Path('segmented_v2')
OUT_DIR.mkdir(exist_ok=True)

for cls in ['心','肝','脾','肺','肾']:
    (OUT_DIR / cls).mkdir(exist_ok=True)
    for img_path in (IMG_DIR / cls).glob('*.[jJ][pP][gG]'):
        result, mask = segment_tongue(str(img_path), predictor)
        out_path = OUT_DIR / cls / img_path.name
        cv2.imwrite(str(out_path), cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
    print(f'{cls} done')
```

### Phase 3: 重新训练

```python
# train_sam_v2.py - 与train_312_5fold.py几乎相同
# 关键区别:
# 1. 数据源改为 segmented_v2/ (SAM分割后的图)
# 2. 不做smart_crop (已经分割好了)
# 3. 其他超参不变: ResNet18 + Focal Loss + 20epoch + TTA

# Dataset中去掉smart_crop:
class TongueDS(Dataset):
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert('RGB')
        # 不裁剪！直接用分割后的图
        return self.tf(img), self.labels[i]
```

### Phase 4: 更新Web系统

```python
# app.py 推理流程更新:
# 1. 用户上传图片
# 2. MobileSAM分割 → 背景模糊
# 3. ResNet18分类
# 4. 返回结果

def predict_image(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    # SAM分割
    segmented = segment_tongue_for_inference(img, sam_predictor)
    # 分类
    tensor = test_tf(segmented).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), 1).squeeze().numpy()
    ...
```

---

## AutoDL 部署步骤

### 1. 上传文件到AutoDL
```bash
# 需要上传的文件:
# - 分类结果/ (312张原图，5个子目录)
# - mobile_sam.pt (SAM权重，38MB)
# - labels_312.json
# - segment_all.py (Phase 2脚本)
# - train_sam_v2.py (Phase 3脚本)
```

### 2. 环境安装
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install mobile-sam timm Pillow numpy scikit-learn opencv-python
```

### 3. 执行顺序
```bash
# Step 1: 分割所有312张图
python segment_all.py
# 检查: segmented_v2/ 应有312张图，抽样看分割质量

# Step 2: 训练分类模型
python train_sam_v2.py
# 输出: 5-fold CV准确率 + tongue_model_sam.pth

# Step 3: 对比实验
# SAM版准确率 vs 93.9% (无SAM版)
# 如果SAM版更好 → 采用SAM版
# 如果SAM版更差 → 检查分割质量，调参
```

### 4. 下载回本地
```bash
# 下载:
# - tongue_model_sam.pth (新模型权重)
# - mobile_sam.pt (SAM权重)
# - segmented_v2/ (可选，用于检查)
```

---

## 文件清单（本目录已有）

| 文件 | 说明 | 状态 |
|------|------|------|
| `分类结果/` | 276张原图(5类, jpg+bmp) | ✅ 已有 |
| `labels_276.json` | 标签文件(276张) | ✅ 已有 |
| `mobile_sam.pt` | SAM权重 | 需从 `~/.claude/temp/` 复制 |
| `tongue_model_final.pth` | 当前最佳模型(无SAM) | ✅ 已有(44MB) |
| `train_312_5fold.py` | 当前训练脚本 | ✅ 已有 |
| `segment_all.py` | SAM分割脚本 | ⬜ 需生成 |
| `train_sam_v2.py` | SAM版训练脚本 | ⬜ 需生成 |

---

## 验收标准

1. ✅ SAM分割后的图：舌体清晰完整，背景模糊，无黑色填充
2. ✅ 5-fold CV准确率 ≥ 93.9%（不能比当前差）
3. ✅ test-/两张新图：肾类图片能被正确识别
4. ✅ Web系统推理：上传任意舌象照片，无需水印也能正确分类
5. ✅ 打包后在朋友电脑上能正常运行

---

## 硬件要求（AutoDL选配指南）

### 最低配置（能跑）
- **GPU**: RTX 3060 12GB 或以上
- **显存**: ≥8GB（MobileSAM占~2GB，ResNet18训练占~3GB）
- **内存**: ≥16GB
- **磁盘**: ≥20GB（数据+模型+中间产物）
- **预计费用**: ￥1-2/小时，总共约￥5

### 推荐配置（跑得快）
- **GPU**: RTX 3090 24GB 或 RTX 4090
- **显存**: 24GB（可以开batch_size=32加速）
- **内存**: 32GB
- **预计时间**: 分割5min + 训练15min = 20分钟搞定

### AutoDL镜像选择
- **推荐镜像**: PyTorch 2.1 + CUDA 11.8 + Python 3.10
- 或者: PyTorch 2.0 + CUDA 11.7
- 不要选CPU镜像！

### 费用估算
| 机型 | 单价 | 预计时间 | 总费用 |
|------|------|---------|--------|
| RTX 3090 | ￥1.5/h | 30min | ~￥1 |
| RTX 4090 | ￥3.0/h | 15min | ~￥1 |
| A100 40G | ￥5.0/h | 10min | ~￥1 |

**结论：任何带GPU的实例都行，费用忽略不计（<￥5）。推荐3090性价比最高。**

---

## Phase 5: 额外优化项（SAM跑通后顺手加）

### 5.1 EfficientNet-B0 替代 ResNet18
```python
# train_sam_v2.py 中只需改一行:
# 原来:
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, len(classes))

# 改为:
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
```
**预期收益**: +2-3%，EfficientNet参数效率更高，更适合小数据集

### 5.2 Label Smoothing
```python
# FocalLoss的forward中加label smoothing:
class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma=2, label_smoothing=0.1):
        super().__init__()
        self.register_buffer('alpha', alpha)
        self.gamma = gamma
        self.ls = label_smoothing

    def forward(self, x, t):
        ce = nn.CrossEntropyLoss(reduction='none', label_smoothing=self.ls)(x, t)
        pt = torch.exp(-ce)
        return (self.alpha[t] * (1-pt)**self.gamma * ce).mean()
```
**预期收益**: +1%，减轻过拟合

### 5.3 Grad-CAM可视化（加到Web界面）
```python
# 推理时生成热力图，让中医看到模型关注哪里
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

cam = GradCAM(model=model, target_layers=[model.layer4[-1]])  # ResNet18
# 或 model.features[-1] for EfficientNet

grayscale_cam = cam(input_tensor=tensor)
visualization = show_cam_on_image(img_float, grayscale_cam[0], use_rgb=True)
# 返回给前端展示
```
**价值**: 让中医朋友看到"模型看的是舌苔还是舌色"，建立信任+发现问题

### 5.4 置信度阈值
```python
# app.py 推理后加判断:
if result['confidence'] < 0.6:
    result['warning'] = '置信度较低，建议人工复核'
```

---

## 给Claude的完整执行指令

**复制以下内容作为prompt给AutoDL上的Claude/AI执行：**

---

你是一个深度学习工程师。请按以下步骤完成舌诊分类模型的重训练。所有文件都在当前目录。

**环境准备：**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install mobile-sam timm Pillow numpy scikit-learn opencv-python pytorch-grad-cam
```

**Step 1: 运行 segment_all.py 分割276张图**
- 输入: 分类结果/ (5类子目录, jpg+bmp格式)
- 输出: segmented_v2/ (同样5类子目录，每张图背景被高斯模糊)
- 验证: 抽3张图看分割质量，确认舌体完整、背景模糊、无黑色填充

**Step 2: 运行 train_sam_v2.py 训练分类模型**
- 输入: segmented_v2/ + labels_276.json
- 方法: EfficientNet-B0 + Focal Loss(label_smoothing=0.1) + 20epoch + TTA
- 评估: 5-fold Stratified CV
- 输出: 准确率报告 + tongue_model_sam.pth

**Step 3: 对比实验**
- 如果准确率 ≥ 93.9% → 成功，保存模型
- 如果准确率 < 93.9% → 检查分割质量，尝试:
  - 换回ResNet18看是不是EfficientNet的问题
  - 检查是否某类分割特别差
  - 调整bbox扩展比例

**Step 4: 保存最终产物**
- tongue_model_sam.pth (分类模型权重)
- 5-fold CV准确率报告
- segmented_v2/ 目录(分割后的图)
- 每类3张分割示例图(用于QA)

**关键约束：**
- 不要用黑色填充背景，用高斯模糊
- 保留原图尺寸，不做紧凑裁剪
- bbox prompt用HSV肤色检测生成，不用固定比例
- mask后处理：形态学闭合+只保留最大连通区域

---

## 注意事项

- GPU上MobileSAM推理很快（<1s/张），312张分割约5分钟
- 训练20epoch×5fold在GPU上约15-20分钟
- 如果分割质量仍不理想，备选方案：
  - 用SAM2替代MobileSAM（更精确但更大）
  - 用U2Net做显著性检测（更轻量）
  - 手动标注10-20张舌体mask，训练简单的UNet分割器
- 朋友电脑部署时SAM推理在CPU上约2-3秒/张，可接受
