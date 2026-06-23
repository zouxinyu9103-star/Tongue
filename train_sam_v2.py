#!/usr/bin/env python3
"""
SAM版舌诊分类模型训练脚本
使用SAM分割后的图片训练EfficientNet-B0分类器
"""

import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from PIL import Image
from pathlib import Path
import numpy as np
from tqdm import tqdm


class FocalLoss(nn.Module):
    """Focal Loss with Label Smoothing"""
    def __init__(self, alpha, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.register_buffer('alpha', alpha)
        self.gamma = gamma
        self.ls = label_smoothing

    def forward(self, x, t):
        ce = nn.CrossEntropyLoss(reduction='none', label_smoothing=self.ls)(x, t)
        pt = torch.exp(-ce)
        return (self.alpha[t] * (1 - pt) ** self.gamma * ce).mean()


class TongueDataset(Dataset):
    """舌象数据集 - 使用SAM分割后的图片"""
    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        # 直接加载分割后的图片，不做smart_crop
        img = Image.open(self.paths[idx]).convert('RGB')
        return self.transform(img), self.labels[idx]


def get_transforms(is_train=True):
    """数据增强"""
    if is_train:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])


def create_model(num_classes, device):
    """创建EfficientNet-B0模型"""
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model.to(device)


def train_one_epoch(model, loader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for imgs, labels in tqdm(loader, desc='Training', leave=False):
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / len(loader), correct / total


def evaluate(model, loader, device, use_tta=False):
    """评估模型"""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc='Evaluating', leave=False):
            imgs, labels = imgs.to(device), labels.to(device)

            if use_tta:
                # Test-Time Augmentation
                outputs = model(imgs)
                outputs += model(torch.flip(imgs, dims=[3]))  # 水平翻转
                outputs /= 2
            else:
                outputs = model(imgs)

            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    return acc, all_preds, all_labels


def main():
    print("=" * 60)
    print("SAM版舌诊分类模型训练")
    print("=" * 60)

    # 配置
    DATA_DIR = Path('segmented_v2')
    LABELS_FILE = 'labels_276.json'
    OUTPUT_MODEL = 'tongue_model_sam.pth'
    BATCH_SIZE = 16
    EPOCHS = 20
    N_SPLITS = 5
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n📊 配置:")
    print(f"   数据目录: {DATA_DIR}")
    print(f"   标签文件: {LABELS_FILE}")
    print(f"   设备: {DEVICE}")
    print(f"   Batch Size: {BATCH_SIZE}")
    print(f"   Epochs: {EPOCHS}")
    print(f"   交叉验证折数: {N_SPLITS}")

    # 检查数据目录
    if not DATA_DIR.exists():
        print(f"\n❌ 错误: 数据目录不存在: {DATA_DIR}")
        print(f"   请先运行 segment_all.py 生成分割后的图片")
        return

    # 加载标签
    with open(LABELS_FILE, 'r', encoding='utf-8') as f:
        labels_data = json.load(f)

    # 构建数据集
    classes = sorted(labels_data['classes'])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    print(f"\n🏷️  类别: {classes}")

    all_paths = []
    all_labels = []

    for img_name, cls in labels_data['labels'].items():
        # 构建分割后的图片路径
        img_path = DATA_DIR / cls / (Path(img_name).stem + '.jpg')
        if img_path.exists():
            all_paths.append(str(img_path))
            all_labels.append(class_to_idx[cls])
        else:
            print(f"   ⚠️  警告: 文件不存在: {img_path}")

    all_paths = np.array(all_paths)
    all_labels = np.array(all_labels)

    print(f"\n📁 加载了 {len(all_paths)} 张图片")
    for cls, idx in class_to_idx.items():
        count = np.sum(all_labels == idx)
        print(f"   {cls}: {count}张")

    # 计算类别权重（用于Focal Loss）
    class_counts = np.bincount(all_labels)
    alpha = torch.FloatTensor(1.0 / class_counts).to(DEVICE)
    alpha = alpha / alpha.sum() * len(classes)
    print(f"\n⚖️  类别权重: {alpha.cpu().numpy()}")

    # 5-Fold交叉验证
    print("\n" + "=" * 60)
    print("开始5-Fold Stratified交叉验证")
    print("=" * 60)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(all_paths, all_labels), 1):
        print(f"\n📦 Fold {fold}/{N_SPLITS}")
        print("-" * 60)

        # 划分数据
        train_paths, val_paths = all_paths[train_idx], all_paths[val_idx]
        train_labels, val_labels = all_labels[train_idx], all_labels[val_idx]

        # 创建数据集
        train_dataset = TongueDataset(train_paths, train_labels, get_transforms(True))
        val_dataset = TongueDataset(val_paths, val_labels, get_transforms(False))

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

        print(f"   训练集: {len(train_dataset)}张, 验证集: {len(val_dataset)}张")

        # 创建模型
        model = create_model(len(classes), DEVICE)
        criterion = FocalLoss(alpha, gamma=2.0, label_smoothing=0.1)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        # 训练
        best_acc = 0
        for epoch in range(EPOCHS):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
            val_acc, _, _ = evaluate(model, val_loader, DEVICE, use_tta=False)
            scheduler.step()

            if val_acc > best_acc:
                best_acc = val_acc

            if (epoch + 1) % 5 == 0:
                print(f"   Epoch {epoch+1:2d}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, val_acc={val_acc:.4f}")

        # 最终评估（使用TTA）
        final_acc, preds, labels = evaluate(model, val_loader, DEVICE, use_tta=True)
        fold_results.append(final_acc)

        print(f"\n   ✅ Fold {fold} 最佳验证准确率: {final_acc:.4f}")

        # 分类报告
        print(f"\n   分类报告:")
        report = classification_report(labels, preds, target_names=classes, digits=4)
        for line in report.split('\n'):
            if line.strip():
                print(f"   {line}")

    # 汇总结果
    print("\n" + "=" * 60)
    print("交叉验证结果汇总")
    print("=" * 60)

    for i, acc in enumerate(fold_results, 1):
        print(f"Fold {i}: {acc:.4f}")

    mean_acc = np.mean(fold_results)
    std_acc = np.std(fold_results)

    print(f"\n{'='*60}")
    print(f"平均准确率: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"{'='*60}")

    # 判断是否达标
    if mean_acc >= 0.939:
        print(f"✅ 成功！准确率 {mean_acc:.4f} ≥ 93.9%")
    else:
        print(f"⚠️  准确率 {mean_acc:.4f} < 93.9%，需要进一步优化")

    # 用全部数据训练最终模型
    print(f"\n{'='*60}")
    print("训练最终模型（使用全部数据）")
    print(f"{'='*60}")

    full_dataset = TongueDataset(all_paths, all_labels, get_transforms(True))
    full_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

    final_model = create_model(len(classes), DEVICE)
    criterion = FocalLoss(alpha, gamma=2.0, label_smoothing=0.1)
    optimizer = torch.optim.Adam(final_model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    for epoch in range(EPOCHS):
        train_loss, train_acc = train_one_epoch(final_model, full_loader, criterion, optimizer, DEVICE)
        scheduler.step()
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1:2d}: loss={train_loss:.4f}, acc={train_acc:.4f}")

    # 保存模型
    torch.save({
        'model_state_dict': final_model.state_dict(),
        'classes': classes,
        'mean_acc': mean_acc,
        'std_acc': std_acc
    }, OUTPUT_MODEL)

    print(f"\n✅ 模型已保存: {OUTPUT_MODEL}")
    print(f"📊 5-fold CV准确率: {mean_acc:.4f} ± {std_acc:.4f}")


if __name__ == '__main__':
    main()
