#!/usr/bin/env python3
"""
通用舌诊分类训练脚本
用法: python3 train_general.py <数据目录> [模型输出名]
直接从目录结构读取图片(支持bmp/jpg/png)，5-fold CV评估
"""

import sys
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report
from PIL import Image
from pathlib import Path
import numpy as np
from tqdm import tqdm

CLASSES = ['心', '肝', '脾', '肺', '肾']


class FocalLoss(nn.Module):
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
    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        return self.transform(img), self.labels[idx]


def get_transforms(is_train, img_size=224):
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def create_model(num_classes, device):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model.to(device)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(imgs), labels)
        loss.backward()
        optimizer.step()


def evaluate(model, loader, device, use_tta=False):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            if use_tta:
                outputs = model(imgs) + model(torch.flip(imgs, dims=[3]))
            else:
                outputs = model(imgs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    return acc, all_preds, all_labels


def load_dataset(data_dir):
    """从目录加载所有图片路径和标签"""
    data_dir = Path(data_dir)
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    paths, labels = [], []
    for cls in CLASSES:
        cls_dir = data_dir / cls
        if not cls_dir.exists():
            continue
        for f in cls_dir.glob('*'):
            if f.suffix.lower() in ['.jpg', '.jpeg', '.bmp', '.png']:
                paths.append(str(f))
                labels.append(class_to_idx[cls])
    return np.array(paths), np.array(labels)


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else 'dataset'
    output_model = sys.argv[2] if len(sys.argv) > 2 else 'model.pth'
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 25

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    BATCH_SIZE = 16
    N_SPLITS = 5

    print("=" * 60)
    print(f"训练数据目录: {data_dir}")
    print(f"模型输出: {output_model}")
    print(f"设备: {DEVICE}, Epochs: {epochs}")
    print("=" * 60)

    all_paths, all_labels = load_dataset(data_dir)
    print(f"\n加载 {len(all_paths)} 张图片")
    for i, cls in enumerate(CLASSES):
        print(f"  {cls}: {np.sum(all_labels == i)}张")

    class_counts = np.bincount(all_labels, minlength=len(CLASSES))
    alpha = torch.FloatTensor(1.0 / (class_counts + 1e-6)).to(DEVICE)
    alpha = alpha / alpha.sum() * len(CLASSES)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    fold_results = []
    all_fold_preds, all_fold_labels = [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(all_paths, all_labels), 1):
        train_ds = TongueDataset(all_paths[train_idx], all_labels[train_idx], get_transforms(True))
        val_ds = TongueDataset(all_paths[val_idx], all_labels[val_idx], get_transforms(False))
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

        model = create_model(len(CLASSES), DEVICE)
        criterion = FocalLoss(alpha)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_acc = 0
        for epoch in range(epochs):
            train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
            scheduler.step()
            val_acc, _, _ = evaluate(model, val_loader, DEVICE)
            best_acc = max(best_acc, val_acc)

        final_acc, preds, labels = evaluate(model, val_loader, DEVICE, use_tta=True)
        fold_results.append(final_acc)
        all_fold_preds.extend(preds)
        all_fold_labels.extend(labels)
        print(f"Fold {fold}: best={best_acc:.4f}, TTA={final_acc:.4f}")

    mean_acc = np.mean(fold_results)
    std_acc = np.std(fold_results)
    print(f"\n{'='*60}")
    print(f"平均准确率: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"{'='*60}")
    print("\n整体分类报告:")
    print(classification_report(all_fold_labels, all_fold_preds,
                                target_names=CLASSES, digits=4, zero_division=0))

    # 保存全量训练模型
    full_ds = TongueDataset(all_paths, all_labels, get_transforms(True))
    full_loader = DataLoader(full_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    final_model = create_model(len(CLASSES), DEVICE)
    criterion = FocalLoss(alpha)
    optimizer = torch.optim.AdamW(final_model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    for epoch in range(epochs):
        train_one_epoch(final_model, full_loader, criterion, optimizer, DEVICE)
        scheduler.step()
    torch.save({'model_state_dict': final_model.state_dict(), 'classes': CLASSES,
                'mean_acc': mean_acc}, output_model)
    print(f"\n模型已保存: {output_model} (CV={mean_acc:.4f})")


if __name__ == '__main__':
    main()
