#!/usr/bin/env python3
"""
改进训练脚本 - 对抗样本不平衡
1. 类别加权采样器
2. 更强的数据增强
3. Mixup/Cutmix
4. 更大的图像尺寸(384)
"""
import sys, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report
from PIL import Image
from pathlib import Path
import numpy as np
from tqdm import tqdm
import random

CLASSES = ['心', '肝', '脾', '肺', '肾']

class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma=2.5):
        super().__init__()
        self.register_buffer('alpha', alpha)
        self.gamma = gamma
    def forward(self, x, t):
        ce = nn.CrossEntropyLoss(reduction='none', label_smoothing=0.15)(x, t)
        pt = torch.exp(-ce)
        return (self.alpha[t] * (1 - pt) ** self.gamma * ce).mean()

class TongueDataset(Dataset):
    def __init__(self, paths, labels, transform, use_mixup=False):
        self.paths = paths
        self.labels = labels
        self.transform = transform
        self.use_mixup = use_mixup
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        img = self.transform(img)
        return img, self.labels[idx]

def mixup_batch(imgs, labels, alpha=0.4, prob=0.5):
    """在batch层面做mixup"""
    if random.random() > prob:
        return imgs, labels, labels, 1.0
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(imgs.size(0), device=imgs.device)
    mixed = lam * imgs + (1 - lam) * imgs[idx]
    return mixed, labels, labels[idx], lam

def get_transforms(is_train, size=384):
    if is_train:
        return transforms.Compose([
            transforms.Resize((size, size)),
            transforms.RandomRotation(20),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.1),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
            transforms.RandomAffine(0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

def create_model(num_classes, device):
    model = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.DEFAULT)
    model.classifier[1] = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.classifier[1].in_features, num_classes)
    )
    return model.to(device)

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        imgs, y1, y2, lam = mixup_batch(imgs, labels, alpha=0.4, prob=0.5)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = lam * criterion(outputs, y1) + (1-lam) * criterion(outputs, y2)
        loss.backward()
        optimizer.step()

def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            outputs += model(torch.flip(imgs, dims=[3]))
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return np.mean(np.array(all_preds)==np.array(all_labels)), all_preds, all_labels

def load_dataset(data_dir):
    data_dir = Path(data_dir)
    class_to_idx = {c:i for i,c in enumerate(CLASSES)}
    paths, labels = [], []
    for cls in CLASSES:
        for f in (data_dir/cls).glob('*'):
            if f.suffix.lower() in ['.jpg','.jpeg','.bmp','.png']:
                paths.append(str(f))
                labels.append(class_to_idx[cls])
    return np.array(paths), np.array(labels)

def main():
    data_dir = sys.argv[1] if len(sys.argv)>1 else 'segmented_v4'
    output = sys.argv[2] if len(sys.argv)>2 else 'model_improved.pth'
    epochs = 30
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    BATCH_SIZE = 12

    print(f"改进训练: {data_dir} -> {output}")
    all_paths, all_labels = load_dataset(data_dir)
    print(f"加载 {len(all_paths)} 张")
    for i,c in enumerate(CLASSES):
        print(f"  {c}: {np.sum(all_labels==i)}张")

    class_counts = np.bincount(all_labels, minlength=len(CLASSES))
    alpha = torch.FloatTensor(1.0/(class_counts+1e-6)).to(DEVICE)
    alpha = alpha/alpha.sum()*len(CLASSES)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_results = []
    all_fold_preds, all_fold_labels = [], []

    for fold, (train_idx, val_idx) in enumerate(skf.split(all_paths, all_labels), 1):
        # 类别加权采样
        train_labels = all_labels[train_idx]
        weights = 1.0 / class_counts[train_labels]
        sampler = WeightedRandomSampler(weights, len(train_labels), replacement=True)

        train_ds = TongueDataset(all_paths[train_idx], train_labels, get_transforms(True))
        val_ds = TongueDataset(all_paths[val_idx], all_labels[val_idx], get_transforms(False))
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

        model = create_model(len(CLASSES), DEVICE)
        criterion = FocalLoss(alpha, gamma=2.5)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

        best_acc = 0
        for epoch in range(epochs):
            train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
            scheduler.step()
            val_acc, _, _ = evaluate(model, val_loader, DEVICE)
            best_acc = max(best_acc, val_acc)

        final_acc, preds, labels = evaluate(model, val_loader, DEVICE)
        fold_results.append(final_acc)
        all_fold_preds.extend(preds)
        all_fold_labels.extend(labels)
        print(f"Fold {fold}: {final_acc:.4f}")

    mean_acc = np.mean(fold_results)
    print(f"\n{'='*60}\n平均准确率: {mean_acc:.4f} ± {np.std(fold_results):.4f}\n{'='*60}")
    print(classification_report(all_fold_labels, all_fold_preds, target_names=CLASSES, digits=4, zero_division=0))

    # 全量训练
    full_weights = 1.0 / class_counts[all_labels]
    full_sampler = WeightedRandomSampler(full_weights, len(all_labels), replacement=True)
    full_ds = TongueDataset(all_paths, all_labels, get_transforms(True))
    full_loader = DataLoader(full_ds, batch_size=BATCH_SIZE, sampler=full_sampler, num_workers=4)
    final_model = create_model(len(CLASSES), DEVICE)
    criterion = FocalLoss(alpha, gamma=2.5)
    optimizer = torch.optim.AdamW(final_model.parameters(), lr=2e-4, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    for epoch in range(epochs):
        train_one_epoch(final_model, full_loader, criterion, optimizer, DEVICE)
        scheduler.step()
    torch.save({'model_state_dict':final_model.state_dict(), 'classes':CLASSES, 'mean_acc':mean_acc}, output)
    print(f"模型已保存: {output} (CV={mean_acc:.4f})")

if __name__=='__main__':
    main()
