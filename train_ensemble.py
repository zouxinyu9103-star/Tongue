#!/usr/bin/env python3
"""
集成学习方案 - 训练5个不同种子的模型并投票
目标：从61%提升到65-70%
"""
import sys, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report
from PIL import Image
from pathlib import Path
import numpy as np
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
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        return self.transform(img), self.labels[idx]

def get_transforms(is_train, size=384, seed=42):
    """不同seed的随机增强会产生多样性"""
    random.seed(seed)
    np.random.seed(seed)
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

def create_model(num_classes, device, dropout=0.3):
    model = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.DEFAULT)
    model.classifier[1] = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(model.classifier[1].in_features, num_classes)
    )
    return model.to(device)

def train_one_model(all_paths, all_labels, seed, epochs=30):
    """训练一个模型（一个seed）"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    BATCH_SIZE = 12

    class_counts = np.bincount(all_labels, minlength=len(CLASSES))
    alpha = torch.FloatTensor(1.0/(class_counts+1e-6)).to(DEVICE)
    alpha = alpha/alpha.sum()*len(CLASSES)

    # 5-Fold CV
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_accs = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(all_paths, all_labels), 1):
        train_labels = all_labels[train_idx]
        weights = 1.0 / class_counts[train_labels]
        sampler = WeightedRandomSampler(weights, len(train_labels), replacement=True)

        train_ds = TongueDataset(all_paths[train_idx], train_labels,
                                 get_transforms(True, seed=seed))
        val_ds = TongueDataset(all_paths[val_idx], all_labels[val_idx],
                               get_transforms(False))
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

        model = create_model(len(CLASSES), DEVICE, dropout=0.3+0.01*(seed%10))  # 不同dropout 0.3-0.4
        criterion = FocalLoss(alpha, gamma=2.5)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

        best_acc = 0
        for epoch in range(epochs):
            model.train()
            for imgs, labels in train_loader:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(imgs), labels)
                loss.backward()
                optimizer.step()
            scheduler.step()

            # 验证
            model.eval()
            preds, truths = [], []
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs = imgs.to(DEVICE)
                    outputs = model(imgs) + model(torch.flip(imgs, dims=[3]))  # TTA
                    preds.extend(torch.max(outputs, 1)[1].cpu().numpy())
                    truths.extend(labels.numpy())
            acc = np.mean(np.array(preds) == np.array(truths))
            best_acc = max(best_acc, acc)

        fold_accs.append(best_acc)
        print(f"  Seed{seed} Fold{fold}: {best_acc:.4f}")

    mean_acc = np.mean(fold_accs)
    print(f"  Seed{seed} 平均: {mean_acc:.4f}")

    # 全量训练最终模型
    full_weights = 1.0 / class_counts[all_labels]
    full_sampler = WeightedRandomSampler(full_weights, len(all_labels), replacement=True)
    full_ds = TongueDataset(all_paths, all_labels, get_transforms(True, seed=seed))
    full_loader = DataLoader(full_ds, batch_size=BATCH_SIZE, sampler=full_sampler, num_workers=4)

    final_model = create_model(len(CLASSES), DEVICE, dropout=0.3+0.01*(seed%10))
    criterion = FocalLoss(alpha, gamma=2.5)
    optimizer = torch.optim.AdamW(final_model.parameters(), lr=2e-4, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    for epoch in range(epochs):
        final_model.train()
        for imgs, labels in full_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(final_model(imgs), labels)
            loss.backward()
            optimizer.step()
        scheduler.step()

    return final_model, mean_acc

def main():
    data_dir = sys.argv[1] if len(sys.argv)>1 else 'dataset'
    n_models = 5  # 集成5个模型

    print(f"集成学习: 训练{n_models}个模型")

    # 加载数据
    data_dir = Path(data_dir)
    class_to_idx = {c:i for i,c in enumerate(CLASSES)}
    paths, labels = [], []
    for cls in CLASSES:
        for f in (data_dir/cls).glob('*'):
            if f.suffix.lower() in ['.jpg','.jpeg','.bmp','.png']:
                paths.append(str(f))
                labels.append(class_to_idx[cls])
    paths, labels = np.array(paths), np.array(labels)

    print(f"数据: {len(paths)}张")

    # 训练N个模型
    models_list = []
    seeds = [42, 123, 456, 789, 2023]
    for seed in seeds[:n_models]:
        print(f"\n训练模型 {len(models_list)+1}/{n_models} (seed={seed})")
        model, acc = train_one_model(paths, labels, seed, epochs=30)
        models_list.append(model)
        torch.save(model.state_dict(), f'ensemble_model_{seed}.pth')

    print(f"\n集成测试...")
    # 测试集成效果（用最后一个fold作为测试集近似）
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    _, test_idx = list(skf.split(paths, labels))[4]

    test_ds = TongueDataset(paths[test_idx], labels[test_idx], get_transforms(False))
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ensemble_preds = []

    for model in models_list:
        model.eval()
        model_preds = []
        with torch.no_grad():
            for imgs, _ in test_loader:
                imgs = imgs.to(DEVICE)
                outputs = model(imgs)
                model_preds.extend(torch.max(outputs, 1)[1].cpu().numpy())
        ensemble_preds.append(model_preds)

    # 投票
    ensemble_preds = np.array(ensemble_preds)
    final_preds = []
    for i in range(ensemble_preds.shape[1]):
        votes = ensemble_preds[:, i]
        final_preds.append(np.bincount(votes).argmax())

    test_labels = labels[test_idx]
    ensemble_acc = np.mean(np.array(final_preds) == test_labels)

    print(f"\n集成准确率: {ensemble_acc:.4f}")
    print(classification_report(test_labels, final_preds, target_names=CLASSES, digits=4, zero_division=0))

if __name__=='__main__':
    main()
