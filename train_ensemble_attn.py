#!/usr/bin/env python3
"""
集成学习 + Multi-Head Self-Attention 池化
数据: dataset-2 (干净原图)
模型: EfficientNet-B1 + MHSA Pooling + 分类头 × 5 seeds
评估: 5折CV, Hard Voting
"""
import sys, os, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from PIL import Image
from pathlib import Path
import numpy as np
import random
import time

CLASSES = ['心', '肝', '脾', '肺', '肾']
DATA_DIR = Path('/root/autodl-tmp/Shen/dataset-2')
SAVE_DIR = Path('/root/autodl-tmp/Shen')
IMG_SIZE = 384
BATCH_SIZE = 12
EPOCHS = 40
N_FOLDS = 5
SEEDS = [42, 123, 456, 789, 2023]


# ============ Multi-Head Self-Attention Pooling ============
class MHSAPooling(nn.Module):
    """
    替代全局平均池化：将特征图展平为序列，用多头自注意力加权聚合。
    让不同head关注不同区域/属性（颜色、纹理、形态）。
    """
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        # 可学习的CLS token，用于聚合全局信息
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

    def forward(self, x):
        # x: (B, C, H, W) from backbone
        B, C, H, W = x.shape
        # 展平空间维度为序列: (B, H*W, C)
        x = x.flatten(2).transpose(1, 2)
        # 拼接CLS token
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)  # (B, 1+H*W, C)
        # 自注意力
        attn_out, _ = self.attention(x, x, x)
        attn_out = self.norm(attn_out + x)  # 残差连接
        # 取CLS token作为全局表示
        return attn_out[:, 0]  # (B, C)


# ============ Model ============
class TongueClassifier(nn.Module):
    def __init__(self, num_classes=5, dropout=0.3, num_heads=4):
        super().__init__()
        # Backbone: EfficientNet-B1, 去掉原分类头
        backbone = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.DEFAULT)
        self.features = backbone.features  # 输出 (B, 1280, 12, 12) for 384 input
        self.feat_dim = 1280
        # MHSA池化替代GAP
        self.pool = MHSAPooling(self.feat_dim, num_heads=num_heads, dropout=0.1)
        # 分类头
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)       # (B, 1280, H, W)
        x = self.pool(x)           # (B, 1280)
        x = self.classifier(x)    # (B, num_classes)
        return x


# ============ Dataset ============
class TongueDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        return self.transform(img), self.labels[idx]


# ============ Loss ============
class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma=2.5, label_smoothing=0.15):
        super().__init__()
        self.register_buffer('alpha', alpha)
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, x, t):
        ce = F.cross_entropy(x, t, reduction='none', label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce)
        return (self.alpha[t] * (1 - pt) ** self.gamma * ce).mean()


# ============ Augmentation ============
def get_transforms(is_train, size=IMG_SIZE):
    if is_train:
        return transforms.Compose([
            transforms.Resize((size + 32, size + 32)),
            transforms.RandomCrop(size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.1),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.04),
            transforms.RandomAffine(0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),
        ])
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# ============ Training ============
def train_one_fold(model, train_loader, val_loader, criterion, device, epochs, fold, seed):
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)

    best_acc = 0
    best_state = None
    patience = 10
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item()
        scheduler.step()

        # 验证 (TTA: 原图 + 水平翻转)
        model.eval()
        preds, truths = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                out1 = model(imgs)
                out2 = model(torch.flip(imgs, dims=[3]))
                outputs = out1 + out2
                preds.extend(torch.max(outputs, 1)[1].cpu().numpy())
                truths.extend(labels.numpy())

        acc = np.mean(np.array(preds) == np.array(truths))
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if (epoch + 1) % 10 == 0 or acc >= best_acc:
            print(f"    Epoch {epoch+1:2d} | Loss {running_loss/len(train_loader):.4f} | Val Acc {acc:.4f} | Best {best_acc:.4f}")

        if no_improve >= patience:
            print(f"    Early stop at epoch {epoch+1}")
            break

    return best_acc, best_state


def evaluate_ensemble(models_list, val_loader, device):
    """Hard voting集成评估"""
    all_preds = []
    all_truths = []

    for imgs, labels in val_loader:
        imgs = imgs.to(device)
        votes = []
        for model in models_list:
            model.eval()
            with torch.no_grad():
                out1 = model(imgs)
                out2 = model(torch.flip(imgs, dims=[3]))
                pred = torch.max(out1 + out2, 1)[1].cpu().numpy()
                votes.append(pred)
        # Hard voting
        votes = np.array(votes)  # (n_models, batch)
        for i in range(votes.shape[1]):
            counts = np.bincount(votes[:, i], minlength=len(CLASSES))
            all_preds.append(np.argmax(counts))
        all_truths.extend(labels.numpy())

    return np.array(all_preds), np.array(all_truths)


# ============ Main ============
def main():
    print("=" * 60)
    print("集成学习 + MHSA注意力池化 — 舌诊五脏分类")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # 加载数据
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    paths, labels = [], []
    for cls in CLASSES:
        cls_dir = DATA_DIR / cls
        for f in sorted(cls_dir.glob('*')):
            if f.suffix.lower() in ['.jpg', '.jpeg', '.bmp', '.png']:
                paths.append(str(f))
                labels.append(class_to_idx[cls])
    paths, labels = np.array(paths), np.array(labels)
    print(f"数据: {len(paths)} 张图片")
    for cls in CLASSES:
        print(f"  {cls}: {np.sum(labels == class_to_idx[cls])} 张")

    # 类别权重
    class_counts = np.bincount(labels, minlength=len(CLASSES)).astype(float)
    alpha = torch.FloatTensor(1.0 / (class_counts + 1e-6)).to(device)
    alpha = alpha / alpha.sum() * len(CLASSES)

    # ===== 5折CV，每个seed跑一遍 =====
    all_seed_fold_accs = {}
    all_fold_ensemble_accs = []

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    folds = list(skf.split(paths, labels))

    for fold_idx, (train_idx, val_idx) in enumerate(folds, 1):
        print(f"\n{'='*60}")
        print(f"Fold {fold_idx}/{N_FOLDS}")
        print(f"{'='*60}")
        print(f"  Train: {len(train_idx)} | Val: {len(val_idx)}")

        train_labels = labels[train_idx]
        # 加权采样
        sample_weights = 1.0 / class_counts[train_labels]
        sampler = WeightedRandomSampler(sample_weights, len(train_labels), replacement=True)

        train_ds = TongueDataset(paths[train_idx], labels[train_idx], get_transforms(True))
        val_ds = TongueDataset(paths[val_idx], labels[val_idx], get_transforms(False))
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                                  num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                                num_workers=4, pin_memory=True)

        fold_models = []
        for seed in SEEDS:
            print(f"\n  Seed {seed}:")
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            torch.cuda.manual_seed_all(seed)

            # 创建模型，不同seed用微调的dropout
            dropout = 0.3 + 0.02 * (SEEDS.index(seed))
            model = TongueClassifier(num_classes=len(CLASSES), dropout=dropout, num_heads=4).to(device)
            criterion = FocalLoss(alpha, gamma=2.5, label_smoothing=0.15)

            best_acc, best_state = train_one_fold(
                model, train_loader, val_loader, criterion, device, EPOCHS, fold_idx, seed)

            all_seed_fold_accs.setdefault(seed, []).append(best_acc)
            print(f"    >>> Seed {seed} Fold {fold_idx} Best: {best_acc:.4f}")

            # 加载最佳权重
            model.load_state_dict(best_state)
            model.to(device)
            fold_models.append(model)

        # 集成评估这个fold
        ensemble_preds, ensemble_truths = evaluate_ensemble(fold_models, val_loader, device)
        ensemble_acc = np.mean(ensemble_preds == ensemble_truths)
        all_fold_ensemble_accs.append(ensemble_acc)
        print(f"\n  >>> Fold {fold_idx} 集成准确率: {ensemble_acc:.4f}")
        print(classification_report(ensemble_truths, ensemble_preds, target_names=CLASSES, zero_division=0))

    # ===== 汇总结果 =====
    print("\n" + "=" * 60)
    print("最终结果汇总")
    print("=" * 60)
    print(f"\n各Seed单模型平均准确率:")
    for seed in SEEDS:
        accs = all_seed_fold_accs[seed]
        print(f"  Seed {seed}: {np.mean(accs):.4f} ({[f'{a:.4f}' for a in accs]})")

    print(f"\n集成学习(5模型Hard Voting + TTA) 各折准确率:")
    for i, acc in enumerate(all_fold_ensemble_accs, 1):
        print(f"  Fold {i}: {acc:.4f}")
    mean_ensemble = np.mean(all_fold_ensemble_accs)
    std_ensemble = np.std(all_fold_ensemble_accs)
    print(f"\n  ★ 5折CV平均: {mean_ensemble:.4f} ± {std_ensemble:.4f}")

    # 保存全量训练的模型
    print(f"\n正在全量训练最终模型...")
    full_weights = 1.0 / class_counts[labels]
    full_sampler = WeightedRandomSampler(full_weights, len(labels), replacement=True)
    full_ds = TongueDataset(paths, labels, get_transforms(True))
    full_loader = DataLoader(full_ds, batch_size=BATCH_SIZE, sampler=full_sampler,
                             num_workers=4, pin_memory=True)

    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        dropout = 0.3 + 0.02 * (SEEDS.index(seed))
        model = TongueClassifier(num_classes=len(CLASSES), dropout=dropout, num_heads=4).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
        criterion = FocalLoss(alpha, gamma=2.5, label_smoothing=0.15)

        model.train()
        for epoch in range(EPOCHS):
            for imgs, lbls in full_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                optimizer.zero_grad()
                loss = criterion(model(imgs), lbls)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

        save_path = SAVE_DIR / f'ensemble_attn_model_{seed}.pth'
        torch.save(model.state_dict(), save_path)
        print(f"  已保存: {save_path}")

    print(f"\n完成! 最终CV准确率: {mean_ensemble:.4f} ± {std_ensemble:.4f}")


if __name__ == '__main__':
    main()
