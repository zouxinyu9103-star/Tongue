#!/usr/bin/env python3
"""
集成学习 + Multi-Head Self-Attention 池化 —— 诚实评估版

相比 train_ensemble_attn.py 的关键改动：
  (a) 嵌套切分：外层折划 test(只评一次)，外层train内部再切 val 选 epoch。
      test 全程不参与 epoch 选择/early-stop，消除验证集 peeking 导致的虚高。
  (b) Soft voting（平均概率）与 Hard voting 同时报，便于对比。
  (c) Repeated Stratified K-Fold：5折 × N次重复(换random_state)，
      所有折/重复的 test 预测【汇总】成一份总预测，再算总指标+总混淆矩阵。
      小样本下比"逐折acc取平均"稳得多（肺仅25张，逐折方差极大）。
  保留 MHSA 池化不变。

输出与已有产物隔离：模型存到 ./attn_honest/ ，不覆盖任何现有 .pth。
"""
import os, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from PIL import Image
from pathlib import Path
import numpy as np
import random

CLASSES = ['心', '肝', '脾', '肺', '肾']
DATA_DIR = Path('/root/autodl-tmp/Shen/dataset-2')
SAVE_DIR = Path('/root/autodl-tmp/Shen/attn_honest')   # 隔离目录，不覆盖他人
IMG_SIZE = 384
BATCH_SIZE = 12
EPOCHS = 40
N_FOLDS = 5          # 每次重复的折数
N_REPEATS = 3        # 重复次数（换random_state），汇总所有重复的test预测
VAL_RATIO = 0.18     # 外层train里再切出的val比例（选epoch用）
SEEDS = [42, 123, 456, 789, 2023]
PATIENCE = 10


# ============ Multi-Head Self-Attention Pooling（保留不动） ============
class MHSAPooling(nn.Module):
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        attn_out, _ = self.attention(x, x, x)
        attn_out = self.norm(attn_out + x)
        return attn_out[:, 0]


class TongueClassifier(nn.Module):
    def __init__(self, num_classes=5, dropout=0.3, num_heads=4):
        super().__init__()
        backbone = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.DEFAULT)
        self.features = backbone.features
        self.feat_dim = 1280
        self.pool = MHSAPooling(self.feat_dim, num_heads=num_heads, dropout=0.1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


class TongueDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        return self.transform(img), self.labels[idx]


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
# ============ Training one model (with internal val for epoch selection) ============
def train_one_model(train_paths, train_labels, val_paths, val_labels,
                    alpha, device, seed, dropout):
    """
    训练一个模型。用 val 做 early-stopping 选 epoch，但不做最终评估。
    返回 best_state_dict（基于 val acc 选出的最佳 checkpoint）。
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    class_counts = np.bincount(train_labels, minlength=len(CLASSES)).astype(float)
    sample_weights = 1.0 / (class_counts[train_labels] + 1e-6)
    sampler = WeightedRandomSampler(sample_weights, len(train_labels), replacement=True)

    train_ds = TongueDataset(train_paths, train_labels, get_transforms(True))
    val_ds = TongueDataset(val_paths, val_labels, get_transforms(False))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=4, pin_memory=True)

    model = TongueClassifier(num_classes=len(CLASSES), dropout=dropout, num_heads=4).to(device)
    criterion = FocalLoss(alpha, gamma=2.5, label_smoothing=0.15)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6)

    best_acc = 0
    best_state = None
    no_improve = 0

    for epoch in range(EPOCHS):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        # val评估（仅用于选epoch，不是最终指标）
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                out = model(imgs)
                correct += (out.argmax(1).cpu() == labels).sum().item()
                total += len(labels)
        acc = correct / total

        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= PATIENCE:
            break

    return best_state


# ============ Test-time inference (TTA: 原图 + 水平翻转) ============
def predict_ensemble(models_list, test_loader, device):
    """
    返回:
      hard_preds: hard voting 预测 (n_samples,)
      soft_preds: soft voting 预测 (n_samples,)
      truths:     真实标签 (n_samples,)
    """
    all_logits = []   # (n_models, n_samples, n_classes)
    all_truths = []

    for model in models_list:
        model.eval()
        model_logits = []
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs = imgs.to(device)
                out1 = model(imgs)
                out2 = model(torch.flip(imgs, dims=[3]))
                logits = out1 + out2  # TTA sum
                model_logits.append(logits.cpu())
                if len(all_logits) == 0:
                    all_truths.extend(labels.numpy())
        all_logits.append(torch.cat(model_logits, dim=0))

    # Stack: (n_models, n_samples, n_classes)
    logits_stack = torch.stack(all_logits, dim=0)

    # Soft voting: 平均概率
    probs = F.softmax(logits_stack, dim=-1)        # (n_models, n, C)
    avg_probs = probs.mean(dim=0)                  # (n, C)
    soft_preds = avg_probs.argmax(dim=1).numpy()

    # Hard voting: 每个模型取argmax再投票
    per_model_preds = logits_stack.argmax(dim=-1)  # (n_models, n)
    hard_preds = []
    for i in range(per_model_preds.shape[1]):
        votes = per_model_preds[:, i].numpy()
        hard_preds.append(np.bincount(votes, minlength=len(CLASSES)).argmax())
    hard_preds = np.array(hard_preds)

    truths = np.array(all_truths)
    return hard_preds, soft_preds, truths
# === PART3 MARKER ===


# ============ Main ============
def main():
    print("=" * 60)
    print("MHSA 集成 — 诚实评估版 (Repeated 5-Fold CV)")
    print(f"  重复 {N_REPEATS} 次 × {N_FOLDS} 折 = {N_REPEATS * N_FOLDS} 轮训练")
    print(f"  每轮训练 {len(SEEDS)} 个seed的模型 → 集成")
    print("=" * 60)

    os.makedirs(SAVE_DIR, exist_ok=True)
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
    print(f"\n数据: {len(paths)} 张")
    for cls in CLASSES:
        print(f"  {cls}: {np.sum(labels == class_to_idx[cls])} 张")

    # 类别权重（用全局比例）
    class_counts = np.bincount(labels, minlength=len(CLASSES)).astype(float)
    alpha = torch.FloatTensor(1.0 / (class_counts + 1e-6)).to(device)
    alpha = alpha / alpha.sum() * len(CLASSES)

    # ============ Repeated Stratified K-Fold ============
    # 汇总所有重复×折的 test 预测
    pooled_hard_preds = []
    pooled_soft_preds = []
    pooled_truths = []
    pooled_indices = []   # 记录每个预测对应的样本index(可选, 用于去重分析)

    for rep in range(N_REPEATS):
        rep_seed = rep * 1000 + 7  # 每次重复用不同的random_state划分
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=rep_seed)
        print(f"\n{'='*60}")
        print(f"重复 {rep+1}/{N_REPEATS} (split seed={rep_seed})")
        print(f"{'='*60}")

        for fold_idx, (outer_train_idx, test_idx) in enumerate(skf.split(paths, labels), 1):
            print(f"\n  Fold {fold_idx}/{N_FOLDS} | "
                  f"Outer train: {len(outer_train_idx)} | Test: {len(test_idx)}")

            # ---- 嵌套: 从outer_train里切出val用于选epoch ----
            inner_train_idx, val_idx = train_test_split(
                outer_train_idx,
                test_size=VAL_RATIO,
                stratify=labels[outer_train_idx],
                random_state=fold_idx + rep_seed
            )
            print(f"    Inner train: {len(inner_train_idx)} | Val(选epoch): {len(val_idx)}")

            # ---- 训练多seed模型 ----
            fold_models = []
            for seed in SEEDS:
                dropout = 0.3 + 0.02 * SEEDS.index(seed)
                best_state = train_one_model(
                    paths[inner_train_idx], labels[inner_train_idx],
                    paths[val_idx], labels[val_idx],
                    alpha, device, seed, dropout
                )
                model = TongueClassifier(num_classes=len(CLASSES),
                                         dropout=dropout, num_heads=4).to(device)
                model.load_state_dict(best_state)
                fold_models.append(model)
                print(f"      Seed {seed} ✓")

            # ---- 在 test 上推理（只做一次，不回传梯度） ----
            test_ds = TongueDataset(paths[test_idx], labels[test_idx], get_transforms(False))
            test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                                     num_workers=4, pin_memory=True)
            hard_preds, soft_preds, truths = predict_ensemble(fold_models, test_loader, device)

            fold_hard_acc = np.mean(hard_preds == truths)
            fold_soft_acc = np.mean(soft_preds == truths)
            print(f"    Test acc — Hard: {fold_hard_acc:.4f} | Soft: {fold_soft_acc:.4f}")

            pooled_hard_preds.extend(hard_preds)
            pooled_soft_preds.extend(soft_preds)
            pooled_truths.extend(truths)
            pooled_indices.extend(test_idx.tolist())

            # 释放显存
            del fold_models
            torch.cuda.empty_cache()

    # ============ 汇总报告 ============
    pooled_hard = np.array(pooled_hard_preds)
    pooled_soft = np.array(pooled_soft_preds)
    pooled_true = np.array(pooled_truths)

    print("\n" + "=" * 60)
    print(f"汇总结果 ({N_REPEATS}×{N_FOLDS}={N_REPEATS*N_FOLDS} 折, "
          f"共 {len(pooled_true)} 个test预测)")
    print("=" * 60)

    print(f"\n★ Hard Voting 总准确率: {np.mean(pooled_hard == pooled_true):.4f}")
    print(classification_report(pooled_true, pooled_hard, target_names=CLASSES, digits=4, zero_division=0))
    print("混淆矩阵 (Hard):")
    cm_hard = confusion_matrix(pooled_true, pooled_hard)
    print("     " + "  ".join(f"{c:>3s}" for c in CLASSES))
    for i, row in enumerate(cm_hard):
        print(f"  {CLASSES[i]}  " + "  ".join(f"{x:3d}" for x in row))

    print(f"\n★ Soft Voting 总准确率: {np.mean(pooled_soft == pooled_true):.4f}")
    print(classification_report(pooled_true, pooled_soft, target_names=CLASSES, digits=4, zero_division=0))
    print("混淆矩阵 (Soft):")
    cm_soft = confusion_matrix(pooled_true, pooled_soft)
    print("     " + "  ".join(f"{c:>3s}" for c in CLASSES))
    for i, row in enumerate(cm_soft):
        print(f"  {CLASSES[i]}  " + "  ".join(f"{x:3d}" for x in row))

    # ============ 全量训练最终模型(用于部署) ============
    print(f"\n{'='*60}")
    print("全量训练最终模型(所有数据, 不做验证, 用于部署)")
    print(f"{'='*60}")

    full_weights = 1.0 / (class_counts[labels] + 1e-6)
    full_sampler = WeightedRandomSampler(full_weights, len(labels), replacement=True)
    full_ds = TongueDataset(paths, labels, get_transforms(True))
    full_loader = DataLoader(full_ds, batch_size=BATCH_SIZE, sampler=full_sampler,
                             num_workers=4, pin_memory=True)

    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.cuda.manual_seed_all(seed)
        dropout = 0.3 + 0.02 * SEEDS.index(seed)
        model = TongueClassifier(num_classes=len(CLASSES), dropout=dropout, num_heads=4).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-6)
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

        save_path = SAVE_DIR / f'model_attn_honest_{seed}.pth'
        torch.save(model.state_dict(), save_path)
        print(f"  已保存: {save_path}")

    # 保存汇总结果到文本
    result_path = SAVE_DIR / 'results.txt'
    with open(result_path, 'w') as f:
        f.write(f"Repeated Stratified {N_FOLDS}-Fold CV × {N_REPEATS} repeats\n")
        f.write(f"Total test predictions: {len(pooled_true)}\n")
        f.write(f"Seeds: {SEEDS}\n\n")
        f.write(f"Hard Voting Accuracy: {np.mean(pooled_hard == pooled_true):.4f}\n")
        f.write(f"Soft Voting Accuracy: {np.mean(pooled_soft == pooled_true):.4f}\n\n")
        f.write("Hard Voting Report:\n")
        f.write(classification_report(pooled_true, pooled_hard, target_names=CLASSES, digits=4, zero_division=0))
        f.write("\nSoft Voting Report:\n")
        f.write(classification_report(pooled_true, pooled_soft, target_names=CLASSES, digits=4, zero_division=0))
    print(f"\n结果已保存: {result_path}")
    print("完成!")


if __name__ == '__main__':
    main()
