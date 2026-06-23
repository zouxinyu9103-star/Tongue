#!/usr/bin/env python3
"""
集成学习 + MHSA 池化 — 高精度版 v2
目标: dataset-2 原图(无分割) → 70% 诚实评估准确率

相比 v1 (48%) 的改动:
  - EfficientNet-B3 (更大backbone)
  - 输入 448px (原图1808x2696, 少压缩一些)
  - Mixup α=0.4 (小样本虚拟增强)
  - 差分学习率 (backbone 5e-5, head/pool 2e-4)
  - Warmup 5 epoch + CosineAnnealing
  - SWA 最后5轮 (Stochastic Weight Averaging)
  - 更多 epoch (50) + patience 15

评估: 5折×3重复, 嵌套切分(test不参与选epoch), soft+hard voting
产物: ./attn_v2/ 隔离, 不覆盖任何现有文件
"""
import os, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim.swa_utils import AveragedModel, SWALR
from torchvision import models, transforms
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from PIL import Image
from pathlib import Path
import numpy as np
import random

CLASSES = ['心', '肝', '脾', '肺', '肾']
DATA_DIR = Path('/root/autodl-tmp/Shen/dataset-2')
SAVE_DIR = Path('/root/autodl-tmp/Shen/attn_v2')
IMG_SIZE = 448
BATCH_SIZE = 8          # B3 + 448 需要更多显存, batch缩小
EPOCHS = 50
N_FOLDS = 5
N_REPEATS = 3
VAL_RATIO = 0.18
SEEDS = [42, 123, 456, 789, 2023]
PATIENCE = 15
MIXUP_ALPHA = 0.4
SWA_START_EPOCH = 45    # 最后5轮做SWA
WARMUP_EPOCHS = 5


# ============ Multi-Head Self-Attention Pooling ============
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


# ============ Model: EfficientNet-B3 + MHSA ============
class TongueClassifierV2(nn.Module):
    def __init__(self, num_classes=5, dropout=0.3, num_heads=4):
        super().__init__()
        backbone = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)
        self.features = backbone.features  # B3输出 1536 channels
        self.feat_dim = 1536
        self.pool = MHSAPooling(self.feat_dim, num_heads=num_heads, dropout=0.1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feat_dim, 512),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)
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
    def __init__(self, alpha, gamma=2.0, label_smoothing=0.1):
        super().__init__()
        self.register_buffer('alpha', alpha)
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, x, t):
        ce = F.cross_entropy(x, t, reduction='none', label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce)
        return (self.alpha[t] * (1 - pt) ** self.gamma * ce).mean()


# ============ Mixup ============
def mixup_data(x, y, alpha=0.4):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion_fn, pred, y_a, y_b, lam):
    return lam * criterion_fn(pred, y_a) + (1 - lam) * criterion_fn(pred, y_b)


# ============ Augmentation ============
def get_transforms(is_train, size=IMG_SIZE):
    if is_train:
        return transforms.Compose([
            transforms.Resize((size + 40, size + 40)),
            transforms.RandomCrop(size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.15),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35, hue=0.05),
            transforms.RandomAffine(0, translate=(0.1, 0.1), scale=(0.85, 1.15)),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ])
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


# ============ Warmup + Cosine LR scheduler ============
class WarmupCosineScheduler:
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lrs = [pg['lr'] for pg in optimizer.param_groups]

    def step(self, epoch):
        if epoch < self.warmup_epochs:
            # Linear warmup
            factor = (epoch + 1) / self.warmup_epochs
        else:
            # Cosine decay
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            factor = 0.5 * (1 + np.cos(np.pi * progress))
        for pg, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            pg['lr'] = max(self.min_lr, base_lr * factor)
# ============ Training one model ============
def train_one_model(train_paths, train_labels, val_paths, val_labels,
                    alpha, device, seed, dropout):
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

    model = TongueClassifierV2(num_classes=len(CLASSES), dropout=dropout, num_heads=4).to(device)
    criterion = FocalLoss(alpha, gamma=2.0, label_smoothing=0.1)

    # 差分学习率: backbone慢, head/pool快
    backbone_params = list(model.features.parameters())
    head_params = list(model.pool.parameters()) + list(model.classifier.parameters())
    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': 5e-5, 'weight_decay': 1e-2},
        {'params': head_params, 'lr': 2e-4, 'weight_decay': 1e-3},
    ])
    scheduler = WarmupCosineScheduler(optimizer, WARMUP_EPOCHS, EPOCHS)

    # SWA
    swa_model = AveragedModel(model)
    swa_started = False

    best_acc = 0
    best_state = None
    no_improve = 0

    for epoch in range(EPOCHS):
        model.train()
        scheduler.step(epoch)

        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            # Mixup
            mixed_imgs, y_a, y_b, lam = mixup_data(imgs, labels, MIXUP_ALPHA)
            optimizer.zero_grad()
            outputs = model(mixed_imgs)
            loss = mixup_criterion(
                lambda pred, t: criterion(pred, t), outputs, y_a, y_b, lam)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # SWA: 最后几轮平均权重
        if epoch >= SWA_START_EPOCH:
            swa_model.update_parameters(model)
            swa_started = True

        # Val评估 (仅选epoch, 不是最终指标)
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

    # 如果SWA启动了, 用SWA模型的权重(通常更稳)
    if swa_started:
        # 在train数据上更新BN统计量
        torch.optim.swa_utils.update_bn(train_loader, swa_model, device=device)
        swa_state = {k: v.cpu().clone() for k, v in swa_model.module.state_dict().items()}
        # 对比SWA和best的val acc, 取更优的
        swa_model_eval = TongueClassifierV2(num_classes=len(CLASSES), dropout=dropout, num_heads=4).to(device)
        swa_model_eval.load_state_dict(swa_state)
        swa_model_eval.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                out = swa_model_eval(imgs)
                correct += (out.argmax(1).cpu() == labels).sum().item()
                total += len(labels)
        swa_acc = correct / total
        if swa_acc > best_acc:
            best_state = swa_state
        del swa_model_eval

    return best_state
# ============ Inference with TTA ============
def predict_ensemble(models_list, test_loader, device):
    all_logits = []
    all_truths = []

    for model in models_list:
        model.eval()
        model_logits = []
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs = imgs.to(device)
                # TTA: 原图 + 水平翻转 + 垂直翻转
                out1 = model(imgs)
                out2 = model(torch.flip(imgs, dims=[3]))
                out3 = model(torch.flip(imgs, dims=[2]))
                logits = out1 + out2 + out3
                model_logits.append(logits.cpu())
                if len(all_logits) == 0:
                    all_truths.extend(labels.numpy())
        all_logits.append(torch.cat(model_logits, dim=0))

    logits_stack = torch.stack(all_logits, dim=0)

    # Soft voting
    probs = F.softmax(logits_stack, dim=-1)
    avg_probs = probs.mean(dim=0)
    soft_preds = avg_probs.argmax(dim=1).numpy()

    # Hard voting
    per_model_preds = logits_stack.argmax(dim=-1)
    hard_preds = []
    for i in range(per_model_preds.shape[1]):
        votes = per_model_preds[:, i].numpy()
        hard_preds.append(np.bincount(votes, minlength=len(CLASSES)).argmax())
    hard_preds = np.array(hard_preds)

    return hard_preds, soft_preds, np.array(all_truths)


# ============ Main ============
def main():
    print("=" * 60)
    print("MHSA 集成 v2 — 高精度版 (目标70%)")
    print(f"  Backbone: EfficientNet-B3 | Input: {IMG_SIZE}px")
    print(f"  Mixup α={MIXUP_ALPHA} | 差分LR | SWA | Warmup {WARMUP_EPOCHS}ep")
    print(f"  重复 {N_REPEATS} 次 × {N_FOLDS} 折 = {N_REPEATS * N_FOLDS} 轮")
    print(f"  每轮 {len(SEEDS)} seed → 集成 (soft+hard voting)")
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

    class_counts = np.bincount(labels, minlength=len(CLASSES)).astype(float)
    alpha = torch.FloatTensor(1.0 / (class_counts + 1e-6)).to(device)
    alpha = alpha / alpha.sum() * len(CLASSES)

    # ============ Repeated Stratified K-Fold ============
    pooled_hard, pooled_soft, pooled_true = [], [], []

    for rep in range(N_REPEATS):
        rep_seed = rep * 1000 + 7
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=rep_seed)
        print(f"\n{'='*60}")
        print(f"重复 {rep+1}/{N_REPEATS} (split seed={rep_seed})")
        print(f"{'='*60}")

        for fold_idx, (outer_train_idx, test_idx) in enumerate(skf.split(paths, labels), 1):
            print(f"\n  Fold {fold_idx}/{N_FOLDS} | "
                  f"Train: {len(outer_train_idx)} | Test: {len(test_idx)}")

            inner_train_idx, val_idx = train_test_split(
                outer_train_idx, test_size=VAL_RATIO,
                stratify=labels[outer_train_idx],
                random_state=fold_idx + rep_seed)
            print(f"    Inner train: {len(inner_train_idx)} | Val: {len(val_idx)}")

            fold_models = []
            for seed in SEEDS:
                dropout = 0.3 + 0.02 * SEEDS.index(seed)
                best_state = train_one_model(
                    paths[inner_train_idx], labels[inner_train_idx],
                    paths[val_idx], labels[val_idx],
                    alpha, device, seed, dropout)
                model = TongueClassifierV2(num_classes=len(CLASSES),
                                           dropout=dropout, num_heads=4).to(device)
                model.load_state_dict(best_state)
                fold_models.append(model)
                print(f"      Seed {seed} ✓")

            test_ds = TongueDataset(paths[test_idx], labels[test_idx], get_transforms(False))
            test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                                     num_workers=4, pin_memory=True)
            hard_preds, soft_preds, truths = predict_ensemble(fold_models, test_loader, device)

            fold_soft_acc = np.mean(soft_preds == truths)
            fold_hard_acc = np.mean(hard_preds == truths)
            print(f"    Test — Soft: {fold_soft_acc:.4f} | Hard: {fold_hard_acc:.4f}")

            pooled_hard.extend(hard_preds)
            pooled_soft.extend(soft_preds)
            pooled_true.extend(truths)

            del fold_models
            torch.cuda.empty_cache()

    # ============ 汇总 ============
    pooled_hard = np.array(pooled_hard)
    pooled_soft = np.array(pooled_soft)
    pooled_true = np.array(pooled_true)

    hard_acc = np.mean(pooled_hard == pooled_true)
    soft_acc = np.mean(pooled_soft == pooled_true)

    print("\n" + "=" * 60)
    print(f"汇总结果 ({N_REPEATS}×{N_FOLDS}={N_REPEATS*N_FOLDS} 折, "
          f"{len(pooled_true)} 条test预测)")
    print("=" * 60)
    print(f"\n★ Soft Voting 总准确率: {soft_acc:.4f}")
    print(classification_report(pooled_true, pooled_soft, target_names=CLASSES, digits=4, zero_division=0))
    print(f"★ Hard Voting 总准确率: {hard_acc:.4f}")
    print(classification_report(pooled_true, pooled_hard, target_names=CLASSES, digits=4, zero_division=0))

    # 混淆矩阵
    print("混淆矩阵 (Soft):")
    cm = confusion_matrix(pooled_true, pooled_soft)
    print("     " + "  ".join(f"{c:>3s}" for c in CLASSES))
    for i, row in enumerate(cm):
        print(f"  {CLASSES[i]}  " + "  ".join(f"{x:3d}" for x in row))

    # ============ 全量训练最终模型 ============
    print(f"\n{'='*60}")
    print("全量训练最终部署模型")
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
        model = TongueClassifierV2(num_classes=len(CLASSES), dropout=dropout, num_heads=4).to(device)

        backbone_params = list(model.features.parameters())
        head_params = list(model.pool.parameters()) + list(model.classifier.parameters())
        optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': 5e-5, 'weight_decay': 1e-2},
            {'params': head_params, 'lr': 2e-4, 'weight_decay': 1e-3},
        ])
        scheduler = WarmupCosineScheduler(optimizer, WARMUP_EPOCHS, EPOCHS)
        criterion = FocalLoss(alpha, gamma=2.0, label_smoothing=0.1)

        model.train()
        for epoch in range(EPOCHS):
            scheduler.step(epoch)
            for imgs, lbls in full_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                mixed_imgs, y_a, y_b, lam = mixup_data(imgs, lbls, MIXUP_ALPHA)
                optimizer.zero_grad()
                loss = mixup_criterion(
                    lambda pred, t: criterion(pred, t), mixed_imgs, y_a, y_b, lam)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

        save_path = SAVE_DIR / f'model_v2_{seed}.pth'
        torch.save(model.state_dict(), save_path)
        print(f"  已保存: {save_path}")

    # 保存结果
    result_path = SAVE_DIR / 'results.txt'
    with open(result_path, 'w') as f:
        f.write(f"MHSA Ensemble v2 — EfficientNet-B3 + Mixup + SWA\n")
        f.write(f"Repeated Stratified {N_FOLDS}-Fold CV × {N_REPEATS} repeats\n")
        f.write(f"Total test predictions: {len(pooled_true)}\n")
        f.write(f"Input: {IMG_SIZE}px | Mixup α={MIXUP_ALPHA}\n\n")
        f.write(f"Soft Voting Accuracy: {soft_acc:.4f}\n")
        f.write(f"Hard Voting Accuracy: {hard_acc:.4f}\n\n")
        f.write("Soft Voting Report:\n")
        f.write(classification_report(pooled_true, pooled_soft, target_names=CLASSES, digits=4, zero_division=0))
        f.write("\nHard Voting Report:\n")
        f.write(classification_report(pooled_true, pooled_hard, target_names=CLASSES, digits=4, zero_division=0))
    print(f"\n结果已保存: {result_path}")
    print(f"目标70% vs 实际: Soft {soft_acc:.4f} | Hard {hard_acc:.4f}")
    print("完成!")


if __name__ == '__main__':
    main()
