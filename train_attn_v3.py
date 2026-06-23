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

v3 关键改动: 两阶段���调
  Stage 1: 冻结backbone, 只训MHSA+classifier (15ep, lr=1e-3)
  Stage 2: 解冻backbone, 全网微调 (30ep, backbone lr=1e-5, head lr=5e-5)
  这比一开始就全量微调好——小样本下避免backbone过拟合噪声。

输出与已有产物隔离：模型存到 ./attn_v3/ ，不覆盖任何现有 .pth。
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
SAVE_DIR = Path('/root/autodl-tmp/Shen/attn_v3')
IMG_SIZE = 384
BATCH_SIZE = 12
STAGE1_EPOCHS = 15      # 冻结backbone, 只训head
STAGE2_EPOCHS = 30      # 解冻, 全网微调
N_FOLDS = 5
N_REPEATS = 3
VAL_RATIO = 0.18
SEEDS = [42, 123, 456, 789, 2023]
PATIENCE = 10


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
# === NEXT SECTION ===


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

    def freeze_backbone(self):
        for p in self.features.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        for p in self.features.parameters():
            p.requires_grad = True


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


# ============ Two-stage Training ============
def train_one_model(train_paths, train_labels, val_paths, val_labels,
                    alpha, device, seed, dropout):
    """
    两阶段微调:
      Stage 1: 冻结backbone, 只训MHSA+classifier (高lr, 快速收敛)
      Stage 2: 解冻backbone, 全网微调 (低lr, 避免破坏预训练特征)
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

    best_acc = 0
    best_state = None

    # ---- Stage 1: 冻结backbone, 只训head ----
    model.freeze_backbone()
    head_params = list(model.pool.parameters()) + list(model.classifier.parameters())
    opt1 = torch.optim.AdamW(head_params, lr=1e-3, weight_decay=1e-3)
    sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=STAGE1_EPOCHS, eta_min=1e-5)

    for epoch in range(STAGE1_EPOCHS):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            opt1.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt1.step()
        sch1.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                correct += (model(imgs).argmax(1).cpu() == labels).sum().item()
                total += len(labels)
        acc = correct / total
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # ---- Stage 2: 解冻backbone, 全网微调 ----
    model.unfreeze_backbone()
    opt2 = torch.optim.AdamW([
        {'params': model.features.parameters(), 'lr': 1e-5},
        {'params': head_params, 'lr': 5e-5},
    ], weight_decay=1e-3)
    sch2 = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt2, T_0=10, T_mult=2, eta_min=1e-6)

    no_improve = 0
    for epoch in range(STAGE2_EPOCHS):
        model.train()
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            opt2.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
        sch2.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                correct += (model(imgs).argmax(1).cpu() == labels).sum().item()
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


# ============ TTA Inference ============
def predict_ensemble(models_list, test_loader, device):
    all_logits = []
    all_truths = []
    for model in models_list:
        model.eval()
        model_logits = []
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs = imgs.to(device)
                out1 = model(imgs)
                out2 = model(torch.flip(imgs, dims=[3]))
                logits = out1 + out2
                model_logits.append(logits.cpu())
                if len(all_logits) == 0:
                    all_truths.extend(labels.numpy())
        all_logits.append(torch.cat(model_logits, dim=0))

    logits_stack = torch.stack(all_logits, dim=0)
    probs = F.softmax(logits_stack, dim=-1)
    avg_probs = probs.mean(dim=0)
    soft_preds = avg_probs.argmax(dim=1).numpy()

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
    print("MHSA 集成 v3 — 两阶段微调 (freeze→unfreeze)")
    print(f"  Stage1: 冻结backbone {STAGE1_EPOCHS}ep (lr=1e-3)")
    print(f"  Stage2: 解冻全网 {STAGE2_EPOCHS}ep (bb=1e-5, head=5e-5)")
    print(f"  {N_REPEATS}×{N_FOLDS}折 | {len(SEEDS)} seed集成")
    print("=" * 60)

    os.makedirs(SAVE_DIR, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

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

    pooled_hard, pooled_soft, pooled_true = [], [], []

    for rep in range(N_REPEATS):
        rep_seed = rep * 1000 + 7
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=rep_seed)
        print(f"\n{'='*60}")
        print(f"重复 {rep+1}/{N_REPEATS} (split seed={rep_seed})")

        for fold_idx, (outer_train_idx, test_idx) in enumerate(skf.split(paths, labels), 1):
            inner_train_idx, val_idx = train_test_split(
                outer_train_idx, test_size=VAL_RATIO,
                stratify=labels[outer_train_idx],
                random_state=fold_idx + rep_seed)
            print(f"\n  Fold {fold_idx}/{N_FOLDS} | "
                  f"Train:{len(inner_train_idx)} Val:{len(val_idx)} Test:{len(test_idx)}")

            fold_models = []
            for seed in SEEDS:
                dropout = 0.3 + 0.02 * SEEDS.index(seed)
                best_state = train_one_model(
                    paths[inner_train_idx], labels[inner_train_idx],
                    paths[val_idx], labels[val_idx],
                    alpha, device, seed, dropout)
                model = TongueClassifier(num_classes=len(CLASSES),
                                         dropout=dropout, num_heads=4).to(device)
                model.load_state_dict(best_state)
                fold_models.append(model)
                print(f"      Seed {seed} ✓")

            test_ds = TongueDataset(paths[test_idx], labels[test_idx], get_transforms(False))
            test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                                     num_workers=4, pin_memory=True)
            hard_preds, soft_preds, truths = predict_ensemble(fold_models, test_loader, device)
            print(f"    Test — Soft: {np.mean(soft_preds==truths):.4f} | "
                  f"Hard: {np.mean(hard_preds==truths):.4f}")

            pooled_hard.extend(hard_preds)
            pooled_soft.extend(soft_preds)
            pooled_true.extend(truths)
            del fold_models; torch.cuda.empty_cache()

    # 汇总
    pooled_hard = np.array(pooled_hard)
    pooled_soft = np.array(pooled_soft)
    pooled_true = np.array(pooled_true)
    hard_acc = np.mean(pooled_hard == pooled_true)
    soft_acc = np.mean(pooled_soft == pooled_true)

    print("\n" + "=" * 60)
    print(f"汇总 ({N_REPEATS}×{N_FOLDS}折, {len(pooled_true)} 条预测)")
    print("=" * 60)
    print(f"\n★ Soft Voting: {soft_acc:.4f}")
    print(classification_report(pooled_true, pooled_soft, target_names=CLASSES, digits=4, zero_division=0))
    print(f"★ Hard Voting: {hard_acc:.4f}")
    print(classification_report(pooled_true, pooled_hard, target_names=CLASSES, digits=4, zero_division=0))
    cm = confusion_matrix(pooled_true, pooled_soft)
    print("混淆矩阵 (Soft):")
    print("     " + "  ".join(f"{c:>3s}" for c in CLASSES))
    for i, row in enumerate(cm):
        print(f"  {CLASSES[i]}  " + "  ".join(f"{x:3d}" for x in row))

    # 全量训练
    print(f"\n全量训练部署模型...")
    full_w = 1.0 / (class_counts[labels] + 1e-6)
    full_sampler = WeightedRandomSampler(full_w, len(labels), replacement=True)
    full_ds = TongueDataset(paths, labels, get_transforms(True))
    full_loader = DataLoader(full_ds, batch_size=BATCH_SIZE, sampler=full_sampler,
                             num_workers=4, pin_memory=True)
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        dropout = 0.3 + 0.02 * SEEDS.index(seed)
        model = TongueClassifier(num_classes=len(CLASSES), dropout=dropout, num_heads=4).to(device)
        # Stage 1
        model.freeze_backbone()
        hp = list(model.pool.parameters()) + list(model.classifier.parameters())
        o1 = torch.optim.AdamW(hp, lr=1e-3, weight_decay=1e-3)
        s1 = torch.optim.lr_scheduler.CosineAnnealingLR(o1, T_max=STAGE1_EPOCHS, eta_min=1e-5)
        model.train()
        for ep in range(STAGE1_EPOCHS):
            for imgs, lbls in full_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                o1.zero_grad(); loss = criterion(model(imgs), lbls)
                loss.backward(); o1.step()
            s1.step()
        # Stage 2
        model.unfreeze_backbone()
        o2 = torch.optim.AdamW([
            {'params': model.features.parameters(), 'lr': 1e-5},
            {'params': hp, 'lr': 5e-5},
        ], weight_decay=1e-3)
        s2 = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(o2, T_0=10, T_mult=2, eta_min=1e-6)
        for ep in range(STAGE2_EPOCHS):
            model.train()
            for imgs, lbls in full_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                o2.zero_grad(); loss = criterion(model(imgs), lbls)
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); o2.step()
            s2.step()
        torch.save(model.state_dict(), SAVE_DIR / f'model_v3_{seed}.pth')
        print(f"  已保存: model_v3_{seed}.pth")

    result_path = SAVE_DIR / 'results.txt'
    with open(result_path, 'w') as f:
        f.write(f"MHSA Ensemble v3 — 两阶段微调\n")
        f.write(f"Stage1: freeze backbone {STAGE1_EPOCHS}ep | Stage2: unfreeze {STAGE2_EPOCHS}ep\n")
        f.write(f"Repeated {N_FOLDS}-Fold × {N_REPEATS} | {len(pooled_true)} predictions\n\n")
        f.write(f"Soft Voting: {soft_acc:.4f}\nHard Voting: {hard_acc:.4f}\n\n")
        f.write("Soft Report:\n")
        f.write(classification_report(pooled_true, pooled_soft, target_names=CLASSES, digits=4, zero_division=0))
        f.write("\nHard Report:\n")
        f.write(classification_report(pooled_true, pooled_hard, target_names=CLASSES, digits=4, zero_division=0))
    print(f"\n结果: {result_path}")
    print(f"Soft {soft_acc:.4f} | Hard {hard_acc:.4f}")
    print("完成!")


if __name__ == '__main__':
    main()
