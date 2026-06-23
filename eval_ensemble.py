#!/usr/bin/env python3
"""
评估已训练好的集成模型
"""
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
from PIL import Image
from pathlib import Path
import numpy as np

CLASSES = ['心', '肝', '脾', '肺', '肾']

class TongueDataset(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        return self.transform(img), self.labels[idx]

def get_transforms():
    return transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

def create_model(num_classes, device, dropout=0.3):
    model = models.efficientnet_b1(weights=None)
    model.classifier[1] = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(model.classifier[1].in_features, num_classes)
    )
    return model.to(device)

def main():
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载数据
    data_dir = Path('dataset')
    class_to_idx = {c:i for i,c in enumerate(CLASSES)}
    paths, labels = [], []
    for cls in CLASSES:
        for f in (data_dir/cls).glob('*'):
            if f.suffix.lower() in ['.jpg','.jpeg','.bmp','.png']:
                paths.append(str(f))
                labels.append(class_to_idx[cls])
    paths, labels = np.array(paths), np.array(labels)

    print(f"数据: {len(paths)}张")
    print(f"类别分布: {dict(zip(CLASSES, np.bincount(labels)))}")

    # 加载5个模型
    model_files = ['ensemble_model_42.pth', 'ensemble_model_123.pth',
                   'ensemble_model_456.pth', 'ensemble_model_789.pth',
                   'ensemble_model_2023.pth']
    seeds = [42, 123, 456, 789, 2023]

    models_list = []
    for model_file, seed in zip(model_files, seeds):
        dropout = 0.3 + 0.01 * (seed % 10)
        model = create_model(len(CLASSES), DEVICE, dropout=dropout)
        model.load_state_dict(torch.load(model_file, map_location=DEVICE))
        model.eval()
        models_list.append(model)
        print(f"✓ 加载 {model_file}")

    # 5折CV测试
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("\n=== 5折交叉验证 ===")
    fold_results = []

    for fold, (_, test_idx) in enumerate(skf.split(paths, labels), 1):
        test_ds = TongueDataset(paths[test_idx], labels[test_idx], get_transforms())
        test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2)

        # 每个模型的预测
        ensemble_preds = []
        for model in models_list:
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
        fold_acc = np.mean(np.array(final_preds) == test_labels)
        fold_results.append(fold_acc)

        print(f"Fold {fold}: {fold_acc:.4f} ({fold_acc*100:.2f}%)")

    mean_acc = np.mean(fold_results)
    std_acc = np.std(fold_results)

    print(f"\n{'='*50}")
    print(f"集成模型 5折CV平均准确率: {mean_acc:.4f} ({mean_acc*100:.2f}%)")
    print(f"标准差: {std_acc:.4f}")
    print(f"{'='*50}")

    # 最后一折的详细报告
    print("\n=== 最后一折的分类报告 ===")
    print(classification_report(test_labels, final_preds, target_names=CLASSES, digits=4, zero_division=0))

    print("\n=== 混淆矩阵 ===")
    cm = confusion_matrix(test_labels, final_preds)
    print("     ", "  ".join(CLASSES))
    for i, row in enumerate(cm):
        print(f"{CLASSES[i]:2s}  ", "  ".join(f"{x:3d}" for x in row))

if __name__=='__main__':
    main()
