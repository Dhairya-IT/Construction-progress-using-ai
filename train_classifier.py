#!/usr/bin/env python3
"""
train_classifier.py

Behaviour changes:
 - Best model is chosen by lowest validation LOSS (val_loss).
 - Early stopping removed: training runs for the full number of epochs specified.
 - All other features retained: augmentations, MixUp, L2 (weight decay), label smoothing,
   dropout in classifier head, class weights, optional AMP (use --use_amp).

Usage example:
    python3 train_classifier.py \
      --data_dir final/all_phases_dataset \
      --model efficientnet_b0 \
      --epochs 30 \
      --batch 16 \
      --imgsz 640 \
      --device cuda \
      --weight_decay 1e-4 \
      --label_smoothing 0.1 \
      --mixup_alpha 0.2 \
      --dropout 0.2 \
      --use_class_weights \
      --use_amp
"""

import argparse
import random
import time
from pathlib import Path
import numpy as np
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm

# Albumentations optional
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    USE_ALB = True
except Exception:
    USE_ALB = False

# AMP imports (if CUDA available and user wants it)
from torch.cuda.amp import autocast, GradScaler

# -------------------------
# Dataset
# -------------------------
class ImageFolderDataset(Dataset):
    def __init__(self, root, classes, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.samples = []
        self.classes = classes
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        for c in classes:
            p = self.root / c
            if not p.exists():
                continue
            for im in sorted(p.iterdir()):
                if im.is_file() and im.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    self.samples.append((str(im), self.class_to_idx[c]))
        random.shuffle(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is None:
            x = transforms.ToTensor()(image)
        else:
            if USE_ALB and isinstance(self.transform, A.Compose):
                img = np.array(image)
                out = self.transform(image=img)
                x = out["image"]
            else:
                x = self.transform(image)
        return x, label

# -------------------------
# MixUp helper
# -------------------------
def mixup_data(x, y, alpha=0.2, device='cpu'):
    if alpha <= 0:
        return x, y, None, None
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(device)
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

# -------------------------
# Transforms / Augmentations
# -------------------------
def get_transforms(img_size, train=True):
    if USE_ALB:
        if train:
            return A.Compose([
                A.RandomResizedCrop(img_size, img_size, scale=(0.7,1.0), ratio=(0.9,1.1), p=1.0),
                A.HorizontalFlip(p=0.5),
                A.Rotate(limit=10, p=0.4),
                A.OneOf([
                    A.MotionBlur(blur_limit=5),
                    A.MedianBlur(blur_limit=3),
                    A.GaussianBlur(blur_limit=3),
                ], p=0.2),
                A.OneOf([
                    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2),
                    A.CLAHE(clip_limit=2),
                ], p=0.5),
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.25),
                A.CoarseDropout(max_holes=8, max_height=int(img_size*0.06), max_width=int(img_size*0.06), p=0.25),
                A.ShiftScaleRotate(shift_limit=0.02, scale_limit=0.06, rotate_limit=5, p=0.3),
                A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
                ToTensorV2(),
            ])
        else:
            return A.Compose([
                A.Resize(img_size, img_size),
                A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
                ToTensorV2(),
            ])
    else:
        if train:
            return transforms.Compose([
                transforms.RandomResizedCrop(img_size, scale=(0.8,1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(8),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
            ])
        else:
            return transforms.Compose([
                transforms.Resize(int(img_size * 1.0)),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
            ])

# -------------------------
# Model builder (dropout injection)
# -------------------------
def build_model(name, num_classes, dropout_p=0.2, pretrained=True):
    name = name.lower()
    if 'resnet18' in name:
        model = models.resnet18(pretrained=pretrained)
        in_feats = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(in_feats, num_classes))
    elif 'resnet50' in name:
        model = models.resnet50(pretrained=pretrained)
        in_feats = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(in_feats, num_classes))
    elif 'efficientnet_b0' in name:
        model = models.efficientnet_b0(pretrained=pretrained)
        try:
            in_feats = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(in_feats, num_classes)
            if isinstance(model.classifier[0], nn.Dropout):
                model.classifier[0].p = dropout_p
            else:
                model.classifier = nn.Sequential(nn.Dropout(p=dropout_p), model.classifier[1])
        except Exception:
            model.classifier = nn.Sequential(nn.Dropout(p=dropout_p), nn.Linear(model.classifier.in_features, num_classes))
    elif 'mobilenet_v3_small' in name:
        model = models.mobilenet_v3_small(pretrained=pretrained)
        in_feats = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_feats, num_classes)
        if isinstance(model.classifier[0], nn.Dropout):
            model.classifier[0].p = dropout_p
    else:
        raise ValueError(f"Unknown model: {name}")
    return model

# -------------------------
# Training / validation loops (AMP-aware)
# -------------------------
def train_one_epoch(model, loader, criterion, optimizer, device, mixup_alpha=0.0, scaler=None, use_amp=False):
    model.train()
    running_loss = 0.0
    running_corrects = 0.0
    total = 0
    for inputs, labels in tqdm(loader, desc="train"):
        inputs = inputs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        if mixup_alpha > 0:
            inputs, y_a, y_b, lam = mixup_data(inputs, labels, alpha=mixup_alpha, device=device)
            if use_amp:
                with autocast():
                    outputs = model(inputs)
                    loss = lam * criterion(outputs, y_a) + (1 - lam) * criterion(outputs, y_b)
            else:
                outputs = model(inputs)
                loss = lam * criterion(outputs, y_a) + (1 - lam) * criterion(outputs, y_b)

            preds = outputs.argmax(dim=1)
            running_corrects += (lam * (preds == y_a).sum().item() + (1 - lam) * (preds == y_b).sum().item())
        else:
            if use_amp:
                with autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)

            preds = outputs.argmax(dim=1)
            running_corrects += (preds == labels).sum().item()

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        total += inputs.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_corrects / total
    return epoch_loss, epoch_acc

def eval_model(model, loader, criterion, device, use_amp=False):
    model.eval()
    running_loss = 0.0
    running_corrects = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc="eval"):
            inputs = inputs.to(device)
            labels = labels.to(device)
            if use_amp:
                with autocast():
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)
            running_corrects += (preds == labels).sum().item()
            running_loss += loss.item() * inputs.size(0)
            total += inputs.size(0)
    epoch_loss = running_loss / total
    epoch_acc = running_corrects / total
    return epoch_loss, epoch_acc

# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="path to dataset (train/val/test)")
    parser.add_argument("--model", default="efficientnet_b0", choices=["resnet18","resnet50","efficientnet_b0","mobilenet_v3_small"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr_head", type=float, default=1e-3)
    parser.add_argument("--lr_full", type=float, default=1e-4)
    parser.add_argument("--freeze_epochs", type=int, default=6)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--label_smoothing", type=float, default=0.0)
    parser.add_argument("--mixup_alpha", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--use_class_weights", action="store_true")
    parser.add_argument("--use_amp", action="store_true", help="use automatic mixed precision (CUDA only)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=3, help="unused (kept for compatibility)")
    args = parser.parse_args()

    # reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)

    data_dir = Path(args.data_dir)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    if not train_dir.exists():
        raise SystemExit(f"Train dir not found: {train_dir}")

    classes = sorted([p.name for p in train_dir.iterdir() if p.is_dir()])
    num_classes = len(classes)
    print("Classes:", classes)

    train_tf = get_transforms(args.imgsz, train=True)
    val_tf = get_transforms(args.imgsz, train=False)

    train_ds = ImageFolderDataset(train_dir, classes, transform=train_tf)
    val_ds = ImageFolderDataset(val_dir, classes, transform=val_tf)
    test_ds = ImageFolderDataset(test_dir, classes, transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    device = torch.device(args.device)
    use_amp = args.use_amp and device.type == "cuda"
    scaler = GradScaler() if use_amp else None

    model = build_model(args.model, num_classes, dropout_p=args.dropout, pretrained=True).to(device)

    # compute class weights if requested
    class_weights = None
    if args.use_class_weights:
        counts = []
        for c in classes:
            n = len(list((train_dir / c).glob("*.jpg")))
            counts.append(n)
        print("train counts:", dict(zip(classes, counts)))
        freq = np.array(counts, dtype=np.float32)
        weights = freq.sum() / (freq + 1e-8)
        weights = weights / weights.sum() * len(weights)
        class_weights = torch.tensor(weights, dtype=torch.float).to(device)
        print("class_weights:", class_weights.cpu().numpy())

    # criterion with optional label smoothing and class weights
    if args.label_smoothing and args.label_smoothing > 0:
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Phase A: freeze backbone and train head
    for name, param in model.named_parameters():
        param.requires_grad = False

    if 'resnet' in args.model:
        for p in model.fc.parameters():
            p.requires_grad = True
    elif 'efficientnet' in args.model:
        for p in model.classifier.parameters():
            p.requires_grad = True
    elif 'mobilenet' in args.model:
        for p in model.classifier.parameters():
            p.requires_grad = True

    head_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(head_params, lr=args.lr_head, weight_decay=args.weight_decay)

    best_val_loss = float("inf")
    best_state = None

    print("=== Phase A: train head only ===")
    for epoch in range(1, args.freeze_epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                                mixup_alpha=args.mixup_alpha, scaler=scaler, use_amp=use_amp)
        val_loss, val_acc = eval_model(model, val_loader, criterion, device, use_amp=use_amp)
        t1 = time.time()
        print(f"[PhaseA] Epoch {epoch}/{args.freeze_epochs}  train_loss={train_loss:.4f} train_acc={train_acc:.4f}  val_loss={val_loss:.4f} val_acc={val_acc:.4f}  time={t1-t0:.1f}s")
        # select best by lowest val_loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
            print(f"New best model (val_loss improved to {best_val_loss:.4f})")

    # Phase B: unfreeze full model and fine-tune
    for param in model.parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(model.parameters(), lr=args.lr_full, weight_decay=args.weight_decay)
    # ReduceLROnPlateau now monitors val_loss (mode='min')
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    print("=== Phase B: fine-tune full model ===")
    for epoch in range(args.freeze_epochs + 1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device,
                                                mixup_alpha=args.mixup_alpha, scaler=scaler, use_amp=use_amp)
        val_loss, val_acc = eval_model(model, val_loader, criterion, device, use_amp=use_amp)
        # scheduler step with val_loss (we monitor loss, so pass val_loss)
        scheduler.step(val_loss)
        t1 = time.time()
        print(f"[PhaseB] Epoch {epoch}/{args.epochs}  train_loss={train_loss:.4f} train_acc={train_acc:.4f}  val_loss={val_loss:.4f} val_acc={val_acc:.4f}  time={t1-t0:.1f}s")
        # select best by lowest val_loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
            print(f"New best model (val_loss improved to {best_val_loss:.4f})")

    # After all epochs, load best_state (lowest val_loss) and test
    if best_state is not None:
        model.load_state_dict(best_state)

    test_loss, test_acc = eval_model(model, test_loader, criterion, device, use_amp=use_amp)
    print(f"Test loss: {test_loss:.4f}  Test acc: {test_acc:.4f}")

    out_dir = Path("trained_models")
    out_dir.mkdir(exist_ok=True)
    ts = int(time.time())
    ckpt = out_dir / f"classifier_{args.model}_{ts}.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'classes': classes,
        'img_size': args.imgsz,
        'arch': args.model
    }, ckpt)
    print("Saved best model (by val_loss) to:", ckpt)

if __name__ == "__main__":
    main()
