#!/usr/bin/env python3
# save as plot_training_graphs.py
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import csv
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report

DEFAULT_CKPT = Path("trained_models/classifier_efficientnet_b0_1763712274.pth")

def plot_from_csv(path: Path, out_prefix="loss_acc"):
    epochs, train_loss, val_loss, train_acc, val_acc = [], [], [], [], []
    with open(path, newline='') as f:
        r = csv.DictReader(f)
        for row in r:
            epochs.append(int(row.get("epoch", len(epochs)+1)))
            train_loss.append(float(row.get("train_loss", np.nan)))
            val_loss.append(float(row.get("val_loss", np.nan)))
            train_acc.append(float(row.get("train_acc", np.nan)))
            val_acc.append(float(row.get("val_acc", np.nan)))
    if epochs:
        plt.figure(); plt.plot(epochs, train_loss, label="train_loss"); plt.plot(epochs, val_loss, label="val_loss")
        plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend(); plt.grid(True); plt.title("Loss"); plt.savefig(f"{out_prefix}_loss.png")
        plt.figure(); plt.plot(epochs, train_acc, label="train_acc"); plt.plot(epochs, val_acc, label="val_acc")
        plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.legend(); plt.grid(True); plt.title("Accuracy"); plt.savefig(f"{out_prefix}_acc.png")
        plt.show()
        print(f"Saved {out_prefix}_loss.png and {out_prefix}_acc.png")
        return True
    return False

def try_load_history_np(path: Path):
    try:
        d = np.load(path, allow_pickle=True)
        # If it's an array with history dict inside
        if isinstance(d, np.lib.npyio.NpzFile):
            # npz with keys
            keys = list(d.keys())
            if "train_loss" in keys:
                return dict(d)
        else:
            return d.tolist()
    except Exception:
        return None

def build_stub(arch_hint: str, num_classes: int):
    from torchvision import models
    arch = (arch_hint or "").lower()
    if "efficientnet" in arch:
        m = models.efficientnet_b0(pretrained=False)
        try:
            in_feats = m.classifier[1].in_features
            m.classifier[1] = nn.Linear(in_feats, num_classes)
        except Exception:
            m.classifier = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(m.classifier.in_features, num_classes))
        return m
    if "resnet50" in arch:
        m = models.resnet50(pretrained=False)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    m = models.resnet18(pretrained=False)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m

def load_ckpt(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise RuntimeError("Checkpoint must be dict saved by train_classifier.py")
    state = ckpt.get("model_state_dict")
    classes = ckpt.get("classes")
    img_size = int(ckpt.get("img_size", 640))
    arch = ckpt.get("arch", None)
    if state is None or classes is None:
        raise RuntimeError("Checkpoint missing keys")
    model = build_stub(arch, len(classes))
    model.load_state_dict(state, strict=False)
    model.eval()
    return model, classes, img_size

def evaluate_test_set(model, classes, img_size, batch=16, device="cpu"):
    # find test under final/*
    root = Path("final")
    test_root = None
    for ds in sorted(root.iterdir()):
        cand = ds / "test"
        if cand.exists() and any(cand.iterdir()):
            test_root = cand
            break
    if test_root is None:
        raise RuntimeError("No final/*/test found. Run split_dataset.py first.")
    tf = T.Compose([T.Resize(int(img_size)), T.CenterCrop(int(img_size)), T.ToTensor(),
                    T.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))])
    ds = ImageFolder(str(test_root), transform=tf)
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=4)
    device = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model.to(device)
    y_true = []
    y_pred = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            preds = logits.argmax(dim=1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(yb.numpy().tolist())
    overall_acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=classes, digits=4, output_dict=True)
    return overall_acc, report

def plot_per_class_accuracy(report, out="per_class_accuracy.png"):
    classes = [k for k in report.keys() if k not in ("accuracy","macro avg","weighted avg")]
    accs = [report[c]["precision"] for c in classes]  # precision ~ per-class correctness here
    plt.figure(figsize=(10,5))
    plt.bar(classes, accs)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Precision (per class)")
    plt.title("Per-class precision (test set)")
    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.show()
    print(f"Saved {out}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=Path("train_val_log.csv"), help="CSV with columns epoch,train_loss,val_loss,train_acc,val_acc")
    p.add_argument("--history", type=Path, default=Path("history.npy"), help="Optional history npy/npz")
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT, help="Checkpoint to use for test-set metrics if no history found")
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    # 1) Try CSV
    if args.csv.exists():
        print("Plotting from CSV:", args.csv)
        if plot_from_csv(args.csv, out_prefix="train_val"):
            return

    # 2) Try history np/npz
    if args.history.exists():
        print("Attempting to load history from:", args.history)
        hist = try_load_history_np(args.history)
        if hist:
            # try to adapt common keys
            if isinstance(hist, dict):
                epochs = range(1, len(hist.get("train_loss", [])) + 1)
                plt.figure(); plt.plot(epochs, hist.get("train_loss"), label="train_loss"); plt.plot(epochs, hist.get("val_loss"), label="val_loss"); plt.legend(); plt.savefig("history_loss.png"); plt.show()
                plt.figure(); plt.plot(epochs, hist.get("train_acc"), label="train_acc"); plt.plot(epochs, hist.get("val_acc"), label="val_acc"); plt.legend(); plt.savefig("history_acc.png"); plt.show()
                print("Saved history_loss.png and history_acc.png")
                return

    # 3) Fallback: compute test-set per-class metrics using checkpoint
    if not args.ckpt.exists():
        raise SystemExit(f"Checkpoint not found: {args.ckpt}")
    print("Loading checkpoint for test evaluation:", args.ckpt)
    model, classes, img_size = load_ckpt(args.ckpt)
    acc, report = evaluate_test_set(model, classes, img_size, device=args.device)
    print(f"Overall test accuracy: {acc:.4f}")
    print("\nClassification report:")
    import json
    print(json.dumps(report, indent=2))
    plot_per_class_accuracy(report, out="per_class_accuracy.png")

if __name__ == "__main__":
    main()
