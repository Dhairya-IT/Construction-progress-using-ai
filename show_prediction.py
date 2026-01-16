#!/usr/bin/env python3
"""
show_prediction.py

Loads the checkpoint produced by the provided train_classifier.py (the script
we used to train your model). That training script saves a dict with keys:
  - 'model_state_dict'  (state dict)
  - 'classes'           (list of class names)
  - 'img_size'          (int)
  - 'arch'              (string, optional)

This script:
 - finds the latest checkpoint in trained_models/ (or uses --ckpt)
 - builds the matching stub model for the known arch when possible (EfficientNet/ResNet/MobileNet),
   otherwise falls back to ResNet18
 - loads classes from the checkpoint
 - samples N random images from the folder you supply
 - resizes to checkpoint img_size (or 640 fallback)
 - runs inference and displays a grid with predicted class + confidence
 - prints full class probabilities for each image

Usage:
    # pick 10 random images from preprocess_output using latest checkpoint
    source venv/bin/activate
    python3 show_prediction.py --images_dir preprocess_output --num 10 --device cpu

    # specify checkpoint and use GPU
    python3 show_prediction.py --images_dir preprocess_output --num 10 --ckpt trained_models/classifier_efficientnet_b0_1612345678.pth --device cuda
"""
from pathlib import Path
import random
import argparse
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torchvision.transforms as T

# ---------------------------
# Helper: build stubs for common architectures
# ---------------------------
def build_model_stub(arch_name: str, num_classes: int):
    from torchvision import models
    arch = (arch_name or "").lower()
    if "efficientnet" in arch:
        m = models.efficientnet_b0(pretrained=False)
        # adjust classifier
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
    if "resnet18" in arch:
        m = models.resnet18(pretrained=False)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if "mobilenet" in arch:
        m = models.mobilenet_v3_small(pretrained=False)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
        return m
    # fallback
    m = models.resnet18(pretrained=False)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m

# ---------------------------
# Load the training-checkpoint format saved by train_classifier.py
# (expects keys: model_state_dict, classes, img_size, arch)
# ---------------------------
def load_trained_checkpoint(path: Path):
    ckpt = torch.load(path, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise RuntimeError(f"Checkpoint {path} is not a dict saved by train_classifier.py")

    # required keys
    state = ckpt.get("model_state_dict")
    classes = ckpt.get("classes")
    img_size = ckpt.get("img_size", 640)
    arch = ckpt.get("arch", None)

    if state is None or classes is None:
        raise RuntimeError(f"Checkpoint {path} missing required keys. Expected 'model_state_dict' and 'classes'.")

    num_classes = len(classes)
    # build stub model for known arch, else fallback to resnet18
    model = build_model_stub(arch or "", num_classes)
    # load state (use strict=False to be tolerant)
    try:
        model.load_state_dict(state, strict=False)
    except Exception:
        # try strict=True if strict=False failed earlier (or vice versa)
        model.load_state_dict(state)
    model.eval()
    return model, classes, int(img_size)

# ---------------------------
# Prepare transform
# ---------------------------
def prepare_transform(img_size):
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))
    ])

# ---------------------------
# Batch prediction helper
# ---------------------------
def predict_batch(model, device, pil_images, transform, batch_size=8):
    model.to(device)
    model.eval()
    results = []
    with torch.no_grad():
        for i in range(0, len(pil_images), batch_size):
            batch_imgs = pil_images[i:i+batch_size]
            tensors = [transform(img).unsqueeze(0) for img in batch_imgs]
            batch = torch.cat(tensors, dim=0).to(device)
            logits = model(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            for p in probs:
                top_idx = int(p.argmax())
                top_conf = float(p[top_idx])
                results.append((top_idx, top_conf, p))
    return results

# ---------------------------
# Main
# ---------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images_dir", required=True, help="Folder to sample images from")
    p.add_argument("--ckpt", default=None, help="Path to checkpoint (.pth). If omitted, latest in trained_models/ is used")
    p.add_argument("--num", type=int, default=10, help="Number of random images to pick")
    p.add_argument("--device", default="cpu", help="cpu or cuda")
    p.add_argument("--img_size", type=int, default=None, help="Override image size (pixels). If omitted uses ckpt img_size or 640")
    p.add_argument("--batch", type=int, default=8, help="inference batch size")
    p.add_argument("--seed", type=int, default=42, help="random seed")
    args = p.parse_args()

    random.seed(args.seed)

    images_dir = Path(args.images_dir)
    if not images_dir.exists():
        raise SystemExit(f"Images folder not found: {images_dir}")

    all_images = [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in (".jpg",".jpeg",".png",".bmp",".webp")]
    if not all_images:
        raise SystemExit(f"No images found in {images_dir}")

    if args.num > len(all_images):
        selected = all_images
    else:
        selected = random.sample(all_images, args.num)

    # checkpoint selection
    ckpt_path = None
    if args.ckpt:
        ckpt_path = Path(args.ckpt)
        if not ckpt_path.exists():
            raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    else:
        cands = sorted(Path("trained_models").glob("*.pth"), key=lambda x: x.stat().st_mtime)
        if not cands:
            raise SystemExit("No checkpoint found in trained_models/ and none provided via --ckpt")
        ckpt_path = cands[-1]

    print("Loading checkpoint:", ckpt_path)
    model, classes, ckpt_img_size = load_trained_checkpoint(ckpt_path)

    # final classes and image size
    img_size = args.img_size or ckpt_img_size or 640
    print("Using image size:", img_size)
    print("Classes:", classes)

    transform = prepare_transform(img_size)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    # load PIL images
    pil_images = [Image.open(p).convert("RGB") for p in selected]
    results = predict_batch(model, device, pil_images, transform, batch_size=args.batch)

    # display
    num = len(selected)
    cols = min(5, num)
    rows = (num + cols - 1) // cols
    plt.figure(figsize=(cols*3, rows*3))
    for i, (path, (top_idx, top_conf, prob_arr)) in enumerate(zip(selected, results)):
        plt.subplot(rows, cols, i+1)
        im = Image.open(path).convert("RGB")
        plt.imshow(im)
        cls_name = classes[top_idx] if top_idx < len(classes) else str(top_idx)
        plt.title(f"{cls_name}\n{top_conf*100:.1f}%")
        plt.axis("off")
    plt.tight_layout()
    plt.show()

    # print detailed probabilities
    print("\nDetailed probabilities:")
    for path, (_, _, prob_arr) in zip(selected, results):
        print(f"\n{path.name}:")
        sorted_idx = np.argsort(-prob_arr)
        for idx in sorted_idx:
            cname = classes[idx] if idx < len(classes) else str(idx)
            print(f"  {cname:40s} {prob_arr[idx]*100:6.2f}%")

if __name__ == "__main__":
    import argparse
    main()

