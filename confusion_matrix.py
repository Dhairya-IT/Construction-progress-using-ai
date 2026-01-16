import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# -----------------------------------------------------------
# Dataset class (same as training)
# -----------------------------------------------------------
class ImageFolderDataset(Dataset):
    def __init__(self, root, classes, transform=None):
        self.root = Path(root)
        self.classes = classes
        self.transform = transform
        self.samples = []
        self.class_to_idx = {c: i for i, c in enumerate(classes)}

        for c in classes:
            class_dir = self.root / c
            if not class_dir.exists():
                continue
            for im in class_dir.glob("*.*"):
                if im.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
                    self.samples.append((im, self.class_to_idx[c]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        im_path, label = self.samples[idx]
        img = Image.open(im_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        return img, label

# -----------------------------------------------------------
# Model Loader
# -----------------------------------------------------------
def load_model(model_path, device):
    checkpoint = torch.load(model_path, map_location=device)

    arch = checkpoint['arch']
    classes = checkpoint['classes']
    num_classes = len(classes)

    # Build model
    from torchvision import models
    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(pretrained=False)
        in_feats = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_feats, num_classes)
    elif arch == "resnet18":
        model = models.resnet18(pretrained=False)
        in_feats = model.fc.in_features
        model.fc = nn.Linear(in_feats, num_classes)
    elif arch == "resnet50":
        model = models.resnet50(pretrained=False)
        in_feats = model.fc.in_features
        model.fc = nn.Linear(in_feats, num_classes)
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    return model, classes, checkpoint['img_size']

# -----------------------------------------------------------
# MAIN
# -----------------------------------------------------------
if __name__ == "__main__":

    MODEL_PATH = "trained_models/classifier_efficientnet_b0_1763712274.pth"
    DATA_DIR = "final/all_phases_dataset/test"   # Test folder

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model
    model, classes, img_size = load_model(MODEL_PATH, device)

    # Transform
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485,0.456,0.406),
                             std=(0.229,0.224,0.225))
    ])

    # Dataset + Loader
    dataset = ImageFolderDataset(DATA_DIR, classes, transform)
    loader = DataLoader(dataset, batch_size=16, shuffle=False)

    y_true = []
    y_pred = []

    # -----------------------------------------------------------
    # Predict all images
    # -----------------------------------------------------------
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = outputs.argmax(1).cpu().numpy()

            y_true.extend(labels.numpy())
            y_pred.extend(preds)

    # -----------------------------------------------------------
    # Confusion Matrix
    # -----------------------------------------------------------
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)

    plt.figure(figsize=(10, 8))
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix")
    plt.savefig("confusion_matrix.png", dpi=300)
    plt.show()

    # -----------------------------------------------------------
    # Overall Accuracy
    # -----------------------------------------------------------
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    overall_accuracy = (y_true == y_pred).mean() * 100
    print("\n===============================")
    print(f" OVERALL ACCURACY: {overall_accuracy:.2f}%")
    print("===============================\n")

    # -----------------------------------------------------------
    # Class-wise Accuracy
    # -----------------------------------------------------------
    print("Class-wise Accuracy:")
    for i, cls in enumerate(classes):
        idx = np.where(y_true == i)[0]
        cls_acc = (y_pred[idx] == i).mean() * 100
        print(f"  {cls:25s}: {cls_acc:.2f}%")
