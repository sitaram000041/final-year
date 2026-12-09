"""Disease-Region-Aware classifier: ResNet18 global features + disease-region
local features, fused for classification (Module 3 of the proposed system).

Two feature streams:
  * Global  : ResNet18 on the full leaf image (shape, colour, texture, overall look).
  * Local   : a small region encoder on the segmented disease region
              (mask + mask-emphasised image) capturing spot/lesion appearance.

Both are concatenated (fusion) and passed to the classifier head.

Run AFTER train_resnet18_formal_server.py and generate_pseudo_masks.py.
Optionally AFTER train_unet_pseudo.py (region encoder is trained on pseudo-masks
either way; U-Net provides masks at inference time in the app).

Usage:
    python scripts/train_resnet18_fused.py
"""
import copy
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data" / "TLID_split"
mask_root = project_dir / "outputs" / "pseudo_masks"
baseline_ckpt = project_dir / "outputs" / "resnet18_best_server.pth"
output_dir = project_dir / "outputs"
os.makedirs(output_dir, exist_ok=True)

img_tf_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])
img_tf_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])
mask_tf = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.NEAREST),
    transforms.ToTensor(),
])


class FusedDataset(Dataset):
    """Returns (image, disease-region mask, class label).

    Falls back to an all-zero mask when a pseudo-mask is missing, so training
    still runs (the local branch simply receives an empty region).
    """

    def __init__(self, split, img_tf):
        self.img_tf = img_tf
        self.mask_tf = mask_tf
        self.samples = []
        split_dir = data_dir / split
        class_names = sorted(p.name for p in split_dir.iterdir() if p.is_dir())
        self.classes = class_names
        for class_idx, class_name in enumerate(class_names):
            for img_path in sorted((split_dir / class_name).iterdir()):
                if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                mask_path = (mask_root / split / class_name /
                             (img_path.stem + ".png"))
                self.samples.append((str(img_path),
                                     str(mask_path) if mask_path.exists() else None,
                                     class_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path, label = self.samples[idx]
        img = self.img_tf(Image.open(img_path).convert("RGB"))
        if mask_path is not None:
            mask = self.mask_tf(Image.open(mask_path).convert("L"))
        else:
            mask = torch.zeros(1, 224, 224)
        return img, mask, label


class RegionEncoder(nn.Module):
    """Encodes (mask, mask-emphasised image) into a 128-d local feature vector."""

    def __init__(self, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 16, 3, stride=2, padding=1),   # 224 -> 112
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),  # 112 -> 56
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # 56 -> 28
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), # 28 -> 14
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, mask, img):
        x = torch.cat([mask, img * mask], dim=1)  # (B, 4, 224, 224)
        return self.net(x).flatten(1)


class FusedResNet18(nn.Module):
    def __init__(self, num_classes, local_dim=128):
        super().__init__()
        backbone = models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])  # (B,512,1,1)
        self.region = RegionEncoder(local_dim)
        self.classifier = nn.Sequential(
            nn.Linear(512 + local_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, img, mask):
        global_feat = self.backbone(img).flatten(1)
        local_feat = self.region(mask, img)
        fused = torch.cat([global_feat, local_feat], dim=1)
        return self.classifier(fused)


def init_backbone_from_baseline(model, ckpt_path):
    """Copy baseline ResNet18 weights into the fused model's backbone branch."""
    if not ckpt_path.exists():
        print("Baseline checkpoint not found, training backbone from scratch.")
        return
    baseline = models.resnet18(weights=None)
    baseline.load_state_dict(torch.load(ckpt_path, map_location=device))
    base_sd = baseline.state_dict()

    child_idx = {"conv1": "0", "bn1": "1", "layer1": "4", "layer2": "5",
                 "layer3": "6", "layer4": "7"}
    new_sd = {}
    for name, param in base_sd.items():
        if name.startswith("fc."):
            continue
        prefix, rest = name.split(".", 1)
        if prefix in child_idx:
            new_sd[f"backbone.{child_idx[prefix]}.{rest}"] = param
    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    print(f"Loaded {len(new_sd)} baseline weights into the fused backbone "
          f"({len(missing)} new, {len(unexpected)} unused).")


train_ds = FusedDataset("train", img_tf_train)
val_ds = FusedDataset("val", img_tf_test)
test_ds = FusedDataset("test", img_tf_test)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

num_classes = len(train_ds.classes)
class_names = train_ds.classes
print("Classes:", class_names)
print("Train:", len(train_ds), "| Val:", len(val_ds), "| Test:", len(test_ds))

model = FusedResNet18(num_classes=num_classes).to(device)
init_backbone_from_baseline(model, baseline_ckpt)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

epochs = 20
best_f1 = 0.0
best_wts = copy.deepcopy(model.state_dict())
patience, counter = 5, 0

for epoch in range(epochs):
    print(f"\nEpoch {epoch + 1}/{epochs}")
    for phase, loader in [("train", train_loader), ("val", val_loader)]:
        model.train() if phase == "train" else model.eval()
        running_loss = 0.0
        all_preds, all_labels = [], []

        for imgs, masks, labels in loader:
            imgs, masks, labels = (imgs.to(device), masks.to(device),
                                   labels.to(device))
            optimizer.zero_grad()
            with torch.set_grad_enabled(phase == "train"):
                outputs = model(imgs, masks)
                loss = criterion(outputs, labels)
                preds = outputs.argmax(1)
                if phase == "train":
                    loss.backward()
                    optimizer.step()
            running_loss += loss.item() * imgs.size(0)
            all_preds.extend(preds.detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())

        epoch_loss = running_loss / len(loader.dataset)
        epoch_acc = accuracy_score(all_labels, all_preds)
        epoch_f1 = f1_score(all_labels, all_preds, average="macro")
        print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} F1: {epoch_f1:.4f}")

        if phase == "val":
            if epoch_f1 > best_f1:
                best_f1 = epoch_f1
                best_wts = copy.deepcopy(model.state_dict())
                counter = 0
            else:
                counter += 1

    if counter >= patience:
        print("Early stopping triggered.")
        break

model.load_state_dict(best_wts)
torch.save(model.state_dict(), output_dir / "resnet18_fused_best.pth")
print("\nBest val Macro-F1:", best_f1)

# --- Test evaluation ---
model.eval()
all_preds, all_labels, all_logits = [], [], []
with torch.no_grad():
    for imgs, masks, labels in test_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        logits = model(imgs, masks)
        preds = logits.argmax(1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())
        all_logits.append(logits.cpu().numpy())

test_acc = accuracy_score(all_labels, all_preds)
test_f1 = f1_score(all_labels, all_preds, average="macro")
print("\n=== Test Results (Disease-Region-Aware Fused Model) ===")
print("Test Accuracy:", test_acc)
print("Test Macro-F1:", test_f1)
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))
print("Confusion Matrix:")
print(confusion_matrix(all_labels, all_preds))
