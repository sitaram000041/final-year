"""Ablation study: does disease-region information actually improve accuracy?

Three controlled conditions (identical architecture settings, same seed):

  region_only : classifier sees ONLY the segmented region (no global branch)
  fused_zero  : full fused model, but the mask is all zeros  (CONTROL)
  fused_real  : full fused model with the real pseudo-masks   (PROPOSED)

The decisive comparison is fused_zero vs fused_real: the only difference
is the mask content. If fused_real > fused_zero, the disease-region
information is what improves accuracy - not the extra parameters.

Usage:
    python scripts/ablation_fusion.py --mode fused_zero --seed 42
"""
import argparse
import copy
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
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
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
img_tf_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
mask_tf = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.NEAREST),
    transforms.ToTensor(),
])


class FusedDataset(Dataset):
    """(image, mask, label). mask_mode='zero' replaces masks with zeros."""

    def __init__(self, split, img_tf, mask_mode):
        self.img_tf = img_tf
        self.mask_mode = mask_mode
        self.samples = []
        split_dir = data_dir / split
        self.classes = sorted(p.name for p in split_dir.iterdir() if p.is_dir())
        for class_idx, class_name in enumerate(self.classes):
            for img_path in sorted((split_dir / class_name).iterdir()):
                if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                mask_path = mask_root / split / class_name / (img_path.stem + ".png")
                self.samples.append((str(img_path), str(mask_path), class_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path, label = self.samples[idx]
        img = self.img_tf(Image.open(img_path).convert("RGB"))
        if self.mask_mode == "zero" or not Path(mask_path).exists():
            mask = torch.zeros(1, 224, 224)
        else:
            mask = mask_tf(Image.open(mask_path).convert("L"))
        return img, mask, label


class RegionEncoder(nn.Module):
    def __init__(self, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, mask, img):
        return self.net(torch.cat([mask, img * mask], dim=1)).flatten(1)


class FusedResNet18(nn.Module):
    def __init__(self, num_classes, local_dim=128):
        super().__init__()
        backbone = models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.region = RegionEncoder(local_dim)
        self.classifier = nn.Sequential(
            nn.Linear(512 + local_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, img, mask):
        g = self.backbone(img).flatten(1)
        l = self.region(mask, img)
        return self.classifier(torch.cat([g, l], dim=1))


class RegionOnly(nn.Module):
    """Segmentation-alone control: classify using ONLY the segmented region."""

    def __init__(self, num_classes, local_dim=128):
        super().__init__()
        self.region = RegionEncoder(local_dim)
        self.classifier = nn.Sequential(
            nn.Linear(local_dim, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(128, num_classes),
        )

    def forward(self, img, mask):
        return self.classifier(self.region(mask, img))


def init_backbone_from_baseline(model, ckpt_path):
    if not hasattr(model, "backbone"):
        return
    if not ckpt_path.exists():
        print("Baseline checkpoint not found, training from scratch.")
        return
    base_sd = torch.load(ckpt_path, map_location=device)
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
    print(f"Loaded {len(new_sd)} baseline weights "
          f"({len(missing)} new, {len(unexpected)} unused).")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["region_only", "fused_zero", "fused_real"],
                        required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    mask_mode = "zero" if args.mode in ("fused_zero", "region_only") else "real"

    train_ds = FusedDataset("train", img_tf_train, mask_mode)
    val_ds = FusedDataset("val", img_tf_test, mask_mode)
    test_ds = FusedDataset("test", img_tf_test, mask_mode)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=2)

    num_classes = len(train_ds.classes)
    print(f"Mode: {args.mode} | seed: {args.seed} | mask: {mask_mode}")
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    if args.mode == "region_only":
        model = RegionOnly(num_classes).to(device)
    else:
        model = FusedResNet18(num_classes).to(device)
        init_backbone_from_baseline(model, baseline_ckpt)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    best_f1, best_wts, counter = 0.0, copy.deepcopy(model.state_dict()), 0
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        for phase, loader in [("train", train_loader), ("val", val_loader)]:
            model.train() if phase == "train" else model.eval()
            running_loss, preds_all, labels_all = 0.0, [], []
            for imgs, masks, labels in loader:
                imgs, masks, labels = imgs.to(device), masks.to(device), labels.to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(imgs, masks)
                    loss = criterion(outputs, labels)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                running_loss += loss.item() * imgs.size(0)
                preds_all.extend(outputs.argmax(1).detach().cpu().numpy())
                labels_all.extend(labels.cpu().numpy())

            epoch_loss = running_loss / len(loader.dataset)
            acc = accuracy_score(labels_all, preds_all)
            f1 = f1_score(labels_all, preds_all, average="macro")
            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {acc:.4f} F1: {f1:.4f}")
            if phase == "val":
                if f1 > best_f1:
                    best_f1, best_wts, counter = f1, copy.deepcopy(model.state_dict()), 0
                else:
                    counter += 1
        if counter >= 5:
            print("Early stopping triggered.")
            break

    model.load_state_dict(best_wts)
    model.eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for imgs, masks, labels in test_loader:
            outputs = model(imgs.to(device), masks.to(device))
            preds_all.extend(outputs.argmax(1).cpu().numpy())
            labels_all.extend(labels.numpy())

    test_acc = accuracy_score(labels_all, preds_all)
    test_f1 = f1_score(labels_all, preds_all, average="macro")
    print(f"\n=== {args.mode} | seed {args.seed} ===")
    print(f"Best val Macro-F1: {best_f1:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Macro-F1: {test_f1:.4f}")

    results_path = output_dir / "ablation_results.json"
    results = []
    if results_path.exists():
        results = json.loads(results_path.read_text())
    results = [r for r in results
               if not (r["mode"] == args.mode and r["seed"] == args.seed)]
    results.append({
        "mode": args.mode,
        "seed": args.seed,
        "best_val_f1": round(float(best_f1), 4),
        "test_acc": round(float(test_acc), 4),
        "test_f1": round(float(test_f1), 4),
    })
    results_path.write_text(json.dumps(results, indent=2))
    print(f"Saved to {results_path}")


if __name__ == "__main__":
    main()
