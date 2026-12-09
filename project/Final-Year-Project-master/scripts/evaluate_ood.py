"""Out-of-Distribution (unknown image) detection evaluation.

Uses the ENERGY SCORE of the fused classifier:
    E(x) = -T * logsumexp(logits(x) / T)
Known (in-distribution) images tend to have LOW energy; unknown images HIGH
energy. We evaluate:

  * AUROC of energy score (known test images vs. supplied OOD images)
  * MSP (max softmax probability) as a comparison baseline
  * FPR@95 (false-positive rate on known images when 95% of OOD images
    are detected)
  * A deployment threshold saved to outputs/ood_threshold.json (the 95th
    percentile of known val-set energy) which the Streamlit app uses to
    flag "Unknown / unsupported image".

Place non-TLID images (e.g. potato leaves, flowers, random objects) in
    data/ood/
The folder is flat; subfolders are allowed and ignored.

Usage:
    python scripts/evaluate_ood.py
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data" / "TLID_split"
ood_dir = project_dir / "data" / "ood"
fused_ckpt = project_dir / "outputs" / "resnet18_fused_best.pth"
output_dir = project_dir / "outputs"
os.makedirs(output_dir, exist_ok=True)

TEMPERATURE = 1.0

img_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


class MaskedImageDataset(Dataset):
    """TLID images with all-zero masks (the fused model needs a mask input;
    for OOD scoring the global stream is what matters)."""

    def __init__(self, root):
        self.files = []
        for sub in sorted(root.iterdir()):
            if sub.is_dir():
                for f in sorted(sub.iterdir()):
                    if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
                        self.files.append(str(f))
            elif sub.suffix.lower() in (".jpg", ".jpeg", ".png"):
                self.files.append(str(sub))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = img_tf(Image.open(self.files[idx]).convert("RGB"))
        return img, torch.zeros(1, 224, 224)


# Rebuild the model exactly as in train_resnet18_fused.py.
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
        x = torch.cat([mask, img * mask], dim=1)
        return self.net(x).flatten(1)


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
        global_feat = self.backbone(img).flatten(1)
        local_feat = self.region(mask, img)
        return self.classifier(torch.cat([global_feat, local_feat], dim=1))


def collect_logits(model, loader):
    logits_all, msp_all = [], []
    model.eval()
    with torch.no_grad():
        for imgs, masks in loader:
            logits = model(imgs.to(device), masks.to(device))
            logits_all.append(logits.cpu().numpy())
            msp_all.append(torch.softmax(logits, dim=1).max(1).values.cpu().numpy())
    return np.concatenate(logits_all), np.concatenate(msp_all)


def energy_score(logits, T=TEMPERATURE):
    scaled = torch.from_numpy(logits) / T
    return -T * torch.logsumexp(scaled, dim=1).numpy()


num_classes = len([p.name for p in (data_dir / "train").iterdir() if p.is_dir()])
model = FusedResNet18(num_classes=num_classes)
model.load_state_dict(torch.load(fused_ckpt, map_location=device))
model = model.to(device)

# --- 1. Known data: val set for threshold calibration, test set for metrics ---
val_ds = MaskedImageDataset(data_dir / "val")
test_ds = MaskedImageDataset(data_dir / "test")
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

val_logits, _ = collect_logits(model, val_loader)
test_logits, test_msp = collect_logits(model, test_loader)
test_energy = energy_score(test_logits)

# Deployment threshold: 95th percentile of known val energy.
val_energy = energy_score(val_logits)
threshold = float(np.percentile(val_energy, 95))
print(f"OOD energy threshold (95th pct of known val energy): {threshold:.4f}")

# --- 2. OOD data evaluation (only if data/ood exists) ---
has_ood = ood_dir.exists() and any(ood_dir.iterdir())
if has_ood:
    ood_ds = MaskedImageDataset(ood_dir)
    ood_loader = DataLoader(ood_ds, batch_size=32, shuffle=False, num_workers=0)
    ood_logits, _ = collect_logits(model, ood_loader)
    ood_energy = energy_score(ood_logits)

    # Label 1 = OOD. Higher energy = more likely unknown.
    y_true = np.concatenate([np.zeros_like(test_energy), np.ones_like(ood_energy)])
    y_score = np.concatenate([test_energy, ood_energy])
    auroc = roc_auc_score(y_true, y_score)

    msp_score = np.concatenate([test_msp, 1 - torch.softmax(torch.from_numpy(ood_logits), 1).max(1).values.numpy()])
    auroc_msp = roc_auc_score(y_true, msp_score)

    # FPR@95: threshold at the 5th percentile of OOD energy (95% detection),
    # then measure false-positive rate on known test images.
    t95 = np.percentile(ood_energy, 5)
    fpr95 = float((test_energy >= t95).mean())

    print("\n=== OOD Detection Results ===")
    print(f"Known test images : {len(test_energy)}  (energy mean {test_energy.mean():.3f})")
    print(f"OOD images        : {len(ood_energy)}  (energy mean {ood_energy.mean():.3f})")
    print(f"Energy  AUROC     : {auroc:.4f}")
    print(f"MSP baseline AUROC: {auroc_msp:.4f}")
    print(f"FPR@95            : {fpr95:.4f}")
else:
    print("\nNo OOD images found. Put unrelated images (potato leaves, flowers,")
    print("random photos...) into data/ood/ and re-run to get AUROC / FPR@95.")

with open(output_dir / "ood_threshold.json", "w") as f:
    json.dump({"threshold": threshold, "temperature": TEMPERATURE}, f, indent=2)
print(f"\nSaved deployment threshold to {output_dir / 'ood_threshold.json'}")
