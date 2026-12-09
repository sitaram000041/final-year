"""Out-of-Distribution (unknown image) detection evaluation.

Compares four standard OOD scores on the fused classifier's 512-d global
features / logits:

  1. Energy score        E(x) = -T * logsumexp(logits/T)      (higher = unknown)
  2. MSP                 1 - max softmax probability          (higher = unknown)
  3. Mahalanobis         min distance to class means in feature space
  4. KNN                 mean distance to k nearest train features

The best method (by AUROC) is saved as the deployment method in
outputs/ood_threshold.json, with its feature statistics in
outputs/ood_stats.pt (used by app.py).

Place non-TLID images in data/ood/ (subfolders allowed).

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
KNN_K = 10
COV_EPS = 1e-3

img_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


class ImageList(Dataset):
    """Images from a flat list of paths (zero mask: OOD scores use the global
    feature stream only, which does not depend on the mask)."""

    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = img_tf(Image.open(self.files[idx]).convert("RGB"))
        return img, torch.zeros(1, 224, 224)


# ---------------- Model (must match train_resnet18_fused.py) ----------------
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


# ---------------- Data helpers ----------------
def split_files(split_root):
    """Return (files, labels) for a class-folder split (train/val/test)."""
    files, labels = [], []
    class_dirs = sorted([d for d in split_root.iterdir() if d.is_dir()])
    for label, cls_dir in enumerate(class_dirs):
        for f in sorted(cls_dir.iterdir()):
            if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                files.append(str(f))
                labels.append(label)
    return files, labels


def flat_files(root):
    """All image files under a folder (subfolders allowed)."""
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    return [str(f) for f in sorted(root.rglob("*"))
            if f.is_file() and f.suffix.lower() in exts]


@torch.no_grad()
def extract_features(model, files, batch=128):
    loader = DataLoader(ImageList(files), batch_size=batch, shuffle=False, num_workers=0)
    feats = []
    model.eval()
    for imgs, _masks in loader:
        feats.append(model.backbone(imgs.to(device)).flatten(1).cpu())
    return torch.cat(feats)


@torch.no_grad()
def extract_logits(model, files, batch=128):
    loader = DataLoader(ImageList(files), batch_size=batch, shuffle=False, num_workers=0)
    out = []
    model.eval()
    for imgs, masks in loader:
        out.append(model(imgs.to(device), masks.to(device)).cpu())
    return torch.cat(out)


# ---------------- OOD scores ----------------
def energy_scores(logits, T=TEMPERATURE):
    return (-T * torch.logsumexp(logits / T, dim=1)).numpy()


def msp_scores(logits):
    return (1.0 - torch.softmax(logits, dim=1).max(1).values).numpy()


def fit_gaussian(train_feats, train_labels, num_classes):
    means = torch.zeros(num_classes, train_feats.size(1))
    for c in range(num_classes):
        mask = train_labels == c
        if mask.any():
            means[c] = train_feats[mask].mean(0)
    centered = train_feats - means[train_labels]
    cov = centered.T @ centered / len(train_feats)
    cov += COV_EPS * torch.eye(cov.size(0))
    precision = torch.linalg.inv(cov)
    return means, precision


def mahalanobis_scores(feats, means, precision):
    d = feats.unsqueeze(1) - means.unsqueeze(0)          # (N, C, D)
    m = torch.einsum("ncd,de->nce", d, precision)        # (N, C, D)
    return (m * d).sum(-1).min(1).values.numpy()


def knn_scores(query, ref, k=KNN_K, chunk=256):
    q = torch.nn.functional.normalize(query, dim=1)
    r = torch.nn.functional.normalize(ref, dim=1)
    out = []
    for i in range(0, len(q), chunk):
        sim = q[i:i + chunk] @ r.T          # cosine similarity
        dist = 1.0 - sim
        out.append(dist.topk(k, dim=1, largest=False).values.mean(1))
    return torch.cat(out).numpy()


# ---------------- Main ----------------
classes = sorted([d.name for d in (data_dir / "train").iterdir() if d.is_dir()])
num_classes = len(classes)
model = FusedResNet18(num_classes=num_classes)
model.load_state_dict(torch.load(fused_ckpt, map_location=device))
model = model.to(device).eval()

print("Classes:", classes)
print("Extracting train features (this takes ~1-2 min)...")
train_files, train_labels = split_files(data_dir / "train")
train_feats = extract_features(model, train_files)
train_labels = torch.tensor(train_labels)
print("Train features:", tuple(train_feats.shape))

means, precision = fit_gaussian(train_feats, train_labels, num_classes)

print("Extracting val/test features...")
val_files, _ = split_files(data_dir / "val")
test_files, _ = split_files(data_dir / "test")
val_feats = extract_features(model, val_files)
test_feats = extract_features(model, test_files)
val_logits = extract_logits(model, val_files)
test_logits = extract_logits(model, test_files)

if not ood_dir.exists() or not any(ood_dir.iterdir()):
    raise SystemExit("No OOD images found in data/ood/ - add some and re-run.")
ood_files = flat_files(ood_dir)
ood_feats = extract_features(model, ood_files)
ood_logits = extract_logits(model, ood_files)
print(f"OOD images: {len(ood_files)}")

# Compute all scores (higher = more likely unknown).
val_scores = {
    "energy": energy_scores(val_logits),
    "msp": msp_scores(val_logits),
    "mahalanobis": mahalanobis_scores(val_feats, means, precision),
    "knn": knn_scores(val_feats, train_feats),
}
test_scores = {
    "energy": energy_scores(test_logits),
    "msp": msp_scores(test_logits),
    "mahalanobis": mahalanobis_scores(test_feats, means, precision),
    "knn": knn_scores(test_feats, train_feats),
}
ood_scores = {
    "energy": energy_scores(ood_logits),
    "msp": msp_scores(ood_logits),
    "mahalanobis": mahalanobis_scores(ood_feats, means, precision),
    "knn": knn_scores(ood_feats, train_feats),
}

y_true = np.concatenate([np.zeros(len(test_files)), np.ones(len(ood_files))])
print("\n=== OOD Detection Results ===")
print(f"{'Method':<14}{'AUROC':>8}{'FPR@95':>9}{'Threshold(val p95)':>20}")
results = {}
for name in ["energy", "msp", "mahalanobis", "knn"]:
    auroc = roc_auc_score(y_true, np.concatenate([test_scores[name], ood_scores[name]]))
    t95 = np.percentile(ood_scores[name], 5)      # 95% of OOD detected
    fpr95 = float((test_scores[name] >= t95).mean())
    thr = float(np.percentile(val_scores[name], 95))
    results[name] = {"auroc": float(auroc), "fpr95": fpr95, "threshold": thr}
    print(f"{name:<14}{auroc:>8.4f}{fpr95:>9.4f}{thr:>20.4f}")

best = max(results, key=lambda k: results[k]["auroc"])
print(f"\nBest method: {best.upper()} (AUROC {results[best]['auroc']:.4f})")

torch.save({
    "class_means": means,
    "precision": precision,
    "train_feats": train_feats,
    "train_labels": train_labels,
    "knn_k": KNN_K,
}, output_dir / "ood_stats.pt")

with open(output_dir / "ood_threshold.json", "w") as f:
    json.dump({
        "method": best,
        "threshold": results[best]["threshold"],
        "temperature": TEMPERATURE,
        "auroc": results[best]["auroc"],
        "fpr95": results[best]["fpr95"],
        "all_methods": results,
    }, f, indent=2)

print(f"Saved {output_dir / 'ood_stats.pt'}")
print(f"Saved {output_dir / 'ood_threshold.json'}")
