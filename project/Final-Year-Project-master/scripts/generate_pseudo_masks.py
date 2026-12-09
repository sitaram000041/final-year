"""Generate Grad-CAM pseudo-masks from the trained ResNet18 TLID classifier.

TLID provides only image-level class labels, so we create weakly-supervised
pixel-level disease-region annotations by extracting Grad-CAM heatmaps from the
last convolutional block of the trained ResNet18. The resulting masks are used
to (1) train the U-Net segmentation model and (2) train the region-aware
feature-fusion classifier.

Run AFTER train_resnet18_formal_server.py has produced outputs/resnet18_best_server.pth.

Usage:
    python scripts/generate_pseudo_masks.py
"""
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

project_dir = Path(__file__).resolve().parent.parent
data_dir = project_dir / "data" / "TLID_split"
ckpt_path = project_dir / "outputs" / "resnet18_best_server.pth"
out_root = project_dir / "outputs" / "pseudo_masks"

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

# Read class names from the training folder (no transforms needed for this).
classes = datasets.ImageFolder(str(data_dir / "train")).classes
num_classes = len(classes)
print("Classes:", classes)

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, num_classes)
model.load_state_dict(torch.load(ckpt_path, map_location=device))
model = model.to(device).eval()

# Hooks on the last convolutional block (layer4[-1]) for Grad-CAM.
acts, grads = {}, {}


def fwd_hook(_m, _i, output):
    acts["a"] = output.detach()


def bwd_hook(_m, _i, grad_output):
    grads["g"] = grad_output[0].detach()


model.layer4[-1].register_forward_hook(fwd_hook)
model.layer4[-1].register_full_backward_hook(bwd_hook)

total_saved = 0
for split in ["train", "val", "test"]:
    split_dir = data_dir / split
    if not split_dir.exists():
        continue

    ds = datasets.ImageFolder(str(split_dir), transform=tf)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

    idx = 0
    for inputs, _labels in loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)

        model.zero_grad()
        outputs.gather(1, preds.view(-1, 1)).sum().backward()

        act, grad = acts["a"], grads["g"]
        cam = torch.relu((grad * act).sum(dim=1))
        cam = torch.nn.functional.interpolate(
            cam.unsqueeze(1), size=(224, 224),
            mode="bilinear", align_corners=False,
        ).squeeze(1)
        flat = cam.flatten(1)
        flat = flat / (flat.max(dim=1, keepdim=True).values + 1e-8)
        cam = flat.view_as(cam).cpu().numpy()

        for b in range(inputs.size(0)):
            path, label_idx = ds.samples[idx]
            class_name = classes[label_idx]
            mask_dir = out_root / split / class_name
            mask_dir.mkdir(parents=True, exist_ok=True)
            mask_img = Image.fromarray(
                (cam[b] * 255).astype(np.uint8), mode="L")
            mask_img.save(mask_dir / (Path(path).stem + ".png"))
            idx += 1
            total_saved += 1

print(f"Saved {total_saved} pseudo-masks to {out_root}")
