"""Model efficiency benchmark for the Disease-Region-Aware framework.

Benchmarks the three models actually used in the project:
  * ResNet18 baseline classifier (Module 1-2 backbone)
  * U-Net disease-region segmentation model
  * FusedResNet18 disease-region-aware classifier

Reports parameters, MACs/FLOPs and CPU inference latency (batch size 1),
and saves outputs/model_complexity_results.csv.

Usage:
    python scripts/benchmark_model_complexity.py
"""
import csv
import os
import time
import warnings
from pathlib import Path

import torch
from torch import nn
from thop import profile
from torchvision import models

warnings.filterwarnings("ignore")
torch.backends.cudnn.benchmark = True

NUM_CLASSES = 7
INPUT_SIZE = (1, 3, 224, 224)
WARMUP = 20
RUNS = 100

device = torch.device("cpu")
print("Device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

project_dir = Path(__file__).resolve().parent.parent
output_dir = project_dir / "outputs"
os.makedirs(output_dir, exist_ok=True)


# ---------------- Model definitions (must match the training scripts) ----------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.d1 = DoubleConv(3, 32)
        self.d2 = DoubleConv(32, 64)
        self.d3 = DoubleConv(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(128, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.u3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.u2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, 2)
        self.u1 = DoubleConv(64, 32)
        self.final = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        s1 = self.d1(x)
        s2 = self.d2(self.pool(s1))
        s3 = self.d3(self.pool(s2))
        b = self.bottleneck(self.pool(s3))
        x = self.u3(torch.cat([self.up3(b), s3], dim=1))
        x = self.u2(torch.cat([self.up2(x), s2], dim=1))
        x = self.u1(torch.cat([self.up1(x), s1], dim=1))
        return self.final(x)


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
    def __init__(self, num_classes=NUM_CLASSES, local_dim=128):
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


def build_baseline_resnet18():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


# ---------------- Metrics helpers ----------------
def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def compute_macs_flops(model, inputs):
    model.eval()
    with torch.inference_mode():
        macs, _ = profile(model, inputs=inputs, verbose=False)
    return macs, macs * 2  # FLOPs ~ 2 x MACs


def measure_latency(model, inputs, warmup=WARMUP, runs=RUNS):
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(*inputs)
        start = time.perf_counter()
        for _ in range(runs):
            _ = model(*inputs)
        end = time.perf_counter()
    avg = (end - start) / runs
    return avg * 1000, 1.0 / avg


def to_million(x):
    return x / 1e6


def to_giga(x):
    return x / 1e9


def main():
    dummy_img = torch.randn(*INPUT_SIZE)
    dummy_mask = torch.randn(1, 1, 224, 224)

    tasks = [
        ("ResNet18_baseline", build_baseline_resnet18(), (dummy_img,)),
        ("UNet_segmentation", UNet(), (dummy_img,)),
        ("FusedResNet18", FusedResNet18(), (dummy_img, dummy_mask)),
    ]

    results = []
    for name, model, inputs in tasks:
        print("\n" + "=" * 60)
        print(f"Benchmarking: {name}")
        model = model.to(device)

        total_params, trainable = count_params(model)
        macs, flops = compute_macs_flops(model, inputs)
        latency_ms, fps = measure_latency(model, inputs)

        row = {
            "Model": name,
            "TotalParams_M": round(to_million(total_params), 4),
            "TrainableParams_M": round(to_million(trainable), 4),
            "MACs_G": round(to_giga(macs), 4),
            "FLOPs_G": round(to_giga(flops), 4),
            "Latency_ms_bs1": round(latency_ms, 4),
            "FPS_bs1": round(fps, 4),
        }
        results.append(row)
        print(row)

    csv_path = output_dir / "model_complexity_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\nSaved CSV:", csv_path)


if __name__ == "__main__":
    main()
