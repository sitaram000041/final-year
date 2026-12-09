"""Streamlit demo: Disease-Region-Aware Tomato Leaf Disease Recognition
with Unknown Image Detection.

Run:
    streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"

CLASSES = ["0-Healthy", "1-Miner", "2-BacterialSpot", "3-PowderyMildew",
           "4-PowderyMildew_Miner", "5-BacterialSpot_Miner", "6-WhiteFly"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


# ----------------------------- Models -----------------------------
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
    def __init__(self, num_classes=7, local_dim=128):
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


@st.cache_resource
def load_models():
    unet = UNet().to(device)
    unet.load_state_dict(torch.load(OUTPUT_DIR / "unet_pseudo_best.pth",
                                    map_location=device))
    unet.eval()

    fused = FusedResNet18(num_classes=len(CLASSES)).to(device)
    fused.load_state_dict(torch.load(OUTPUT_DIR / "resnet18_fused_best.pth",
                                     map_location=device))
    fused.eval()

    ood_config = {"method": "energy", "threshold": -10.0, "temperature": 1.0}
    tpath = OUTPUT_DIR / "ood_threshold.json"
    if tpath.exists():
        ood_config.update(json.loads(tpath.read_text()))

    ood_stats = None
    spath = OUTPUT_DIR / "ood_stats.pt"
    if spath.exists():
        ood_stats = torch.load(spath, map_location="cpu")
    return unet, fused, ood_config, ood_stats


def ood_score(fused, x, logits, config, stats):
    """Return an OOD score where higher = more likely unknown."""
    method = config.get("method", "energy")
    T = config.get("temperature", 1.0)

    if method == "energy":
        return float(-T * torch.logsumexp(logits / T, dim=0))
    if method == "msp":
        return float(1.0 - torch.softmax(logits, dim=0).max())

    if stats is None:
        return float("nan")

    with torch.no_grad():
        feat = fused.backbone(x).flatten(1).cpu()

    if method == "mahalanobis":
        means = stats["class_means"]
        precision = stats["precision"]
        d = feat.unsqueeze(1) - means.unsqueeze(0)
        m = torch.einsum("ncd,de->nce", d, precision)
        return float((m * d).sum(-1).min())

    if method == "knn":
        ref = torch.nn.functional.normalize(stats["train_feats"], dim=1)
        q = torch.nn.functional.normalize(feat, dim=1)
        dist = 1.0 - (q @ ref.T)
        k = int(stats.get("knn_k", 10))
        return float(dist.topk(k, dim=1, largest=False).values.mean())

    return float("nan")


def overlay_mask(pil_img, mask_224, alpha=0.45):
    """Blend a red disease-region overlay onto the original image."""
    img = pil_img.convert("RGB")
    mask = Image.fromarray((mask_224 * 255).astype(np.uint8), mode="L")
    mask = mask.resize(img.size, Image.BILINEAR)
    mask_np = np.asarray(mask).astype(np.float32) / 255.0
    arr = np.asarray(img).astype(np.float32)
    red = np.zeros_like(arr)
    red[..., 0] = 255.0
    blended = arr * (1 - alpha * mask_np[..., None]) + red * (alpha * mask_np[..., None])
    return Image.fromarray(blended.astype(np.uint8))


st.set_page_config(page_title="Tomato Leaf Disease AI", layout="centered")
st.title("🍅 Disease-Region-Aware Tomato Leaf Disease Recognition")
st.write("Upload a tomato leaf image. The system predicts the disease, "
         "highlights the affected region, and warns you when the image does "
         "not match any known class.")

unet, fused, ood_config, ood_stats = load_models()
ood_threshold = float(ood_config.get("threshold", -10.0))
ood_method = ood_config.get("method", "energy")

uploaded = st.file_uploader("Upload a leaf image",
                            type=["jpg", "jpeg", "png", "bmp", "webp"])

if uploaded is not None:
    pil = Image.open(uploaded).convert("RGB")
    x = tf(pil).unsqueeze(0).to(device)
    zero_mask = torch.zeros(1, 1, 224, 224, device=device)

    # 1. Segmentation: find the disease region.
    with torch.no_grad():
        mask_logits = unet(x)[0, 0]
        seg_mask = torch.sigmoid(mask_logits).cpu().numpy()
    seg_binary = (seg_mask > 0.5).astype(np.float32)
    region_ratio = float(seg_binary.mean())

    # 2. Classification with region-aware fusion.
    mask_t = torch.from_numpy(seg_binary).view(1, 1, 224, 224).to(device)
    with torch.no_grad():
        logits = fused(x, mask_t)[0]
        probs = torch.softmax(logits, dim=0).cpu().numpy()
        energy = float(-torch.logsumexp(logits, dim=0).cpu().numpy())

    pred_idx = int(probs.argmax())
    confidence = float(probs[pred_idx])

    # 3. Unknown image detection (calibrated OOD score).
    energy = ood_score(fused, x, logits, ood_config, ood_stats)
    is_unknown = energy > ood_threshold

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Input image")
        st.image(pil, use_container_width=True)
    with col2:
        st.subheader("Disease region (U-Net)")
        st.image(overlay_mask(pil, seg_binary), use_container_width=True)

    st.subheader("Result")
    if is_unknown:
        st.error(
            f"⚠️ **Unknown / Unsupported image** — the input does not "
            f"confidently match any of the seven known TLID classes "
            f"({ood_method} score {energy:.2f} > threshold {ood_threshold:.2f}).\n\n"
            f"Closest known class (for reference only): "
            f"**{CLASSES[pred_idx]}** ({confidence:.1%})"
        )
    else:
        st.success(f"**Prediction: {CLASSES[pred_idx]}** "
                   f"(confidence {confidence:.1%})")
        if pred_idx == 0:
            st.info("Leaf looks **healthy** — no disease region expected.")

    m1, m2, m3 = st.columns(3)
    m1.metric("Confidence", f"{confidence:.1%}")
    m2.metric("Diseased region", f"{region_ratio:.1%} of leaf")
    m3.metric(f"OOD score ({ood_method})", f"{energy:.2f}")

    st.subheader("Class probabilities")
    for i, cls in enumerate(CLASSES):
        st.write(f"{cls}: **{probs[i]:.1%}**")
        st.progress(float(probs[i]))
else:
    st.info("Upload an image to get started. Supported classes: "
            + ", ".join(CLASSES))
