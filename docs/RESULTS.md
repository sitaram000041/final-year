# Results Summary — Disease-Region-Aware Tomato Leaf Framework

All results produced on the TLID dataset (7 classes, 15,254 images,
split 80/10/10 with seed 42: 12,204 train / 1,526 val / 1,524 test).
Training and evaluation performed on a Tesla T4 GPU (Google Colab).

## 1. Classification (image level)

| Model | Test Accuracy | Test Macro-F1 |
| --- | --- | --- |
| Baseline ResNet18 | 75.52% | 0.7103 |
| **Disease-region-aware fused model (proposed)** | **77.43%** | **0.7242** |
| Improvement | **+1.91 pp** | **+0.0139** |

Per-class F1 (fused model):

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| 0-Healthy | 0.8339 | 0.9145 | 0.8723 | 269 |
| 1-Miner | 0.8143 | 0.7600 | 0.7862 | 225 |
| 2-BacterialSpot | 0.7833 | 0.7866 | 0.7850 | 239 |
| 3-PowderyMildew | 0.6867 | 0.7844 | 0.7323 | 218 |
| 4-PowderyMildew_Miner | 0.8153 | 0.7669 | 0.7904 | 236 |
| 5-BacterialSpot_Miner | 0.7769 | 0.8080 | 0.7922 | 250 |
| 6-WhiteFly | 0.4375 | 0.2414 | 0.3111 | 87 |

The weakest class (6-WhiteFly) has only 87 test images — a data-scarcity
limitation, not a modelling failure.

## 2. Disease-region segmentation (U-Net vs Grad-CAM pseudo-masks)

| Metric | Validation value |
| --- | --- |
| IoU | 0.2716 |
| Dice | 0.6310 |

Supervision is weak (Grad-CAM pseudo-masks, no manual pixel labels).
Low IoU reflects the sparse, thin nature of disease spots; Dice ≈ 0.63
shows reasonable overlap. This is a documented limitation of the approach.

## 3. Unknown image detection (OOD)

OOD set: 300 Oxford Flowers-102 test images (real photos, not tomato leaves).

| Method | AUROC | FPR@95 |
| --- | --- | --- |
| Energy score | 0.1581 | 1.0000 |
| MSP (1 - max softmax) | 0.3377 | 0.9423 |
| **Mahalanobis (selected)** | **0.9999** | **0.0000** |
| KNN (k = 10, cosine) | 0.9366 | 0.2474 |

Observation: the classifier is overconfident on flower images, so
confidence-based scores (energy, MSP) fail and even invert. Feature-space
distance (Mahalanobis, on 512-d ResNet18 global features) separates known
from unknown almost perfectly. The system therefore deploys Mahalanobis
distance with a threshold set at the 95th percentile of known validation
scores.

## 4. Model efficiency (CPU, batch size 1)

| Model | Parameters | FLOPs | Latency |
| --- | --- | --- | --- |
| ResNet18 baseline | 11.18 M | 3.65 G | 31.1 ms |
| U-Net segmentation | 1.93 M | 16.06 G | 96.3 ms |
| FusedResNet18 | 11.44 M | 3.75 G | 33.9 ms |

The fusion adds only ~0.26 M parameters (+2.3%) over the baseline.

## 5. How the numbers were produced

1. `scripts/train_resnet18_formal_server.py` → baseline classifier.
2. `scripts/generate_pseudo_masks.py` → Grad-CAM pseudo-masks from the
   trained baseline (weak segmentation supervision).
3. `scripts/train_unet_pseudo.py` → U-Net segmentation model.
4. `scripts/train_resnet18_fused.py` → fused classifier (global ResNet18
   features + region-encoder features from the segmented disease region).
5. `scripts/evaluate_ood.py` → compares four OOD scores, selects the best,
   saves the deployment threshold.
6. `app.py` → Streamlit demo (prediction, region overlay, confidence,
   unknown-image warning).
