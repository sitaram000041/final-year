# Disease-Region-Aware Deep Learning Framework for Tomato Leaf Disease Recognition and Unknown Image Detection

Extension of the TLID tomato leaf disease classification baseline
([TLID dataset](https://doi.org/10.17632/kt64b2kh89.2)).

Instead of comparing five CNN architectures, this project uses **one best
model — ResNet18 (71.80% baseline accuracy)** — and extends it with:

1. **Disease-region segmentation** — U-Net trained on Grad-CAM pseudo-masks
   (TLID has no pixel-level annotations, so masks are generated weakly-supervised
   from the trained ResNet18).
2. **Disease-region-aware feature fusion** — ResNet18 global features + a
   region encoder on the segmented disease area, fused for classification.
3. **Unknown image detection (OOD)** — energy-score based detection that
   rejects images not belonging to the seven known TLID classes.
4. **Streamlit demo app** — upload → prediction + highlighted region +
   confidence + unknown-image warning.

## Classes (7)

* 0-Healthy
* 1-Miner
* 2-BacterialSpot
* 3-PowderyMildew
* 4-PowderyMildew_Miner
* 5-BacterialSpot_Miner
* 6-WhiteFly

## Dataset

Download TLID from [https://doi.org/10.17632/kt64b2kh89.2](https://doi.org/10.17632/kt64b2kh89.2)
and organize:

```text
data/TLID_split/
├─ train/
├─ val/
└─ test/
```

Optionally add unrelated images (potato leaves, flowers, random photos) to
`data/ood/` for the OOD evaluation.

## Install

```bash
pip install -r requirements.txt
```

## Pipeline (run in this order)

```bash
# Stage 1 — baseline: train the single best CNN (ResNet18)
python scripts/train_resnet18_formal_server.py

# Stage 2 — segmentation: pseudo-masks from the trained ResNet18, then U-Net
python scripts/generate_pseudo_masks.py
python scripts/train_unet_pseudo.py

# Stage 3 — the main novelty: disease-region-aware feature fusion
python scripts/train_resnet18_fused.py

# Stage 4 — unknown image detection (energy score, AUROC, FPR@95)
python scripts/evaluate_ood.py

# Stage 5 — demo application
streamlit run app.py
```

## GPU training on Google Colab (recommended)

The CPU pipeline above works but is slow. A ready-to-run notebook is provided:

- `colab/TLID_Pipeline_Colab.ipynb` — trains everything on a free T4 GPU (~1.5 h)
- `colab/COLAB_STEPS.md` — click-by-click instructions
- `colab/code.zip`, `colab/TLID_split.zip` — upload both to `MyDrive/FYP/` first

## Outputs

| File | Description |
| --- | --- |
| `outputs/resnet18_best_server.pth` | Baseline ResNet18 classifier |
| `outputs/pseudo_masks/` | Grad-CAM pseudo-masks (weak segmentation labels) |
| `outputs/unet_pseudo_best.pth` | U-Net disease-region segmentation model |
| `outputs/resnet18_fused_best.pth` | Disease-region-aware fused classifier |
| `outputs/ood_threshold.json` | Energy threshold for unknown-image detection |

## Evaluation metrics

| Component | Metrics |
| --- | --- |
| Segmentation (vs pseudo-masks) | IoU, Dice |
| Classification | Accuracy, Precision, Recall, Macro-F1 |
| Unknown detection | AUROC, FPR@95 |
| Model efficiency | `scripts/benchmark_model_complexity.py` |

## Analysis scripts

```bash
python scripts/gradcam_resnet18_tlid.py
python scripts/plot_confusion_matrix_resnet18.py
python scripts/make_gradcam_figure2.py
```

## Demo app

`app.py` shows, for an uploaded leaf image:

* Predicted disease name + confidence
* Highlighted affected region (U-Net segmentation overlay)
* Unknown/unsupported-image warning when the energy score exceeds the
  calibrated threshold

## Main results

| Component | Result |
| --- | --- |
| Baseline ResNet18 | 75.52% accuracy, 0.7103 Macro-F1 |
| **Fused (region-aware) model** | **77.43% accuracy, 0.7242 Macro-F1** |
| U-Net segmentation (vs pseudo-masks) | IoU 0.2716, Dice 0.6310 |
| **OOD detection (Mahalanobis)** | **AUROC 0.9999, FPR@95 = 0.0000** |

Full details in [`docs/RESULTS.md`](docs/RESULTS.md).

## Notes

* Segmentation supervision is weak (Grad-CAM pseudo-masks); segmentation
  metrics are reported as agreement with these pseudo-masks.
* Training is CPU-feasible but slow; Google Colab GPU is recommended.

## Contact

Corresponding author: Lihao Ni
Email: nilihao@wzvcst.edu.cn
