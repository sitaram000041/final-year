# 🍅 Google Colab — Step-by-Step Guide (GPU Training)

You will upload **2 files** to Google Drive, then run **1 notebook** in Colab.
Total time: ~1.5 hours (mostly waiting). Everything is automatic after Step 4.

---

## Step 1 — Upload 2 files to Google Drive (10–30 min, once)

The 2 files are in your project folder under `colab/`:

| File | Size | What it is |
|------|------|-----------|
| `code.zip` | 49 KB | All project Python scripts |
| `TLID_split.zip` | 279 MB | The prepared dataset (train/val/test) |

1. Open **https://drive.google.com** in your browser
2. Click **+ New → Folder**, name it `FYP`
3. Open the `FYP` folder
4. Drag **`code.zip`** and **`TLID_split.zip`** into it
5. Wait until both finish uploading (TLID_split.zip takes a while — that's normal)

Result must be:
```
My Drive/
└─ FYP/
   ├─ code.zip
   └─ TLID_split.zip
```

---

## Step 2 — Open the notebook in Colab (1 min)

1. Open **https://colab.research.google.com**
2. Click **File → Upload notebook**
3. Choose **`colab/TLID_Pipeline_Colab.ipynb`** from your project folder
4. It opens with all 10 steps pre-written

---

## Step 3 — Turn on the GPU (30 sec) ⚠️ DON'T SKIP

1. Menu: **Runtime → Change runtime type**
2. Hardware accelerator → **T4 GPU**
3. Click **Save**

---

## Step 4 — Run cells one by one (in order!)

Click the **▶ play button** on each cell, in this exact order. Wait for `✓` before moving on.

| Cell | What it does | Wait |
|------|-------------|------|
| 1 | Checks GPU works (`nvidia-smi`) | 5 sec |
| 2 | Connects your Google Drive (popup → Allow) | 30 sec |
| 3 | Unzips code + dataset | 1–2 min |
| 4 | **Trains ResNet18** (baseline) | ~20–30 min |
| 5 | Generates disease-region masks | ~4 min |
| 6 | **Trains U-Net** (segmentation) | ~25 min |
| 7 | **Trains fused model** (your novelty) | ~25 min |
| 8 | Downloads flower photos (unknown images) | ~2 min |
| 9 | OOD evaluation → AUROC, FPR@95 | ~2 min |
| 10 | Zips + downloads results | 1 min |

> Tip: In Colab you can also do **Runtime → Run all** — but watch step 4/6/7 output for errors.

---

## Step 5 — Bring results back to your PC

Cell 10 automatically downloads **`fyp_results.zip`**. It contains:

- `resnet18_best_server.pth`
- `unet_pseudo_best.pth`
- `resnet18_fused_best.pth`
- `ood_threshold.json`

1. Extract `fyp_results.zip`
2. Copy those 4 files into your project's **`outputs/`** folder
3. Then run the demo app locally:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

---

## ⚠️ Important Colab notes

- **Keep the tab open** while training. If Colab disconnects, rerun cells 1–3, then
  run the failed cell again (checkpoints lost otherwise).
- Free Colab may last ~3–4 hours before disconnecting — this pipeline fits.
- You can check "Runtime → Manage sessions" to see resource usage.
- If a cell errors: copy the **last 15 lines** of the error and send them to me.

## Numbers to note for your report

After cell 9, copy these from the output:

- Baseline (ResNet18) test accuracy + Macro-F1 → cell 4 output
- U-Net val IoU + Dice → cell 6 output
- Fused model test accuracy + Macro-F1 → cell 7 output
- OOD AUROC + FPR@95 → cell 9 output
