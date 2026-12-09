from pathlib import Path
import random
import shutil

PROJECT_DIR = Path(__file__).resolve().parent.parent
SOURCE = PROJECT_DIR / "data"
OUTPUT = SOURCE / "TLID_split"
SPLIT = (0.80, 0.10, 0.10)  # train, val, test
SEED = 42
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

random.seed(SEED)

# Only use the seven source class folders; skip the output folder itself.
class_dirs = [
    p for p in SOURCE.iterdir()
    if p.is_dir() and p.name != OUTPUT.name
]

for class_dir in class_dirs:
    # TLID stores images one level below the class directory (for example,
    # data/0-Healthy/0-Healthy/IMG_01_0.jpg), so search recursively.
    images = [p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS]
    random.shuffle(images)

    total = len(images)
    train_end = round(total * SPLIT[0])
    val_end = train_end + round(total * SPLIT[1])

    groups = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:],
    }

    for split_name, files in groups.items():
        destination = OUTPUT / split_name / class_dir.name
        destination.mkdir(parents=True, exist_ok=True)

        for image in files:
            shutil.copy2(image, destination / image.name)

    print(
        f"{class_dir.name}: "
        f"train={len(groups['train'])}, "
        f"val={len(groups['val'])}, "
        f"test={len(groups['test'])}"
    )
