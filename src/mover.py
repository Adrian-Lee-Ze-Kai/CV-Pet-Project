import random
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent / "data" 
SOURCE_DIR = BASE_DIR / "raw" / "hand"
TRAIN_DIR = BASE_DIR / "cropped" / "hand" / "train"
VAL_DIR = BASE_DIR / "cropped" / "hand" / "validation"

TRAIN_RATIO = 0.8
IMAGE_EXTS = {".jpg", ".jpeg"}

random.seed(42)

for class_dir in SOURCE_DIR.iterdir():
    if not class_dir.is_dir():
        continue

    class_name = class_dir.name
    print(f"Processing: {class_name}")
    images = [
        f for f in class_dir.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS
    ]

    if len(images) == 0:
        print(f"  No images in {class_name}")
        continue

    random.shuffle(images)
    split_idx = int(len(images) * TRAIN_RATIO)

    train_files = images[:split_idx]
    val_files = images[split_idx:]

    train_class_dir = TRAIN_DIR / class_name
    val_class_dir = VAL_DIR / class_name

    train_class_dir.mkdir(parents=True, exist_ok=True)
    val_class_dir.mkdir(parents=True, exist_ok=True)

    # Move files
    for f in train_files:
        shutil.move(str(f), str(train_class_dir / f.name))

    for f in val_files:
        shutil.move(str(f), str(val_class_dir / f.name))

