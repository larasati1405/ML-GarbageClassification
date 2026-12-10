from pathlib import Path
from collections import Counter
from PIL import Image
import csv

BASE_DIR = Path("datasets/processed")
IMAGE_DIR = BASE_DIR / "images_224"

SPLITS = ["train", "val", "test"]
EXPECTED_SIZE = (224, 224)

print("========== RESIZING VALIDATION ==========")

total_valid = 0
overall_counts = Counter()
errors = []

for split in SPLITS:
    manifest = BASE_DIR / f"{split}_224.csv"

    with open(
        manifest,
        newline="",
        encoding="utf-8-sig"
    ) as file:
        records = list(csv.DictReader(file))

    split_counts = Counter()
    split_valid = 0

    for row in records:
        image_path = Path(row["resized_path"])

        try:
            with Image.open(image_path) as img:
                if img.size != EXPECTED_SIZE:
                    errors.append(
                        f"{image_path}: ukuran {img.size}"
                    )
                    continue

                img.verify()

            split_valid += 1
            split_counts[row["final_category"]] += 1
            overall_counts[row["final_category"]] += 1

        except Exception as error:
            errors.append(f"{image_path}: {error}")

    total_valid += split_valid

    print(f"\n{split.upper()}")
    print(f"Metadata       : {len(records)}")
    print(f"Gambar valid   : {split_valid}")
    print(f"Gambar gagal   : {len(records) - split_valid}")

print("\n========== HASIL AKHIR ==========")
print("Total gambar valid :", total_valid)
print("Target gambar      : 19135")
print("Total error        :", len(errors))

if total_valid == 19135 and not errors:
    print("STATUS: VALIDASI BERHASIL!")
else:
    print("STATUS: PERLU DIPERIKSA")

if errors:
    for error in errors[:20]:
        print(error)
