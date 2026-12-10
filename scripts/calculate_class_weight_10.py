from collections import Counter
from pathlib import Path
import csv
import json


ROOT_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT_DIR / "datasets" / "processed" / "train_224.csv"
LABELS_FILE = ROOT_DIR / "models" / "labels_10.json"
OUTPUT_JSON = ROOT_DIR / "datasets" / "processed" / "class_weights_10.json"
OUTPUT_CSV = ROOT_DIR / "reports" / "class_weights_10_summary.csv"
GLASS_SUBTYPE_NORMALIZATION = {
    "brown-glass": "glass",
    "green-glass": "glass",
    "white-glass": "glass",
}


def main() -> None:
    with LABELS_FILE.open("r", encoding="utf-8") as file:
        class_order = json.load(file)["class_order"]

    with INPUT_FILE.open("r", newline="", encoding="utf-8-sig") as file:
        records = list(csv.DictReader(file))

    if not records:
        raise ValueError("Data training kosong.")

    class_counts = Counter(
        GLASS_SUBTYPE_NORMALIZATION.get(
            row["original_class"],
            row["original_class"],
        )
        for row in records
    )
    unknown = set(class_counts) - set(class_order)
    missing = set(class_order) - set(class_counts)
    if unknown or missing:
        raise ValueError(
            f"Kelas tidak sesuai. Unknown: {unknown}, Missing: {missing}"
        )

    total_samples = len(records)
    num_classes = len(class_order)
    class_weights = {
        class_name: round(
            total_samples / (num_classes * class_counts[class_name]),
            6,
        )
        for class_name in class_order
    }

    result = {
        "method": "balanced",
        "formula": "N / (K * class_count)",
        "training_samples": total_samples,
        "num_classes": num_classes,
        "class_order": class_order,
        "class_counts": {
            class_name: class_counts[class_name] for class_name in class_order
        },
        "class_weights": class_weights,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(result, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["class_name", "training_images", "class_weight"],
        )
        writer.writeheader()
        for class_name in class_order:
            writer.writerow(
                {
                    "class_name": class_name,
                    "training_images": class_counts[class_name],
                    "class_weight": class_weights[class_name],
                }
            )

    print(f"JSON tersimpan: {OUTPUT_JSON}")
    print(f"CSV tersimpan: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
