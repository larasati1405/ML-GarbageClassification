from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from tensorflow import keras
from tensorflow.keras import layers


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parents[1]
LABELS_FILE = ROOT_DIR / "models" / "labels_10.json"
MAPPING_FILE = ROOT_DIR / "configs" / "class_mapping_10_to_5.json"
CLASS_WEIGHTS_FILE = (
    ROOT_DIR / "datasets" / "processed" / "class_weights_10.json"
)
PROCESSED_DIR = ROOT_DIR / "datasets" / "processed"
MODELS_DIR = ROOT_DIR / "models" / "10_classes"
REPORTS_DIR = ROOT_DIR / "reports" / "models" / "10_classes"

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_HEAD = 8
EPOCHS_FINETUNE = 15
PATIENCE = 4
LR_HEAD = 1e-3
LR_FINETUNE = 1e-5
BENCH_THREADS = 2
BENCH_RUNS = 100
GLASS_SUBTYPE_NORMALIZATION = {
    "brown-glass": "glass",
    "green-glass": "glass",
    "white-glass": "glass",
}

MODEL_CONFIGS = {
    "mobilenetv2": {
        "ctor": keras.applications.MobileNetV2,
        "rescale": True,
        "unfreeze": 30,
    },
    "efficientnetb0": {
        "ctor": keras.applications.EfficientNetB0,
        "rescale": False,
        "unfreeze": 30,
    },
    "resnet50v2": {
        "ctor": keras.applications.ResNet50V2,
        "rescale": True,
        "unfreeze": 30,
    },
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def resolve_manifest_path(value: str) -> str:
    return str((ROOT_DIR / value.replace("\\", "/")).resolve())


def load_manifests(quick_test: bool) -> tuple[pd.DataFrame, ...]:
    expected = {"train": 13392, "val": 2867, "test": 2876}
    frames = []

    for split in ("train", "val", "test"):
        path = PROCESSED_DIR / f"{split}_224.csv"
        df = pd.read_csv(path, encoding="utf-8-sig")
        df["path"] = df["resized_path"].map(resolve_manifest_path)
        df["original_class"] = df["original_class"].replace(
            GLASS_SUBTYPE_NORMALIZATION
        )
        df["label"] = df["original_class"].map(LABEL_TO_IDX)
        if df["label"].isna().any():
            unknown = sorted(df.loc[df["label"].isna(), "original_class"].unique())
            raise ValueError(f"Kelas sumber tak dikenal di {split}: {unknown}")
        if not quick_test and len(df) != expected[split]:
            raise ValueError(
                f"{split}: ditemukan {len(df)} baris, "
                f"diharapkan {expected[split]}."
            )

        missing = [p for p in df["path"] if not Path(p).exists()]
        if missing:
            raise FileNotFoundError(
                f"{split}: {len(missing)} gambar hilang, contoh {missing[:3]}"
            )

        if quick_test:
            df = df.groupby("label", group_keys=False).head(100 if split == "train" else 40)

        frames.append(
            df[
                [
                    "image_id",
                    "path",
                    "label",
                    "original_class",
                    "final_category",
                ]
            ].reset_index(drop=True)
        )

    train_df, val_df, test_df = frames
    for left, right in ((train_df, val_df), (train_df, test_df), (val_df, test_df)):
        overlap = set(left["image_id"]) & set(right["image_id"])
        if overlap:
            raise ValueError(f"image_id tumpang tindih antar split: {list(overlap)[:3]}")

    return train_df, val_df, test_df


def make_dataset(df: pd.DataFrame, training: bool) -> tf.data.Dataset:
    paths = df["path"].tolist()
    labels = np.asarray(df["label"], dtype=np.int32)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        dataset = dataset.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)

    def load_image(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        image = tf.ensure_shape(image, [IMG_SIZE, IMG_SIZE, 3])
        return tf.cast(image, tf.float32), label

    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(BATCH_SIZE)
    if training:
        dataset = dataset.map(
            lambda image, label: (AUGMENT(image, training=True), label),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return dataset.prefetch(tf.data.AUTOTUNE)


def build_model(name: str) -> tuple[keras.Model, keras.Model]:
    config = MODEL_CONFIGS[name]
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    output = inputs
    if config["rescale"]:
        output = layers.Rescaling(
            1 / 127.5,
            offset=-1.0,
            name="rescale_minus1_1",
        )(output)

    base = config["ctor"](
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    base.trainable = False
    output = base(output, training=False)
    output = layers.GlobalAveragePooling2D(name="gap")(output)
    output = layers.Dropout(0.3, name="dropout")(output)
    output = layers.Dense(
        NUM_CLASSES,
        activation="softmax",
        name="probs",
    )(output)
    return keras.Model(inputs, output, name=name), base


def set_finetune(base: keras.Model, n_layers: int) -> None:
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers[-n_layers:]:
        layer.trainable = not isinstance(layer, layers.BatchNormalization)


def train_model(
    name: str,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
) -> keras.Model:
    suffix = "10"
    final_path = MODELS_DIR / f"{name}_{suffix}.keras"
    if final_path.exists():
        return keras.models.load_model(final_path)

    keras.utils.set_random_seed(SEED)
    model, base = build_model(name)

    def callbacks(tag: str) -> list[keras.callbacks.Callback]:
        return [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=PATIENCE,
                restore_best_weights=True,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-7,
            ),
            keras.callbacks.ModelCheckpoint(
                str(MODELS_DIR / f"{name}_{suffix}_{tag}_best.keras"),
                monitor="val_loss",
                save_best_only=True,
            ),
            keras.callbacks.CSVLogger(
                str(REPORTS_DIR / f"history_{name}_{suffix}_{tag}.csv")
            ),
        ]

    started = time.time()
    model.compile(
        optimizer=keras.optimizers.Adam(LR_HEAD),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=1 if QUICK_TEST else EPOCHS_HEAD,
        class_weight=CLASS_WEIGHT,
        callbacks=callbacks("head"),
        verbose=2,
    )

    set_finetune(base, MODEL_CONFIGS[name]["unfreeze"])
    model.compile(
        optimizer=keras.optimizers.Adam(LR_FINETUNE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=1 if QUICK_TEST else EPOCHS_FINETUNE,
        class_weight=CLASS_WEIGHT,
        callbacks=callbacks("finetune"),
        verbose=2,
    )

    model.save(final_path)
    train_info = {
        "model": name,
        "target": "10_classes",
        "source_model": None,
        "train_seconds": round(time.time() - started, 1),
        "params": int(model.count_params()),
        "seed": SEED,
    }
    (REPORTS_DIR / f"train_info_{name}_{suffix}.json").write_text(
        json.dumps(train_info, indent=2),
        encoding="utf-8",
    )
    return model


def plot_confusion_matrix(
    matrix: np.ndarray,
    labels: list[str],
    title: str,
    path: Path,
) -> None:
    normalized = matrix / np.clip(matrix.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        normalized,
        annot=matrix,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Sebenarnya")
    ax.set_title(title)
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarize_level(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    title: str,
    file_tag: str,
) -> dict[str, Any]:
    label_indices = list(range(len(labels)))
    report = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=label_indices)
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                labels=label_indices,
                zero_division=0,
            )
        ),
        "report": report,
        "cm": matrix,
    }
    pd.DataFrame(report).T.round(4).to_csv(
        REPORTS_DIR / f"report_{file_tag}.csv"
    )
    plot_confusion_matrix(
        matrix,
        labels,
        title,
        REPORTS_DIR / f"confusion_{file_tag}.png",
    )
    return result


def summarize_predictions(
    df: pd.DataFrame,
    probabilities: np.ndarray,
    title: str,
    file_tag: str,
) -> dict[str, Any]:
    source_pred = probabilities.argmax(axis=1)
    source_true = df["label"].to_numpy()
    source_result = summarize_level(
        source_true,
        source_pred,
        CLASS_ORDER,
        f"{title} - 10 kelas",
        f"{file_tag}_10",
    )

    category_true = df["final_category"].map(CATEGORY_TO_IDX).to_numpy()
    category_pred = np.asarray(
        [CATEGORY_TO_IDX[SOURCE_TO_CATEGORY[CLASS_ORDER[index]]] for index in source_pred]
    )
    category_result = summarize_level(
        category_true,
        category_pred,
        CATEGORY_ORDER,
        f"{title} - 5 kategori",
        f"{file_tag}_5",
    )

    return {
        "10_classes": {
            "accuracy": source_result["accuracy"],
            "macro_f1": source_result["macro_f1"],
        },
        "5_categories": {
            "accuracy": category_result["accuracy"],
            "macro_f1": category_result["macro_f1"],
        },
        "source_report": source_result["report"],
        "source_cm": source_result["cm"].tolist(),
        "category_report": category_result["report"],
        "category_cm": category_result["cm"].tolist(),
    }


def evaluate_keras(
    model: keras.Model,
    df: pd.DataFrame,
    dataset: tf.data.Dataset,
    title: str,
    file_tag: str,
) -> dict[str, Any]:
    probabilities = model.predict(dataset, verbose=0)
    return summarize_predictions(df, probabilities, title, file_tag)


def load_image(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def export_saved_model(model: keras.Model, name: str) -> Path:
    saved_dir = MODELS_DIR / f"{name}_10_saved_model"
    if saved_dir.exists():
        shutil.rmtree(saved_dir)
    model.export(str(saved_dir))
    return saved_dir


def export_onnx(saved_dir: Path, name: str) -> Path:
    output_path = MODELS_DIR / f"{name}_10.onnx"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tf2onnx.convert",
            "--saved-model",
            str(saved_dir),
            "--output",
            str(output_path),
            "--opset",
            "17",
        ],
        check=True,
    )
    return output_path


def convert_tflite(saved_dir: Path, variant: str) -> bytes:
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_dir))
    if variant == "fp16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    return converter.convert()


class TFLiteRunner:
    def __init__(self, content: bytes) -> None:
        self.interpreter = tf.lite.Interpreter(
            model_content=content,
            num_threads=BENCH_THREADS,
        )
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()[0]
        if self.input_details["dtype"] != np.float32:
            raise ValueError("Input TFLite harus float32.")

    def predict_one(self, image: np.ndarray) -> np.ndarray:
        self.interpreter.set_tensor(
            self.input_details["index"],
            image[np.newaxis, ...].astype(np.float32),
        )
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self.output_details["index"])[0]

    def predict(self, images: np.ndarray) -> np.ndarray:
        return np.stack([self.predict_one(image) for image in images])

    def latency_ms(self, image: np.ndarray) -> float:
        for _ in range(10):
            self.predict_one(image)
        timings = []
        for _ in range(BENCH_RUNS):
            started = time.perf_counter()
            self.predict_one(image)
            timings.append((time.perf_counter() - started) * 1000)
        return float(np.median(timings))


def evaluate_tflite(
    runner: TFLiteRunner,
    df: pd.DataFrame,
    title: str,
    file_tag: str,
) -> dict[str, Any]:
    probabilities = np.stack(
        [runner.predict_one(load_image(path)) for path in df["path"]]
    )
    return summarize_predictions(df, probabilities, title, file_tag)


def main(
    quick_test: bool,
) -> None:
    global QUICK_TEST, CLASS_ORDER, LABEL_TO_IDX, NUM_CLASSES
    global CLASS_WEIGHT, SOURCE_TO_CATEGORY, CATEGORY_ORDER, CATEGORY_TO_IDX
    global AUGMENT

    QUICK_TEST = quick_test
    labels_payload = load_json(LABELS_FILE)
    mapping_payload = load_json(MAPPING_FILE)
    class_weights_payload = load_json(CLASS_WEIGHTS_FILE)

    CLASS_ORDER = labels_payload["class_order"]
    SOURCE_TO_CATEGORY = mapping_payload["class_mapping"]
    CATEGORY_ORDER = mapping_payload["category_order"]
    NUM_CLASSES = len(CLASS_ORDER)
    LABEL_TO_IDX = {label: index for index, label in enumerate(CLASS_ORDER)}
    CATEGORY_TO_IDX = {
        category: index for index, category in enumerate(CATEGORY_ORDER)
    }
    CLASS_WEIGHT = {
        LABEL_TO_IDX[label]: float(weight)
        for label, weight in class_weights_payload["class_weights"].items()
    }

    if set(SOURCE_TO_CATEGORY) != set(CLASS_ORDER):
        raise ValueError("Pemetaan 10 ke 5 tidak cocok dengan labels_10.json.")

    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()

    AUGMENT = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(
                0.04,
                fill_mode="constant",
                fill_value=255.0,
            ),
            layers.RandomBrightness(0.15, value_range=(0, 255)),
        ],
        name="augment",
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = load_manifests(quick_test)
    train_ds = make_dataset(train_df, training=True)
    val_ds = make_dataset(val_df, training=False)
    test_ds = make_dataset(test_df, training=False)

    models = {}
    val_results = {}
    comparison_rows = []
    model_names = MODEL_CONFIGS
    for name in model_names:
        models[name] = train_model(
            name,
            train_ds,
            val_ds,
        )
        val_results[name] = evaluate_keras(
            models[name],
            val_df,
            val_ds,
            f"{name} (VAL)",
            f"val_{name}_10",
        )

        saved_dir = export_saved_model(models[name], name)
        fp32_content = convert_tflite(saved_dir, "fp32")
        fp32_path = MODELS_DIR / f"{name}_10_fp32.tflite"
        fp32_path.write_bytes(fp32_content)
        export_onnx(saved_dir, name)
        latency = TFLiteRunner(fp32_content).latency_ms(
            load_image(val_df["path"].iloc[0])
        )
        test_keras = evaluate_keras(
            models[name],
            test_df,
            test_ds,
            f"{name} Keras (TEST)",
            f"test_{name}_10_keras",
        )
        test_tflite = evaluate_tflite(
            TFLiteRunner(fp32_content),
            test_df,
            f"{name} TFLite-FP32 (TEST)",
            f"test_{name}_10_tflite_fp32",
        )
        comparison_rows.append(
            {
                "model": name,
                "params": int(models[name].count_params()),
                "val_10_accuracy": val_results[name]["10_classes"]["accuracy"],
                "val_10_macro_f1": val_results[name]["10_classes"]["macro_f1"],
                "val_5_accuracy": val_results[name]["5_categories"]["accuracy"],
                "val_5_macro_f1": val_results[name]["5_categories"]["macro_f1"],
                "test_10_accuracy": test_keras["10_classes"]["accuracy"],
                "test_10_macro_f1": test_keras["10_classes"]["macro_f1"],
                "test_5_accuracy": test_keras["5_categories"]["accuracy"],
                "test_5_macro_f1": test_keras["5_categories"]["macro_f1"],
                "test_tflite_10_accuracy": test_tflite["10_classes"]["accuracy"],
                "test_tflite_10_macro_f1": test_tflite["10_classes"]["macro_f1"],
                "tflite_fp32_MB": round(len(fp32_content) / 1e6, 2),
                "latency_ms": round(latency, 1),
            }
        )

    comparison = pd.DataFrame(comparison_rows).set_index("model")
    comparison.to_csv(REPORTS_DIR / "model_comparison_10.csv")

    chosen = "mobilenetv2"
    if chosen not in models:
        raise ValueError("MobileNetV2 harus dilatih untuk deployment final.")
    chosen_model = models[chosen]

    saved_dir = export_saved_model(chosen_model, chosen)
    fp32_content = convert_tflite(saved_dir, "fp32")
    fp16_content = convert_tflite(saved_dir, "fp16")

    output_suffix = "10"
    best_keras = ROOT_DIR / "models" / f"garbage_classifier_{output_suffix}.keras"
    best_fp32 = (
        ROOT_DIR / "models"
        / f"garbage_classifier_{output_suffix}_fp32.tflite"
    )
    best_fp16 = (
        ROOT_DIR / "models"
        / f"garbage_classifier_{output_suffix}_fp16.tflite"
    )
    shutil.copy2(MODELS_DIR / f"{chosen}_{output_suffix}.keras", best_keras)
    best_fp32.write_bytes(fp32_content)
    best_fp16.write_bytes(fp16_content)

    fp32_runner = TFLiteRunner(fp32_content)
    fp16_runner = TFLiteRunner(fp16_content)
    benchmark_image = load_image(val_df["path"].iloc[0])

    test_keras = evaluate_keras(
        chosen_model,
        test_df,
        test_ds,
        f"{chosen} Keras (TEST)",
        f"test_{chosen}_10_keras",
    )
    test_fp32 = evaluate_tflite(
        fp32_runner,
        test_df,
        f"{chosen} TFLite-FP32 (TEST)",
        f"test_{chosen}_10_tflite_fp32",
    )
    test_fp16 = evaluate_tflite(
        fp16_runner,
        test_df,
        f"{chosen} TFLite-FP16 (TEST)",
        f"test_{chosen}_10_tflite_fp16",
    )

    metrics = {
        "model": chosen,
        "seed": SEED,
        "target": "10_classes_mapped_to_5",
        "source_model": None,
        "val": {
            "keras": val_results[chosen],
            "tflite_fp32_latency_ms": fp32_runner.latency_ms(benchmark_image),
            "tflite_fp16_latency_ms": fp16_runner.latency_ms(benchmark_image),
        },
        "test": {
            "keras": test_keras,
            "tflite_fp32": test_fp32,
            "tflite_fp16": test_fp16,
        },
        "size_MB": {
            "keras": round(best_keras.stat().st_size / 1e6, 2),
            "tflite_fp32": round(len(fp32_content) / 1e6, 2),
            "tflite_fp16": round(len(fp16_content) / 1e6, 2),
        },
    }
    (REPORTS_DIR / "final_metrics_10.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    variant_rows = [
        {
            "variant": "fp32",
            "size_MB": round(len(fp32_content) / 1e6, 2),
            "latency_ms": round(fp32_runner.latency_ms(benchmark_image), 1),
        },
        {
            "variant": "fp16",
            "size_MB": round(len(fp16_content) / 1e6, 2),
            "latency_ms": round(fp16_runner.latency_ms(benchmark_image), 1),
        },
    ]
    pd.DataFrame(variant_rows).to_csv(
        REPORTS_DIR / "tflite_variants_10.csv",
        index=False,
    )

    notes = (
        "# Catatan preprocessing model 10 kelas\n\n"
        f"Model terbaik: {chosen}\n"
        "- Input: RGB 224x224, float32 0..255.\n"
        "- Jangan bagi 255 atau normalisasi ulang.\n"
        "- Resize: pertahankan rasio dan padding putih.\n"
        "- Output: softmax 10 kelas sesuai models/labels_10.json.\n"
        "- Pemetaan 10 ke 5: configs/class_mapping_10_to_5.json.\n"
    )
    (ROOT_DIR / "models" / "PREPROCESSING_NOTES_10.md").write_text(
        notes,
        encoding="utf-8",
    )

    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick-test", action="store_true")
    args = parser.parse_args()
    main(args.quick_test)
