"""End-to-end banana ripeness model training, evaluation, and export on Google Colab."""

import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
import tensorflow as tf


SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 64
CONFIDENCE_THRESHOLD = 0.80
CLASS_NAMES = ["unripe", "ripe", "overripe", "rotten"]
DISPLAY_LABELS = {
    "unripe": "Unripe",
    "ripe": "Ripe",
    "overripe": "Overripe",
    "rotten": "Rotten (Reject)",
}

DATASET_REPO = "Sapek007/banana-ripeness"
DATASET_FILENAME = "banana_ripeness_dataset.zip"
DATASET_URL = (
    f"https://huggingface.co/datasets/{DATASET_REPO}/resolve/main/{DATASET_FILENAME}"
)

DATA_DIR = Path("/content/banana_data")
ARTIFACTS_DIR = Path("/content/artifacts")
MODEL_DIR = ARTIFACTS_DIR / "model"
EVAL_DIR = ARTIFACTS_DIR / "evaluation"
SAVED_MODEL_DIR = Path("/content/saved_model")
ZIP_OUTPUT_BASE = Path("/content/fruit_ripeness_artifacts")


def setup_environment() -> list[str]:
    """Configure deterministic seeds and GPU memory growth."""
    tf.keras.utils.set_random_seed(SEED)
    np.random.seed(SEED)

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    gpu_names = [gpu.name for gpu in gpus]
    print(f"Python: {sys.version.split()[0]}")
    print(f"TensorFlow: {tf.__version__}")
    print(f"GPUs detected ({len(gpu_names)}): {gpu_names}")
    return gpu_names


def download_and_extract_dataset() -> Path:
    """Download Sapek007/banana-ripeness and return the root containing train/valid/test."""
    if not DATA_DIR.exists() or not any(DATA_DIR.iterdir()):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        zip_path = None
        try:
            from huggingface_hub import hf_hub_download

            print(f"Downloading {DATASET_REPO}/{DATASET_FILENAME} via huggingface_hub...")
            zip_path = hf_hub_download(
                repo_id=DATASET_REPO,
                filename=DATASET_FILENAME,
                repo_type="dataset",
            )
        except Exception as exc:
            print(f"huggingface_hub unavailable ({exc}); falling back to urllib...")
            zip_path = "/content/banana_ripeness_dataset.zip"
            urllib.request.urlretrieve(DATASET_URL, zip_path)

        print(f"Extracting {zip_path} to {DATA_DIR}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)

    candidates = [DATA_DIR] + [p for p in DATA_DIR.rglob("*") if p.is_dir()]
    for candidate in candidates:
        if all((candidate / split).is_dir() for split in ("train", "valid", "test")):
            print(f"Resolved dataset root: {candidate}")
            return candidate

    raise FileNotFoundError(
        f"Could not find train/valid/test subdirectories under {DATA_DIR}"
    )


def clean_and_audit_dataset(dataset_root: Path) -> dict[str, dict[str, int]]:
    """Verify images with PIL, remove corrupt files, and return split/class counts."""
    counts: dict[str, dict[str, int]] = {}
    removed_files = 0

    for split in ("train", "valid", "test"):
        split_counts: dict[str, int] = {}
        for cls in CLASS_NAMES:
            cls_dir = dataset_root / split / cls
            if not cls_dir.is_dir():
                raise FileNotFoundError(f"Missing class folder: {cls_dir}")
            valid_count = 0
            for img_path in sorted(cls_dir.iterdir()):
                if not img_path.is_file():
                    continue
                try:
                    with Image.open(img_path) as img:
                        img.verify()
                    with Image.open(img_path) as img:
                        img.convert("RGB").load()
                    valid_count += 1
                except Exception as exc:
                    print(f"Removing corrupt image {img_path}: {exc}")
                    img_path.unlink(missing_ok=True)
                    removed_files += 1
            split_counts[cls] = valid_count
        counts[split] = split_counts

    print(f"Dataset hygiene complete. Removed {removed_files} corrupt files.")
    for split, split_counts in counts.items():
        total = sum(split_counts.values())
        print(f"  {split:5s} (total={total:5d}): {split_counts}")
    return counts


def compute_class_weights(train_counts: dict[str, int]) -> dict[int, float]:
    """Compute balanced class weights matching CLASS_NAMES index ordering."""
    total = sum(train_counts[cls] for cls in CLASS_NAMES)
    num_classes = len(CLASS_NAMES)
    weights = {
        idx: round(total / (num_classes * train_counts[cls]), 4)
        for idx, cls in enumerate(CLASS_NAMES)
    }
    print(f"Class weights: {weights}")
    return weights


def augment_batch(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Apply label-preserving augmentations to training batches (no hue jitter)."""
    images = tf.cast(images, tf.float32)
    batch_size = tf.shape(images)[0]

    images = tf.image.random_flip_left_right(images)
    images = tf.image.random_flip_up_down(images)
    images = tf.image.random_brightness(images, max_delta=0.20 * 255.0)
    images = tf.image.random_contrast(images, lower=0.80, upper=1.20)
    images = tf.image.random_saturation(images, lower=0.85, upper=1.15)

    scale = tf.random.uniform([batch_size], minval=0.85, maxval=1.0)
    y1 = tf.random.uniform([batch_size], minval=0.0, maxval=1.0) * (1.0 - scale)
    x1 = tf.random.uniform([batch_size], minval=0.0, maxval=1.0) * (1.0 - scale)
    boxes = tf.stack([y1, x1, y1 + scale, x1 + scale], axis=-1)
    box_indices = tf.range(batch_size)
    images = tf.image.crop_and_resize(
        images, boxes, box_indices, [IMAGE_SIZE, IMAGE_SIZE]
    )

    images = tf.clip_by_value(images, 0.0, 255.0)
    return images, labels


def build_datasets(dataset_root: Path):
    """Create train, valid, and test tf.data pipelines."""
    common_kwargs = dict(
        image_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        class_names=CLASS_NAMES,
    )
    raw_train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_root / "train", shuffle=True, seed=SEED, **common_kwargs
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_root / "valid", shuffle=False, **common_kwargs
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_root / "test", shuffle=False, **common_kwargs
    )

    train_ds = raw_train_ds.map(
        augment_batch, num_parallel_calls=tf.data.AUTOTUNE
    ).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds, test_ds


def build_model() -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build a TFJS-safe MobileNetV2 classifier accepting [0, 255] RGB float32 images."""
    inputs = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="input_image")
    x = tf.keras.layers.Rescaling(
        scale=1.0 / 127.5, offset=-1.0, name="mobilenetv2_rescale"
    )(inputs)
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = False
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="avg_pool")(x)
    x = tf.keras.layers.Dropout(0.3, name="head_dropout_1")(x)
    x = tf.keras.layers.Dense(128, activation="relu", name="head_dense")(x)
    x = tf.keras.layers.Dropout(0.2, name="head_dropout_2")(x)
    outputs = tf.keras.layers.Dense(
        len(CLASS_NAMES), activation="softmax", name="predictions"
    )(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="banana_ripeness_mnv2")
    return model, backbone


def train_two_stage(
    model: tf.keras.Model,
    backbone: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    class_weights: dict[int, float],
) -> tuple[tf.keras.Model, dict[str, list[float]], int]:
    """Train classifier head (Stage 1) and fine-tune top backbone layers (Stage 2)."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = MODEL_DIR / "best_model.keras"
    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05)

    print("\n--- Stage 1: Training classification head (frozen backbone) ---")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    s1_callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=8,
        class_weight=class_weights,
        callbacks=s1_callbacks,
        verbose=2,
    )
    s1_best_val_acc = max(h1.history["val_accuracy"])

    print("\n--- Stage 2: Fine-tuning top 40 MobileNetV2 layers (BN frozen) ---")
    backbone.trainable = True
    for layer in backbone.layers[:-40]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    s2_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(best_model_path),
        monitor="val_accuracy",
        save_best_only=True,
        initial_value_threshold=s1_best_val_acc,
        verbose=1,
    )
    s2_callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True, verbose=1
        ),
        s2_checkpoint,
    ]
    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        class_weight=class_weights,
        callbacks=s2_callbacks,
        verbose=2,
    )

    combined_history = {
        key: [float(v) for v in h1.history[key] + h2.history[key]]
        for key in ("accuracy", "val_accuracy", "loss", "val_loss")
    }
    stage1_epochs = len(h1.history["accuracy"])

    best_model = tf.keras.models.load_model(best_model_path)
    return best_model, combined_history, stage1_epochs


def evaluate_and_plot(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    history: dict[str, list[float]],
    stage1_epochs: int,
    dataset_counts: dict[str, dict[str, int]],
) -> dict:
    """Evaluate best model on test split, save metrics.json and 4 matplotlib plots."""
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    y_true_list = []
    sample_images = []
    for batch_images, batch_labels in test_ds:
        y_true_list.append(np.argmax(batch_labels.numpy(), axis=1))
        if len(sample_images) < 16:
            for img in batch_images.numpy():
                sample_images.append(img.astype(np.uint8))
                if len(sample_images) == 16:
                    break

    y_true = np.concatenate(y_true_list, axis=0)
    y_probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)
    confidences = np.max(y_probs, axis=1)
    correct_mask = y_pred == y_true

    overall_acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))
    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, digits=4
    )
    cm = confusion_matrix(y_true, y_pred)

    accepted_mask = confidences >= CONFIDENCE_THRESHOLD
    manual_mask = ~accepted_mask
    accepted_count = int(np.sum(accepted_mask))
    manual_count = int(np.sum(manual_mask))
    total_test = int(len(y_true))

    accepted_acc = (
        float(np.mean(correct_mask[accepted_mask])) if accepted_count > 0 else 0.0
    )
    manual_acc = float(np.mean(correct_mask[manual_mask])) if manual_count > 0 else 0.0

    metrics = {
        "dataset": DATASET_REPO,
        "classNames": CLASS_NAMES,
        "datasetCounts": dataset_counts,
        "testSamples": total_test,
        "overallAccuracy": round(overall_acc, 4),
        "macroF1": round(macro_f1, 4),
        "weightedF1": round(weighted_f1, 4),
        "perClass": {
            cls: {
                "precision": round(float(report[cls]["precision"]), 4),
                "recall": round(float(report[cls]["recall"]), 4),
                "f1": round(float(report[cls]["f1-score"]), 4),
                "support": int(report[cls]["support"]),
            }
            for cls in CLASS_NAMES
        },
        "confusionMatrix": cm.tolist(),
        "thresholdAnalysis": {
            "confidenceThreshold": CONFIDENCE_THRESHOLD,
            "acceptedCount": accepted_count,
            "acceptedRate": round(accepted_count / total_test, 4),
            "acceptedAccuracy": round(accepted_acc, 4),
            "manualCheckCount": manual_count,
            "manualCheckRate": round(manual_count / total_test, 4),
            "manualCheckAccuracy": round(manual_acc, 4),
            "meanConfidenceOverall": round(float(np.mean(confidences)), 4),
            "meanConfidenceCorrect": round(
                float(np.mean(confidences[correct_mask])) if np.any(correct_mask) else 0.0,
                4,
            ),
            "meanConfidenceIncorrect": round(
                float(np.mean(confidences[~correct_mask])) if np.any(~correct_mask) else 0.0,
                4,
            ),
        },
        "trainingEpochs": {
            "stage1": stage1_epochs,
            "stage2": len(history["accuracy"]) - stage1_epochs,
            "total": len(history["accuracy"]),
        },
    }

    (EVAL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\n=== Test Evaluation Summary ===")
    print(f"Overall Test Accuracy: {overall_acc * 100:.2f}% | Weighted F1: {weighted_f1:.4f}")
    print(
        f"Threshold >= {CONFIDENCE_THRESHOLD:.0%}: "
        f"Accepted {accepted_count}/{total_test} ({accepted_count / total_test:.1%}), "
        f"Accepted Accuracy = {accepted_acc * 100:.2f}%"
    )
    print(
        f"Manual Check (< {CONFIDENCE_THRESHOLD:.0%}): "
        f"{manual_count}/{total_test} ({manual_count / total_test:.1%})"
    )

    _plot_training_history(history, stage1_epochs)
    _plot_confusion_matrix(cm)
    _plot_confidence_distribution(confidences, correct_mask)
    _plot_sample_predictions(sample_images, y_true[:16], y_pred[:16], confidences[:16])
    return metrics


def _plot_training_history(history: dict[str, list[float]], stage1_epochs: int) -> None:
    epochs = range(1, len(history["accuracy"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["accuracy"], label="Train Acc", marker="o", ms=3)
    axes[0].plot(epochs, history["val_accuracy"], label="Val Acc", marker="s", ms=3)
    axes[0].axvline(stage1_epochs + 0.5, color="gray", linestyle="--", label="Fine-tune Start")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["loss"], label="Train Loss", marker="o", ms=3)
    axes[1].plot(epochs, history["val_loss"], label="Val Loss", marker="s", ms=3)
    axes[1].axvline(stage1_epochs + 0.5, color="gray", linestyle="--", label="Fine-tune Start")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(EVAL_DIR / "training_history.png", dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(cm: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_marks = np.arange(len(CLASS_NAMES))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels([c.capitalize() for c in CLASS_NAMES], rotation=30, ha="right")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels([c.capitalize() for c in CLASS_NAMES])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Test Confusion Matrix (Banana Ripeness)")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(EVAL_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def _plot_confidence_distribution(
    confidences: np.ndarray, correct_mask: np.ndarray
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bins = np.linspace(0.25, 1.0, 26)
    ax.hist(
        confidences[correct_mask],
        bins=bins,
        alpha=0.7,
        label=f"Correct ({np.sum(correct_mask)})",
        color="#2ca02c",
    )
    if np.any(~correct_mask):
        ax.hist(
            confidences[~correct_mask],
            bins=bins,
            alpha=0.75,
            label=f"Incorrect ({np.sum(~correct_mask)})",
            color="#d62728",
        )
    ax.axvline(
        CONFIDENCE_THRESHOLD,
        color="black",
        linestyle="--",
        linewidth=1.8,
        label=f"Sorting Threshold ({CONFIDENCE_THRESHOLD:.0%})",
    )
    ax.set_title("Test Prediction Confidence vs 80% Sorting Threshold")
    ax.set_xlabel("Predicted Confidence")
    ax.set_ylabel("Image Count")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(EVAL_DIR / "confidence_distribution.png", dpi=150)
    plt.close(fig)


def _plot_sample_predictions(
    images: list[np.ndarray],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
) -> None:
    count = min(16, len(images))
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for idx, ax in enumerate(axes.flat):
        ax.axis("off")
        if idx >= count:
            continue
        ax.imshow(images[idx])
        true_lbl = CLASS_NAMES[int(y_true[idx])]
        pred_lbl = CLASS_NAMES[int(y_pred[idx])]
        conf = float(confidences[idx])
        action = "AUTO SORT" if conf >= CONFIDENCE_THRESHOLD else "MANUAL CHECK"
        color = "#1b7837" if (true_lbl == pred_lbl and conf >= CONFIDENCE_THRESHOLD) else (
            "#d95f02" if conf < CONFIDENCE_THRESHOLD else "#b2182b"
        )
        ax.set_title(
            f"T:{true_lbl} | P:{pred_lbl}\n{conf:.1%} [{action}]",
            fontsize=9,
            color=color,
            fontweight="bold",
        )

    fig.suptitle("Sample Test Predictions & 80% Sorting Gate", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(EVAL_DIR / "sample_predictions.png", dpi=150)
    plt.close(fig)


def export_models(model: tf.keras.Model, metrics: dict) -> None:
    """Export SavedModel, TFLite, TensorFlow.js GraphModel, and metadata.json."""
    if SAVED_MODEL_DIR.exists():
        shutil.rmtree(SAVED_MODEL_DIR)

    print("\n--- Exporting SavedModel & TFLite ---")
    if hasattr(model, "export"):
        model.export(str(SAVED_MODEL_DIR))
    else:
        model.save(str(SAVED_MODEL_DIR), save_format="tf")

    converter = tf.lite.TFLiteConverter.from_saved_model(str(SAVED_MODEL_DIR))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    try:
        tflite_bytes = converter.convert()
    except Exception:
        converter = tf.lite.TFLiteConverter.from_saved_model(str(SAVED_MODEL_DIR))
        tflite_bytes = converter.convert()

    tflite_path = MODEL_DIR / "model.tflite"
    tflite_path.write_bytes(tflite_bytes)
    print(f"Saved TFLite model: {tflite_path} ({len(tflite_bytes) / (1024 * 1024):.2f} MB)")

    tfjs_dir = MODEL_DIR / "tfjs_model"
    if tfjs_dir.exists():
        shutil.rmtree(tfjs_dir)
    tfjs_converted = _convert_to_tfjs(SAVED_MODEL_DIR, tfjs_dir)

    metadata = {
        "modelName": "banana-ripeness-mobilenetv2",
        "fruit": "banana",
        "dataset": DATASET_REPO,
        "labels": CLASS_NAMES,
        "displayLabels": DISPLAY_LABELS,
        "imageSize": IMAGE_SIZE,
        "channels": 3,
        "inputColorOrder": "RGB",
        "inputRange": [0, 255],
        "normalization": "built_in_mobilenetv2_neg1_to_1",
        "confidenceThreshold": CONFIDENCE_THRESHOLD,
        "uncertainMessage": "Manual Checking Required",
        "tfjsFormat": "graph_model" if tfjs_converted else "conversion_pending",
        "testAccuracy": metrics["overallAccuracy"],
        "acceptedAccuracyAt80": metrics["thresholdAnalysis"]["acceptedAccuracy"],
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved metadata: {MODEL_DIR / 'metadata.json'}")


def _convert_to_tfjs(saved_model_dir: Path, tfjs_dir: Path) -> bool:
    """Convert SavedModel to TFJS GraphModel, using an isolated venv if needed."""
    def run_converter(executable: str) -> bool:
        cmd = [
            executable,
            "--input_format=tf_saved_model",
            "--output_format=tfjs_graph_model",
            str(saved_model_dir),
            str(tfjs_dir),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and (tfjs_dir / "model.json").is_file():
            json.loads((tfjs_dir / "model.json").read_text())
            return True
        print(f"TFJS converter attempt failed ({executable}):\n{res.stderr[-1000:]}")
        return False

    existing = shutil.which("tensorflowjs_converter")
    if existing and run_converter(existing):
        _print_dir_files(tfjs_dir)
        return True

    print("Installing tensorflowjs in isolated /tmp/tfjs_venv for clean conversion...")
    venv_dir = Path("/tmp/tfjs_venv")
    if not venv_dir.exists():
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
    pip_bin = str(venv_dir / "bin" / "pip")
    conv_bin = str(venv_dir / "bin" / "tensorflowjs_converter")
    install_res = subprocess.run(
        [pip_bin, "install", "-q", "tensorflowjs"],
        capture_output=True,
        text=True,
    )
    if install_res.returncode != 0:
        print(f"Isolated pip install tensorflowjs failed:\n{install_res.stderr[-1000:]}")
        return False

    if run_converter(conv_bin):
        _print_dir_files(tfjs_dir)
        return True
    return False


def _print_dir_files(directory: Path) -> None:
    print(f"Generated TFJS files in {directory}:")
    for p in sorted(directory.iterdir()):
        print(f"  {p.name} ({p.stat().st_size / 1024:.1f} KB)")


def package_artifacts() -> None:
    """Archive model/ and evaluation/ into /content/fruit_ripeness_artifacts.zip."""
    zip_file = shutil.make_archive(
        str(ZIP_OUTPUT_BASE), "zip", root_dir=str(ARTIFACTS_DIR)
    )
    size_mb = Path(zip_file).stat().st_size / (1024 * 1024)
    print(f"\nPackaged artifacts: {zip_file} ({size_mb:.2f} MB)")
    with zipfile.ZipFile(zip_file, "r") as zf:
        for info in zf.infolist():
            print(f"  {info.filename} ({info.file_size / 1024:.1f} KB)")


def main() -> None:
    setup_environment()
    dataset_root = download_and_extract_dataset()
    counts = clean_and_audit_dataset(dataset_root)
    class_weights = compute_class_weights(counts["train"])
    train_ds, val_ds, test_ds = build_datasets(dataset_root)

    model, backbone = build_model()
    best_model, history, stage1_epochs = train_two_stage(
        model, backbone, train_ds, val_ds, class_weights
    )
    metrics = evaluate_and_plot(best_model, test_ds, history, stage1_epochs, counts)
    export_models(best_model, metrics)
    package_artifacts()


if __name__ == "__main__":
    main()
