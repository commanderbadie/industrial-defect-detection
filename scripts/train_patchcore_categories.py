from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import anomalib
import numpy as np
import torch
from anomalib.data import MVTecAD
from anomalib.data.utils import TestSplitMode, ValSplitMode
from anomalib.engine import Engine
from anomalib.models import Patchcore
from anomalib.pre_processing import PreProcessor
from lightning.pytorch import seed_everything
from sklearn.metrics import roc_auc_score
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import Compose, Normalize, Resize


ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = (
    "cable",
    "wood",
    "hazelnut",
    "grid",
    "capsule",
    "carpet",
    "metal_nut",
    "tile",
    "pill",
    "leather",
)
IMAGE_SIZE = 128
VALIDATION_RATIO = 0.2
BATCH_SIZE = 8
SEED = 42


def build_model() -> Patchcore:
    transform = Compose(
        [
            Resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
            Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ],
    )
    return Patchcore(
        backbone="resnet18",
        layers=("layer2", "layer3"),
        pre_trained=True,
        coreset_sampling_ratio=0.01,
        num_neighbors=9,
        pre_processor=PreProcessor(transform=transform),
    )


def predict_batches(engine: Engine, model: Patchcore, dataloader: Any) -> tuple[list[float], list[bool], int]:
    predictions = engine.predict(
        model=model,
        dataloaders=dataloader,
        return_predictions=True,
    )
    if not predictions:
        raise RuntimeError("PatchCore returned no predictions for a dataset split.")

    scores: list[float] = []
    labels: list[bool] = []
    sample_count = 0
    for batch in predictions:
        batch_scores = batch.pred_score.detach().cpu().numpy().reshape(-1)
        batch_labels = batch.gt_label.detach().cpu().numpy().reshape(-1).astype(bool)
        if batch_scores.size != batch_labels.size:
            raise ValueError("Prediction scores and labels have different lengths.")
        if not np.isfinite(batch_scores).all():
            raise ValueError("PatchCore returned a non-finite anomaly score.")
        scores.extend(float(score) for score in batch_scores)
        labels.extend(bool(label) for label in batch_labels)
        sample_count += len(batch_scores)
    if sample_count != len(scores) or sample_count != len(labels):
        raise ValueError("PatchCore prediction output is incomplete.")
    return scores, labels, sample_count


def summarize_test(scores: list[float], labels: list[bool], threshold: float) -> dict[str, Any]:
    truth = np.asarray(labels, dtype=bool)
    values = np.asarray(scores, dtype=np.float64)
    predicted = values > threshold
    true_positive = int(np.count_nonzero(predicted & truth))
    false_positive = int(np.count_nonzero(predicted & ~truth))
    false_negative = int(np.count_nonzero(~predicted & truth))
    true_negative = int(np.count_nonzero(~predicted & ~truth))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    if len(set(labels)) != 2:
        raise ValueError("The test split must contain normal and anomalous images to calculate AUROC.")
    return {
        "image_count": len(scores),
        "normal_images": int(np.count_nonzero(~truth)),
        "anomalous_images": int(np.count_nonzero(truth)),
        "image_auroc": float(roc_auc_score(truth, values)),
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def update_manifest(category: str, checkpoint_path: Path, metrics_path: Path, threshold: float) -> None:
    manifest_path = ROOT / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    categories = manifest.setdefault("additional_categories", {})
    categories[category] = {
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "metrics": str(metrics_path.relative_to(ROOT)),
        "image_threshold": threshold,
        "threshold_selected_without_test_labels": True,
    }
    temporary_path = manifest_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary_path.replace(manifest_path)


def train_category(category: str, seed: int = SEED) -> dict[str, Any]:
    data_root = ROOT / "data" / "mvtec_ad"
    category_root = data_root / category
    if not (category_root / "train" / "good").is_dir():
        raise FileNotFoundError(f"Missing normal training images: {category_root / 'train' / 'good'}")

    seed_everything(seed, workers=True)
    datamodule = MVTecAD(
        root=data_root,
        category=category,
        train_batch_size=BATCH_SIZE,
        eval_batch_size=BATCH_SIZE,
        num_workers=0,
        test_split_mode=TestSplitMode.FROM_DIR,
        val_split_mode=ValSplitMode.FROM_TRAIN,
        val_split_ratio=VALIDATION_RATIO,
        seed=seed,
    )
    datamodule.setup("fit")
    training_labels = set(datamodule.train_data.samples["label"].astype(str))
    validation_labels = set(datamodule.val_data.samples["label"].astype(str))
    if training_labels != {"good"} or validation_labels != {"good"}:
        raise ValueError("Training and validation splits must contain normal images only.")

    model = build_model()
    output_directory = ROOT / "results" / category / "train"
    engine = Engine(
        default_root_dir=output_directory,
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
    )
    started = time.perf_counter()
    engine.fit(model=model, datamodule=datamodule)
    engine_train_call_seconds = time.perf_counter() - started

    checkpoint_path = ROOT / "models" / f"{category}_patchcore.ckpt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    engine.trainer.save_checkpoint(str(checkpoint_path))

    validation_scores, validation_labels, validation_count = predict_batches(
        engine,
        model,
        datamodule.val_dataloader(),
    )
    if not validation_labels or any(validation_labels):
        raise ValueError("Validation threshold calibration requires only held-out normal images.")
    threshold = max(validation_scores)

    datamodule.setup("test")
    test_scores, test_labels, test_count = predict_batches(
        engine,
        model,
        datamodule.test_dataloader(),
    )
    if test_count != len(datamodule.test_data):
        raise ValueError("PatchCore did not evaluate every image in the test split.")
    test_metrics = summarize_test(test_scores, test_labels, threshold)

    checkpoint_digest = sha256_file(checkpoint_path)
    metrics = {
        "category": category,
        "model": {
            "backbone": "resnet18",
            "layers": ["layer2", "layer3"],
            "input_size": IMAGE_SIZE,
            "coreset_sampling_ratio": 0.01,
            "num_neighbors": 9,
        },
        "training": {
            "normal_training_images": len(datamodule.train_data),
            "seed": seed,
            "engine_train_call_seconds_cpu": engine_train_call_seconds,
            "anomalib_version": anomalib.__version__,
            "torch_version": torch.__version__,
            "validation_split_ratio": VALIDATION_RATIO,
            "validation_images": validation_count,
        },
        "threshold_selection": {
            "method": "maximum anomaly score among held-out normal training images",
            "validation_image_threshold": threshold,
            "thresholds_selected_without_test_labels": True,
        },
        "test": test_metrics,
        "checkpoint": {
            "path": str(checkpoint_path.relative_to(ROOT)),
            "sha256": checkpoint_digest,
        },
    }
    metrics_path = ROOT / "metrics" / f"{category}_patchcore_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    update_manifest(category, checkpoint_path, metrics_path, threshold)
    return {
        "category": category,
        "engine_train_call_seconds_cpu": engine_train_call_seconds,
        "train_normal_images": len(datamodule.train_data),
        "validation_normal_images": validation_count,
        "test": test_metrics,
        "checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "metrics": str(metrics_path.relative_to(ROOT)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train PatchCore models for the selected MVTec categories."
    )
    parser.add_argument(
        "categories",
        nargs="+",
        choices=CATEGORIES,
        help="Categories with available training data (bottle is retained from its existing checkpoint).",
    )
    arguments = parser.parse_args()
    results = [train_category(category) for category in arguments.categories]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
