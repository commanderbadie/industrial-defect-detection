from __future__ import annotations

import json
import math
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parent
DEFAULT_CATEGORY = "bottle"
SUPPORTED_CATEGORIES = (
    "bottle",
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
CATEGORY_LABELS = {
    "bottle": "Bottle",
    "cable": "Cable",
    "wood": "Wood",
    "hazelnut": "Hazelnut",
    "grid": "Grid",
    "capsule": "Capsule",
    "carpet": "Carpet",
    "metal_nut": "Metal nut",
    "tile": "Tile",
    "pill": "Pill",
    "leather": "Leather",
}
DEFAULT_CHECKPOINT = Path("models") / "bottle_patchcore.ckpt"
DEFAULT_METRICS = Path("metrics") / "bottle_patchcore_metrics.json"
THRESHOLD_KEYS = ("validation_threshold", "image_threshold", "threshold")


def configured_path(environment_variable: str, default: Path) -> Path:
    value = Path(os.environ.get(environment_variable, str(default))).expanduser()
    return value if value.is_absolute() else ROOT / value


def category_artifacts(category: str) -> tuple[Path, Path]:
    if category not in SUPPORTED_CATEGORIES:
        raise ValueError(f"Unsupported MVTec category: {category}")

    if category == DEFAULT_CATEGORY:
        checkpoint_default = DEFAULT_CHECKPOINT
        metrics_default = DEFAULT_METRICS
        checkpoint_variable = "PATCHCORE_CHECKPOINT"
        metrics_variable = "PATCHCORE_METRICS"
    else:
        prefix = f"PATCHCORE_{category.upper()}"
        checkpoint_default = Path("models") / f"{category}_patchcore.ckpt"
        metrics_default = Path("metrics") / f"{category}_patchcore_metrics.json"
        checkpoint_variable = f"{prefix}_CHECKPOINT"
        metrics_variable = f"{prefix}_METRICS"

    return (
        configured_path(checkpoint_variable, checkpoint_default),
        configured_path(metrics_variable, metrics_default),
    )


def load_threshold(metrics_path: Path, category: str = DEFAULT_CATEGORY) -> float | None:
    if category not in SUPPORTED_CATEGORIES:
        raise ValueError(f"Unsupported MVTec category: {category}")
    if not metrics_path.is_file():
        return None

    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read persisted metrics: {error}") from error

    if not isinstance(metrics, dict):
        raise ValueError("Persisted metrics must be a JSON object.")
    metric_category = metrics.get("category")
    if metric_category != category and not (
        category == DEFAULT_CATEGORY and metric_category is None
    ):
        raise ValueError(f"Persisted metrics are not for the {category} category.")

    sources = [metrics]
    nested_metrics = metrics.get("metrics")
    if isinstance(nested_metrics, dict):
        sources.append(nested_metrics)

    candidates = [
        (key, source[key])
        for source in sources
        for key in THRESHOLD_KEYS
        if key in source
    ]
    threshold_selection = metrics.get("threshold_selection")
    if isinstance(threshold_selection, dict) and "validation_image_threshold" in threshold_selection:
        if threshold_selection.get("thresholds_selected_without_test_labels") is not True:
            raise ValueError("The persisted image threshold was not safely calibrated.")
        candidates.append(
            ("validation_image_threshold", threshold_selection["validation_image_threshold"]),
        )
    if len(candidates) != 1:
        raise ValueError(
            "Persisted metrics must contain exactly one numeric image threshold "
            "named validation_threshold, image_threshold, threshold, or "
            "threshold_selection.validation_image_threshold."
        )

    key, value = candidates[0]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Persisted {key} must be a finite, non-negative number.")
    try:
        threshold = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"Persisted {key} must be a finite, non-negative number.") from error
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError(f"Persisted {key} must be a finite, non-negative number.")
    return threshold


def classify_score(score: float, threshold: float | None) -> tuple[str, str]:
    if not math.isfinite(score):
        raise ValueError("The model returned a non-finite anomaly score.")
    if threshold is None:
        return "Unclassified", "REVIEW"
    if score > threshold:
        return "Anomalous", "REVIEW"
    return "Normal", "PASS"


def extract_prediction(predictions: Any) -> tuple[float, np.ndarray]:
    while isinstance(predictions, (list, tuple)):
        if not predictions:
            raise ValueError("PatchCore returned no predictions.")
        predictions = predictions[0]

    score = getattr(predictions, "pred_score", None)
    anomaly_map = getattr(predictions, "anomaly_map", None)
    if score is None or anomaly_map is None:
        raise ValueError("PatchCore output is missing pred_score or anomaly_map.")

    if hasattr(score, "detach"):
        score = score.detach().cpu().numpy()
    if hasattr(anomaly_map, "detach"):
        anomaly_map = anomaly_map.detach().cpu().numpy()

    scores = np.asarray(score).reshape(-1)
    anomaly_map = np.asarray(anomaly_map).squeeze()
    if scores.size == 0 or not np.isfinite(scores[0]):
        raise ValueError("PatchCore returned an invalid anomaly score.")
    if anomaly_map.ndim != 2 or not np.isfinite(anomaly_map).all():
        raise ValueError("PatchCore returned an invalid anomaly map.")
    return float(scores[0]), anomaly_map


def make_heatmap_overlay(image: Image.Image, anomaly_map: np.ndarray) -> Image.Image:
    anomaly_map = np.asarray(anomaly_map, dtype=np.float32)
    low, high = float(anomaly_map.min()), float(anomaly_map.max())
    if high > low:
        normalized = (anomaly_map - low) / (high - low)
    else:
        normalized = np.zeros_like(anomaly_map)

    grayscale = Image.fromarray(np.uint8(normalized * 255)).resize(
        image.size,
        Image.Resampling.BILINEAR,
    )
    heatmap = ImageOps.colorize(grayscale, black="#00172d", white="#ff3b30")
    return Image.blend(image.convert("RGB"), heatmap, alpha=0.45)


@lru_cache(maxsize=len(SUPPORTED_CATEGORIES))
def load_model(checkpoint_path: str, checkpoint_mtime_ns: int) -> Any:
    del checkpoint_mtime_ns
    from anomalib.models import Patchcore

    return Patchcore.load_from_checkpoint(checkpoint_path, map_location="cpu")


def predict_image(model: Any, image_path: Path) -> tuple[float, np.ndarray]:
    from anomalib.engine import Engine

    predictions = Engine().predict(
        model=model,
        data_path=image_path,
        return_predictions=True,
    )
    return extract_prediction(predictions)


def inspect_image(
    image: Image.Image,
    checkpoint_path: Path,
) -> tuple[float, np.ndarray]:
    checkpoint_mtime_ns = checkpoint_path.stat().st_mtime_ns
    model = load_model(str(checkpoint_path), checkpoint_mtime_ns)
    return inspect_image_with_model(image, model)


def inspect_image_with_model(image: Image.Image, model: Any) -> tuple[float, np.ndarray]:
    with tempfile.TemporaryDirectory(prefix="bottle-inspection-") as directory:
        temporary_image = Path(directory) / "upload.png"
        image.convert("RGB").save(temporary_image, format="PNG")
        score, anomaly_map = predict_image(model, temporary_image)
    return score, anomaly_map
