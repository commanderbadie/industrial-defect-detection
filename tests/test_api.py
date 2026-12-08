import base64
import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import api
from api import initialize_history_database, read_inspection_history, record_inspection


def image_bytes(color: tuple[int, int, int] = (20, 40, 60)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_sqlite_history_stores_timestamp_category_score_and_decision(tmp_path: Path) -> None:
    database_path = tmp_path / "history.sqlite3"
    initialize_history_database(database_path)

    record = record_inspection(
        database_path,
        "bottle",
        12.5,
        "REVIEW",
        timestamp="2026-12-08T00:00:00+00:00",
    )
    history = read_inspection_history(database_path)

    assert record.id == history[0].id
    assert record.timestamp == "2026-12-08T00:00:00+00:00"
    assert record.category == "bottle"
    assert record.anomaly_score == 12.5
    assert record.decision == "REVIEW"
    database_path.unlink()


def test_inspect_endpoint_returns_prediction_and_records_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database_path = tmp_path / "history.sqlite3"
    checkpoint_path = tmp_path / "bottle.ckpt"
    checkpoint_path.touch()
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        '{"category":"bottle","threshold_selection":'
        '{"validation_image_threshold":9.2,'
        '"thresholds_selected_without_test_labels":true}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(api, "DATABASE_PATH", database_path)
    monkeypatch.setattr(api, "CHECKPOINT_PATH", checkpoint_path)
    monkeypatch.setattr(api, "METRICS_PATH", metrics_path)
    monkeypatch.setattr(
        api,
        "inspect_image",
        lambda image, checkpoint: (10.0, np.arange(12, dtype=np.float32).reshape(3, 4)),
    )

    with TestClient(api.app) as client:
        response = client.post(
            "/inspect",
            files={"file": ("sample.png", image_bytes(), "image/png")},
        )
        history_response = client.get("/history")

    assert response.status_code == 200
    result = response.json()
    assert result["category"] == "bottle"
    assert result["anomaly_score"] == 10.0
    assert result["inference_seconds"] >= 0
    assert result["result"] == "Anomalous"
    assert result["decision"] == "REVIEW"
    assert result["threshold"] == 9.2
    assert result["timestamp"]
    heatmap = Image.open(io.BytesIO(base64.b64decode(result["heatmap_png_base64"])))
    assert heatmap.size == (8, 6)

    assert history_response.status_code == 200
    assert len(history_response.json()) == 1
    assert history_response.json()[0]["decision"] == "REVIEW"
    assert history_response.json()[0]["category"] == "bottle"


@pytest.mark.parametrize(
    "category",
    [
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
    ],
)
def test_category_selection_uses_its_checkpoint_threshold_and_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    category: str,
) -> None:
    database_path = tmp_path / "history.sqlite3"
    checkpoint_path = tmp_path / f"{category}.ckpt"
    checkpoint_path.touch()
    metrics_path = tmp_path / f"{category}.json"
    metrics_path.write_text(
        f'{{"category":"{category}","threshold_selection":'
        '{"validation_image_threshold":3.5,'
        '"thresholds_selected_without_test_labels":true}}',
        encoding="utf-8",
    )
    prefix = f"PATCHCORE_{category.upper()}"
    monkeypatch.setenv(f"{prefix}_CHECKPOINT", str(checkpoint_path))
    monkeypatch.setenv(f"{prefix}_METRICS", str(metrics_path))
    monkeypatch.setattr(api, "DATABASE_PATH", database_path)
    inference_checkpoints: list[Path] = []

    def fake_inspect(image: Image.Image, checkpoint: Path) -> tuple[float, np.ndarray]:
        inference_checkpoints.append(checkpoint)
        return 4.0, np.arange(12, dtype=np.float32).reshape(3, 4)

    monkeypatch.setattr(api, "inspect_image", fake_inspect)

    with TestClient(api.app) as client:
        response = client.post(
            "/inspect",
            data={"category": category},
            files={"file": ("sample.png", image_bytes(), "image/png")},
        )
        history_response = client.get("/history")

    assert response.status_code == 200
    result = response.json()
    assert result["category"] == category
    assert result["threshold"] == 3.5
    assert result["decision"] == "REVIEW"
    assert inference_checkpoints == [checkpoint_path]
    assert history_response.json()[0]["category"] == category


def test_inspect_endpoint_rejects_unsupported_category(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "DATABASE_PATH", tmp_path / "history.sqlite3")

    with TestClient(api.app) as client:
        response = client.post(
            "/inspect",
            data={"category": "steel"},
            files={"file": ("sample.png", image_bytes(), "image/png")},
        )

    assert response.status_code == 422
    assert "Unsupported MVTec category" in response.json()["detail"]
    assert read_inspection_history(api.DATABASE_PATH) == []


def test_inspect_endpoint_rejects_missing_category_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "DATABASE_PATH", tmp_path / "history.sqlite3")
    monkeypatch.setenv("PATCHCORE_WOOD_CHECKPOINT", str(tmp_path / "missing.ckpt"))

    with TestClient(api.app) as client:
        response = client.post(
            "/inspect",
            data={"category": "wood"},
            files={"file": ("sample.png", image_bytes(), "image/png")},
        )

    assert response.status_code == 503
    assert "wood" in response.json()["detail"]
    assert read_inspection_history(api.DATABASE_PATH) == []


def test_inspect_endpoint_rejects_non_images(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "DATABASE_PATH", tmp_path / "history.sqlite3")

    with TestClient(api.app) as client:
        response = client.post(
            "/inspect",
            files={"file": ("not-image.png", b"not an image", "image/png")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is not a valid image."
    assert read_inspection_history(api.DATABASE_PATH) == []


def test_inspect_endpoint_enforces_upload_size_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(api, "DATABASE_PATH", tmp_path / "history.sqlite3")

    with TestClient(api.app) as client:
        response = client.post(
            "/inspect",
            files={"file": ("large.png", b"x" * (api.MAX_UPLOAD_BYTES + 1), "image/png")},
        )

    assert response.status_code == 413
    assert read_inspection_history(api.DATABASE_PATH) == []


def test_history_limit_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "DATABASE_PATH", tmp_path / "history.sqlite3")

    with TestClient(api.app) as client:
        assert client.get("/history?limit=0").status_code == 422
        assert client.get("/history?limit=501").status_code == 422
