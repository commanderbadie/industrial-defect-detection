from pathlib import Path
import base64
import io
import sys
import threading
import types
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

import app
from app import (
    capture_webcam_frame,
    request_direct_inspection,
    request_inspection_history,
    request_inspection,
    run_inspection,
)
from inspection import (
    CATEGORY_LABELS,
    DEFAULT_METRICS,
    ROOT,
    SUPPORTED_CATEGORIES,
    category_artifacts,
    classify_score,
    extract_prediction,
    inspect_image,
    load_threshold,
    make_heatmap_overlay,
)


def test_loads_only_a_persisted_numeric_threshold(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text('{"validation_threshold": 0.42}', encoding="utf-8")

    assert load_threshold(metrics_path) == 0.42
    assert load_threshold(tmp_path / "missing.json") is None


def test_loads_bottle_validation_threshold_from_step_9_metrics(tmp_path: Path) -> None:
    metrics_path = tmp_path / "bottle-metrics.json"
    metrics_path.write_text(
        '{"category":"bottle","threshold_selection":'
        '{"validation_image_threshold":9.238,"validation_pixel_threshold":8.64,'
        '"thresholds_selected_without_test_labels":true}}',
        encoding="utf-8",
    )

    assert load_threshold(metrics_path) == 9.238


def test_loads_bundled_bottle_threshold() -> None:
    assert load_threshold(ROOT / DEFAULT_METRICS) == pytest.approx(9.238036155700684)


def test_category_artifacts_resolve_to_distinct_models_and_metrics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for category in SUPPORTED_CATEGORIES:
        checkpoint, metrics = category_artifacts(category)
        assert checkpoint.name == f"{category}_patchcore.ckpt"
        assert metrics.name == f"{category}_patchcore_metrics.json"

    checkpoint_path = tmp_path / "cable.ckpt"
    metrics_path = tmp_path / "cable.json"
    monkeypatch.setenv("PATCHCORE_CABLE_CHECKPOINT", str(checkpoint_path))
    monkeypatch.setenv("PATCHCORE_CABLE_METRICS", str(metrics_path))
    assert category_artifacts("cable") == (checkpoint_path, metrics_path)


def test_category_artifacts_reject_unsupported_categories() -> None:
    with pytest.raises(ValueError, match="Unsupported MVTec category"):
        category_artifacts("steel")


@pytest.mark.parametrize(
    "category",
    (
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
    ),
)
def test_validation_threshold_is_bound_to_its_category(
    tmp_path: Path,
    category: str,
) -> None:
    metrics_path = tmp_path / f"{category}.json"
    metrics_path.write_text(
        f'{{"category":"{category}","threshold_selection":'
        '{"validation_image_threshold":2.5,'
        '"thresholds_selected_without_test_labels":true}}',
        encoding="utf-8",
    )

    assert load_threshold(metrics_path, category) == 2.5
    with pytest.raises(ValueError, match="not for the bottle category"):
        load_threshold(metrics_path, "bottle")


def test_rejects_unverified_step_9_threshold(tmp_path: Path) -> None:
    metrics_path = tmp_path / "unverified-metrics.json"
    metrics_path.write_text(
        '{"category":"bottle","threshold_selection":'
        '{"validation_image_threshold":9.238,'
        '"thresholds_selected_without_test_labels":false}}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="not safely calibrated"):
        load_threshold(metrics_path)


def test_rejects_ambiguous_or_invalid_thresholds(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_text(
        '{"threshold": 0.4, "validation_threshold": 0.5}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="exactly one"):
        load_threshold(metrics_path)

    metrics_path.write_text('{"threshold": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="finite, non-negative"):
        load_threshold(metrics_path)


def test_classification_is_conservative_without_threshold() -> None:
    assert classify_score(0.1, None) == ("Unclassified", "REVIEW")
    assert classify_score(0.4, 0.4) == ("Normal", "PASS")
    assert classify_score(0.4001, 0.4) == ("Anomalous", "REVIEW")


def test_extracts_patchcore_score_and_heatmap() -> None:
    prediction = SimpleNamespace(
        pred_score=np.array([0.75]),
        anomaly_map=np.ones((1, 1, 3, 4), dtype=np.float32),
    )

    score, anomaly_map = extract_prediction([prediction])

    assert score == 0.75
    assert anomaly_map.shape == (3, 4)


def test_heatmap_overlay_matches_uploaded_image_size() -> None:
    image = Image.new("RGB", (20, 10), color="white")
    overlay = make_heatmap_overlay(image, np.arange(12, dtype=np.float32).reshape(3, 4))

    assert overlay.size == image.size


def test_webcam_frame_is_rgb_and_camera_is_released(monkeypatch: pytest.MonkeyPatch) -> None:
    bgr_frame = np.array([[[10, 20, 30]]], dtype=np.uint8)
    camera = FakeCamera(bgr_frame)
    camera_indices: list[int] = []
    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.VideoCapture = lambda index: (camera_indices.append(index) or camera)
    fake_cv2.error = RuntimeError
    fake_cv2.COLOR_BGR2RGB = 1
    fake_cv2.cvtColor = lambda frame, code: frame[:, :, ::-1]
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    image = capture_webcam_frame(2)

    assert image.getpixel((0, 0)) == (30, 20, 10)
    assert camera.released
    assert camera_indices == [2]


@pytest.mark.parametrize(
    ("opened", "read_success"),
    [(False, False), (True, False)],
)
def test_webcam_capture_failures_release_camera(
    monkeypatch: pytest.MonkeyPatch,
    opened: bool,
    read_success: bool,
) -> None:
    camera = FakeCamera(np.zeros((1, 1, 3), dtype=np.uint8), opened, read_success)
    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.VideoCapture = lambda index: camera
    fake_cv2.error = RuntimeError
    fake_cv2.COLOR_BGR2RGB = 1
    fake_cv2.cvtColor = lambda frame, code: frame
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    with pytest.raises(RuntimeError, match="webcam"):
        capture_webcam_frame()

    assert camera.released


def test_webcam_image_uses_the_same_patchcore_inspection_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = Image.new("RGB", (4, 3), (30, 20, 10))
    checkpoint_path = tmp_path / "model.ckpt"
    checkpoint_path.write_bytes(b"test checkpoint")
    inference_calls: list[Image.Image] = []

    monkeypatch.setattr("inspection.load_model", lambda path, modified: object())

    def fake_predict(model: object, image_path: Path) -> tuple[float, np.ndarray]:
        with Image.open(image_path) as saved_image:
            inference_calls.append(saved_image.convert("RGB").copy())
        return 2.5, np.ones((2, 2), dtype=np.float32)

    monkeypatch.setattr("inspection.predict_image", fake_predict)

    score, anomaly_map = inspect_image(image, checkpoint_path)

    assert score == 2.5
    assert anomaly_map.shape == (2, 2)
    assert len(inference_calls) == 1
    assert inference_calls[0].size == image.size
    assert inference_calls[0].getpixel((0, 0)) == image.getpixel((0, 0))


def test_streamlit_sends_rgb_png_to_inference_api(monkeypatch: pytest.MonkeyPatch) -> None:
    image = Image.new("RGB", (4, 3), (30, 20, 10))
    calls: list[tuple[str, dict[str, tuple[str, bytes, str]], dict[str, str], int]] = []

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {
                "category": "cable",
                "anomaly_score": 1.0,
                "decision": "PASS",
                "heatmap_png_base64": "aGVhdG1hcA==",
                "inference_seconds": 0.05,
                "result": "Normal",
                "threshold": 0.5,
                "timestamp": "now",
            }

    def fake_post(
        url: str,
        files: dict[str, tuple[str, bytes, str]],
        data: dict[str, str],
        timeout: int,
    ) -> FakeResponse:
        calls.append((url, files, data, timeout))
        return FakeResponse()

    monkeypatch.setattr("app.requests.post", fake_post)
    result = request_inspection(image, "http://inference:8000/", "cable")

    assert result["decision"] == "PASS"
    assert calls[0][0] == "http://inference:8000/inspect"
    assert calls[0][1]["file"][0] == "inspection.png"
    assert calls[0][1]["file"][2] == "image/png"
    assert calls[0][2] == {"category": "cable"}
    assert calls[0][3] == 180
    with Image.open(io.BytesIO(calls[0][1]["file"][1])) as posted_image:
        assert posted_image.convert("RGB").getpixel((0, 0)) == image.getpixel((0, 0))


def test_direct_inference_uses_category_checkpoint_and_validation_threshold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = Image.new("RGB", (4, 3), (30, 20, 10))
    checkpoint_path = tmp_path / "bottle.ckpt"
    checkpoint_path.touch()
    metrics_path = tmp_path / "bottle.json"
    metrics_path.write_text(
        '{"category":"bottle","threshold_selection":'
        '{"validation_image_threshold":9.2,'
        '"thresholds_selected_without_test_labels":true}}',
        encoding="utf-8",
    )
    model = object()
    lock = threading.RLock()
    inference_calls: list[tuple[Image.Image, object]] = []
    monkeypatch.setattr(
        app,
        "category_artifacts",
        lambda category: (checkpoint_path, metrics_path),
    )
    monkeypatch.setattr(app, "load_streamlit_model", lambda path, modified: (model, lock))

    def fake_inference(actual_image: Image.Image, actual_model: object) -> tuple[float, np.ndarray]:
        inference_calls.append((actual_image, actual_model))
        return 10.0, np.arange(12, dtype=np.float32).reshape(3, 4)

    monkeypatch.setattr(app, "inspect_image_with_model", fake_inference)

    result = request_direct_inspection(image, "bottle")

    assert result["category"] == "bottle"
    assert result["anomaly_score"] == 10.0
    assert result["threshold"] == 9.2
    assert result["result"] == "Anomalous"
    assert result["decision"] == "REVIEW"
    assert inference_calls == [(image, model)]
    heatmap = Image.open(io.BytesIO(base64.b64decode(result["heatmap_png_base64"])))
    assert heatmap.size == image.size


def test_direct_inference_downloads_private_huggingface_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_checkpoint = tmp_path / "not-present.ckpt"
    downloaded_checkpoint = tmp_path / "bottle_patchcore.ckpt"
    downloaded_checkpoint.touch()
    metrics_path = tmp_path / "bottle.json"
    metrics_path.write_text(
        '{"category":"bottle","threshold_selection":'
        '{"validation_image_threshold":9.2,'
        '"thresholds_selected_without_test_labels":true}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        app,
        "category_artifacts",
        lambda category: (local_checkpoint, metrics_path),
    )
    monkeypatch.setenv("PATCHCORE_HF_REPO_ID", "owner/private-models")
    monkeypatch.setenv("PATCHCORE_HF_FILENAME", "models/bottle_patchcore.ckpt")
    monkeypatch.setenv("PATCHCORE_HF_REVISION", "a" * 40)
    monkeypatch.setenv("PATCHCORE_HF_TOKEN", "test-read-only-token")
    download_calls: list[tuple[str, str, str, str | None]] = []

    def fake_download(
        repo_id: str,
        filename: str,
        revision: str,
        token: str | None,
    ) -> str:
        download_calls.append((repo_id, filename, revision, token))
        return str(downloaded_checkpoint)

    monkeypatch.setattr(app, "download_huggingface_checkpoint", fake_download)
    model = object()
    monkeypatch.setattr(app, "load_streamlit_model", lambda path, modified: (model, threading.RLock()))
    monkeypatch.setattr(
        app,
        "inspect_image_with_model",
        lambda image, loaded_model: (5.0, np.ones((2, 2), dtype=np.float32)),
    )

    result = request_direct_inspection(Image.new("RGB", (4, 3)), "bottle")

    assert download_calls == [
        ("owner/private-models", "models/bottle_patchcore.ckpt", "a" * 40, "test-read-only-token"),
    ]
    assert result["decision"] == "PASS"
    assert result["threshold"] == 9.2


def test_run_inspection_keeps_local_api_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    image = Image.new("RGB", (2, 2))
    expected = {"decision": "PASS"}
    calls: list[tuple[Image.Image, str, str]] = []
    monkeypatch.setattr(
        app,
        "request_inspection",
        lambda actual_image, api_url, category: (
            calls.append((actual_image, api_url, category)) or expected
        ),
    )

    result = run_inspection(image, "http://127.0.0.1:8000", "bottle", "api")

    assert result is expected
    assert calls == [(image, "http://127.0.0.1:8000", "bottle")]


def test_direct_inference_reports_missing_model_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_path = tmp_path / "missing.ckpt"
    metrics_path = tmp_path / "metrics.json"
    for key in ("PATCHCORE_HF_REPO_ID", "PATCHCORE_BOTTLE_HF_REPO_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(
        app,
        "category_artifacts",
        lambda category: (checkpoint_path, metrics_path),
    )

    with pytest.raises(RuntimeError, match="PATCHCORE_CHECKPOINT.*not included in Git"):
        request_direct_inspection(Image.new("RGB", (2, 2)), "bottle")


def test_webcam_frame_flows_through_the_api_upload_path(monkeypatch: pytest.MonkeyPatch) -> None:
    camera = FakeCamera(np.array([[[10, 20, 30]]], dtype=np.uint8))
    fake_cv2 = types.ModuleType("cv2")
    fake_cv2.VideoCapture = lambda index: camera
    fake_cv2.error = RuntimeError
    fake_cv2.COLOR_BGR2RGB = 1
    fake_cv2.cvtColor = lambda frame, code: frame[:, :, ::-1]
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    uploaded_pixels: list[tuple[int, int, int]] = []

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {
                "category": "bottle",
                "anomaly_score": 1.0,
                "decision": "PASS",
                "heatmap_png_base64": "aGVhdG1hcA==",
                "inference_seconds": 0.05,
                "result": "Normal",
                "threshold": 0.5,
                "timestamp": "now",
            }

    def fake_post(
        url: str,
        files: dict[str, tuple[str, bytes, str]],
        data: dict[str, str],
        timeout: int,
    ) -> FakeResponse:
        with Image.open(io.BytesIO(files["file"][1])) as posted_image:
            uploaded_pixels.append(posted_image.convert("RGB").getpixel((0, 0)))
        return FakeResponse()

    monkeypatch.setattr("app.requests.post", fake_post)
    captured_image = capture_webcam_frame()
    request_inspection(captured_image, "http://inference:8000")

    assert uploaded_pixels == [(30, 20, 10)]
    assert camera.released


def test_streamlit_can_fetch_inspection_history(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> list[dict[str, object]]:
            return [{"timestamp": "now", "category": "bottle", "decision": "PASS"}]

    calls: list[str] = []
    monkeypatch.setattr(
        "app.requests.get",
        lambda url, timeout: (calls.append(url) or FakeResponse()),
    )

    history = request_inspection_history("http://inference:8000/")

    assert calls == ["http://inference:8000/history"]
    assert history[0]["decision"] == "PASS"


def test_dashboard_smoke() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(str(app_path)).run()

    assert not app.exception
    assert app.title[0].value == "MVTec surface inspection"
    assert app.selectbox[0].value == "bottle"
    assert app.selectbox[0].options == list(CATEGORY_LABELS.values())
    assert len(app.tabs) == 3
    assert [tab.label for tab in app.tabs] == ["Upload image", "Webcam", "History"]


def test_direct_dashboard_exposes_browser_camera_and_history_limitations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app.st.secrets, "load_if_toml_exists", lambda: False)
    monkeypatch.setenv("INSPECTION_MODE", "direct")
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    dashboard = AppTest.from_file(str(app_path)).run()

    assert not dashboard.exception
    assert len(dashboard.get("camera_input")) == 1
    assert any("does not write SQLite history" in item.value for item in dashboard.info)


def test_direct_dashboard_reads_mode_from_streamlit_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("INSPECTION_MODE", raising=False)

    def load_test_secrets() -> bool:
        monkeypatch.setenv("INSPECTION_MODE", "direct")
        return True

    monkeypatch.setattr(app.st.secrets, "load_if_toml_exists", load_test_secrets)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    dashboard = AppTest.from_file(str(app_path)).run()

    assert not dashboard.exception
    assert any("in-process PatchCore model" in caption.value for caption in dashboard.caption)


class FakeCamera:
    def __init__(
        self,
        frame: np.ndarray,
        opened: bool = True,
        read_success: bool = True,
    ) -> None:
        self.frame = frame
        self.opened = opened
        self.read_success = read_success
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self.read_success, self.frame if self.read_success else None

    def release(self) -> None:
        self.released = True
