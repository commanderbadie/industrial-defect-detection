from __future__ import annotations

import base64
import io
import math
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import streamlit as st
from PIL import Image

from inspection import (
    CATEGORY_LABELS,
    DEFAULT_CATEGORY,
    SUPPORTED_CATEGORIES,
    category_artifacts,
    classify_score,
    inspect_image_with_model,
    load_model,
    load_threshold,
    make_heatmap_overlay,
)

DEFAULT_API_URL = "http://127.0.0.1:8000"
INSPECTION_MODES = ("api", "direct")


@st.cache_resource(show_spinner="Loading PatchCore model...")
def load_streamlit_model(checkpoint_path: str, checkpoint_mtime_ns: int) -> tuple[Any, Any]:
    model = load_model(checkpoint_path, checkpoint_mtime_ns)
    return model, threading.RLock()


def checkpoint_hub_setting(category: str, name: str, default: str | None = None) -> str | None:
    category_value = os.environ.get(f"PATCHCORE_{category.upper()}_HF_{name}")
    if category_value is not None:
        return category_value
    return os.environ.get(f"PATCHCORE_HF_{name}", default)


@st.cache_resource(show_spinner=False)
def download_huggingface_checkpoint(
    repo_id: str,
    filename: str,
    revision: str,
    token: str | None,
) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        token=token,
    )


def resolve_checkpoint_path(category: str, checkpoint_path: Path) -> Path:
    if checkpoint_path.is_file():
        return checkpoint_path

    repo_id = checkpoint_hub_setting(category, "REPO_ID")
    if not repo_id:
        checkpoint_setting = (
            "PATCHCORE_CHECKPOINT"
            if category == DEFAULT_CATEGORY
            else f"PATCHCORE_{category.upper()}_CHECKPOINT"
        )
        raise RuntimeError(
            f"PatchCore checkpoint for '{category}' is missing at {checkpoint_path}. "
            f"Set {checkpoint_setting} to a runtime file or configure PATCHCORE_HF_REPO_ID "
            "to download it from your private Hugging Face model repository; "
            "model weights are not included in Git."
        )

    filename = checkpoint_hub_setting(
        category,
        "FILENAME",
        str(Path("models") / f"{category}_patchcore.ckpt"),
    )
    revision = checkpoint_hub_setting(category, "REVISION", "main")
    if filename is None or not filename.strip():
        raise RuntimeError("PATCHCORE_HF_FILENAME must identify a checkpoint file.")
    if revision is None or not revision.strip():
        raise RuntimeError("PATCHCORE_HF_REVISION must identify a repository revision.")
    token = os.environ.get("PATCHCORE_HF_TOKEN")
    try:
        downloaded_path = Path(download_huggingface_checkpoint(repo_id, filename, revision, token))
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"Could not retrieve the '{category}' checkpoint from the configured Hugging Face "
            "repository. Check its repository ID, filename, revision, and read-only "
            "PATCHCORE_HF_TOKEN in Streamlit Secrets."
        ) from error

    if not downloaded_path.is_file():
        raise RuntimeError(
            f"Hugging Face did not provide a checkpoint file for '{category}' at {downloaded_path}.",
        )
    return downloaded_path


def request_direct_inspection(
    image: Image.Image,
    category: str = DEFAULT_CATEGORY,
) -> dict[str, object]:
    checkpoint_path, metrics_path = category_artifacts(category)
    checkpoint_path = resolve_checkpoint_path(category, checkpoint_path)

    threshold_error = None
    try:
        threshold = load_threshold(metrics_path, category)
    except ValueError as error:
        threshold = None
        threshold_error = str(error)

    inference_started = time.perf_counter()
    model, inference_lock = load_streamlit_model(
        str(checkpoint_path),
        checkpoint_path.stat().st_mtime_ns,
    )
    with inference_lock:
        anomaly_score, anomaly_map = inspect_image_with_model(image, model)
    inference_seconds = time.perf_counter() - inference_started

    result, decision = classify_score(anomaly_score, threshold)
    heatmap_buffer = io.BytesIO()
    make_heatmap_overlay(image, anomaly_map).save(heatmap_buffer, format="PNG")
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "category": category,
        "anomaly_score": anomaly_score,
        "inference_seconds": inference_seconds,
        "result": result,
        "decision": decision,
        "threshold": threshold,
        "threshold_error": threshold_error,
        "heatmap_png_base64": base64.b64encode(heatmap_buffer.getvalue()).decode("ascii"),
    }


def capture_webcam_frame(camera_index: int = 0) -> Image.Image:
    import cv2

    camera = None
    try:
        camera = cv2.VideoCapture(camera_index)
        if not camera.isOpened():
            raise RuntimeError(f"Could not open webcam {camera_index}.")
        success, frame = camera.read()
        if not success or frame is None:
            raise RuntimeError(f"Could not capture a frame from webcam {camera_index}.")
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb_frame)
    except cv2.error as error:
        raise RuntimeError(f"Could not capture a frame from webcam {camera_index}: {error}") from error
    finally:
        if camera is not None:
            camera.release()


def request_inspection(
    image: Image.Image,
    api_url: str = DEFAULT_API_URL,
    category: str = DEFAULT_CATEGORY,
) -> dict[str, object]:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    response = requests.post(
        f"{api_url.rstrip('/')}/inspect",
        files={"file": ("inspection.png", buffer.getvalue(), "image/png")},
        data={"category": category},
        timeout=180,
    )
    try:
        response.raise_for_status()
    except requests.RequestException as error:
        detail = "Inference service request failed."
        try:
            error_body = response.json()
            response_detail = error_body.get("detail") if isinstance(error_body, dict) else None
            if isinstance(response_detail, str):
                detail = response_detail
        except ValueError:
            pass
        raise RuntimeError(detail) from error
    result = response.json()
    if not isinstance(result, dict):
        raise RuntimeError("Inference service returned an invalid response.")
    if not {
        "anomaly_score",
        "category",
        "decision",
        "heatmap_png_base64",
        "inference_seconds",
        "result",
        "threshold",
        "timestamp",
    }.issubset(result):
        raise RuntimeError("Inference service returned an incomplete inspection result.")
    if result["category"] != category:
        raise RuntimeError("Inference service returned a result for a different category.")
    if (
        isinstance(result["anomaly_score"], bool)
        or not isinstance(result["anomaly_score"], (int, float))
        or not math.isfinite(result["anomaly_score"])
        or result["decision"] not in ("PASS", "REVIEW")
        or not isinstance(result["heatmap_png_base64"], str)
    ):
        raise RuntimeError("Inference service returned invalid inspection data.")
    return result


def run_inspection(
    image: Image.Image,
    api_url: str,
    category: str,
    mode: str,
) -> dict[str, object]:
    if mode == "direct":
        return request_direct_inspection(image, category)
    if mode == "api":
        return request_inspection(image, api_url, category)
    raise ValueError(f"INSPECTION_MODE must be one of: {', '.join(INSPECTION_MODES)}.")


def request_inspection_history(api_url: str = DEFAULT_API_URL) -> list[dict[str, object]]:
    response = requests.get(f"{api_url.rstrip('/')}/history", timeout=15)
    try:
        response.raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError("Could not load inspection history from the API.") from error
    records = response.json()
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise RuntimeError("Inference service returned invalid inspection history.")
    return records


def show_inspection(
    image: Image.Image,
    api_url: str,
    image_caption: str,
    category: str = DEFAULT_CATEGORY,
    mode: str = "api",
) -> None:
    try:
        spinner_text = (
            "Running PatchCore inference in Streamlit..."
            if mode == "direct"
            else "Sending image to PatchCore inference service..."
        )
        with st.spinner(spinner_text):
            result = run_inspection(image, api_url, category, mode)
    except (ImportError, OSError, requests.RequestException, RuntimeError, ValueError) as error:
        st.error(f"PatchCore inference failed: {error}")
        return

    image_column, results_column = st.columns(2)
    image_column.image(image, caption=image_caption, use_container_width=True)
    result_column, status_column = results_column.columns(2)
    result_column.metric("Result", str(result.get("result", "Unclassified")))
    result_column.metric("Anomaly score", f"{float(result['anomaly_score']):.4f}")
    status_column.metric("Inspection status", str(result["decision"]))
    st.caption(f"Inference time: {float(result['inference_seconds']):.3f} s")
    threshold_error = result.get("threshold_error")
    if isinstance(threshold_error, str):
        st.error(f"Validation threshold unavailable: {threshold_error}")
    threshold = result.get("threshold")
    if threshold is None:
        status_column.caption("No persisted validation threshold.")
    else:
        status_column.caption(f"Validation threshold: {float(threshold):.4f}")

    heatmap_bytes = base64.b64decode(str(result["heatmap_png_base64"]), validate=True)
    with Image.open(io.BytesIO(heatmap_bytes)) as heatmap:
        heatmap_image = heatmap.convert("RGB")
    st.image(
        heatmap_image,
        caption="Defect heatmap overlay",
        use_container_width=True,
    )


def main() -> None:
    st.set_page_config(page_title="MVTec inspection", page_icon="🔎", layout="wide")
    st.title("MVTec surface inspection")
    try:
        st.secrets.load_if_toml_exists()
        mode = os.environ.get("INSPECTION_MODE", "api").strip().lower()
        if mode not in INSPECTION_MODES:
            raise ValueError(
                f"INSPECTION_MODE must be one of: {', '.join(INSPECTION_MODES)}.",
            )
        api_url = os.environ.get("INSPECTION_API_URL", DEFAULT_API_URL)
    except (FileNotFoundError, ValueError) as error:
        st.error(f"Invalid deployment configuration: {error}")
        return

    category = st.selectbox(
        "MVTec category",
        SUPPORTED_CATEGORIES,
        format_func=CATEGORY_LABELS.__getitem__,
        key="inspection_category",
    )
    category_name = CATEGORY_LABELS[category].lower()
    if mode == "direct":
        st.caption(f"Inspect a {category_name} image with the in-process PatchCore model.")
    else:
        st.caption(f"Inspect a {category_name} image with the PatchCore service at `{api_url}`.")

    upload_tab, webcam_tab, history_tab = st.tabs(("Upload image", "Webcam", "History"))
    with upload_tab:
        uploaded_file = st.file_uploader(
            f"Upload a {category_name} image",
            type=("png", "jpg", "jpeg", "bmp"),
            key="inspection_upload",
        )
        if uploaded_file is not None:
            try:
                with Image.open(uploaded_file) as uploaded_image:
                    image = uploaded_image.convert("RGB")
            except (OSError, Image.DecompressionBombError) as error:
                st.error(f"Could not open the uploaded image: {error}")
            else:
                st.image(image, caption="Uploaded image", use_container_width=True)
                if st.button("Inspect image", type="primary"):
                    show_inspection(image, api_url, "Uploaded image", category, mode)

    with webcam_tab:
        if mode == "direct":
            browser_capture = st.camera_input("Capture webcam image", key="browser_webcam_capture")
            if browser_capture is not None:
                try:
                    with Image.open(browser_capture) as captured_image:
                        webcam_image = captured_image.convert("RGB")
                except (OSError, Image.DecompressionBombError) as error:
                    st.error(f"Could not open the captured webcam image: {error}")
                else:
                    st.image(webcam_image, caption="Captured webcam image", use_container_width=True)
                    if st.button("Inspect captured frame", type="primary"):
                        show_inspection(
                            webcam_image,
                            api_url,
                            "Captured webcam image",
                            category,
                            mode,
                        )
            else:
                st.caption("Allow camera access in your browser to capture an image.")
        else:
            camera_index = st.number_input("Camera index", min_value=0, step=1, value=0)
            if st.button("Capture webcam frame"):
                try:
                    captured_image = capture_webcam_frame(int(camera_index))
                except (ImportError, RuntimeError, OSError) as error:
                    st.error(f"Webcam capture failed: {error}")
                    st.session_state.pop("webcam_frame", None)
                else:
                    st.session_state["webcam_frame"] = captured_image

            webcam_image = st.session_state.get("webcam_frame")
            if webcam_image is not None:
                st.image(webcam_image, caption="Captured webcam frame", use_container_width=True)
                if st.button("Inspect captured frame", type="primary"):
                    show_inspection(
                        webcam_image,
                        api_url,
                        "Captured webcam frame",
                        category,
                        mode,
                    )

    with history_tab:
        if mode == "direct":
            st.info("Inspection history is only available in API mode; direct mode does not write SQLite history.")
        elif st.button("Refresh inspection history"):
            try:
                history = request_inspection_history(api_url)
            except (requests.RequestException, RuntimeError, ValueError) as error:
                st.error(str(error))
            else:
                if history:
                    st.dataframe(history, use_container_width=True, hide_index=True)
                else:
                    st.info("No inspections have been recorded yet.")


if __name__ == "__main__":
    main()
