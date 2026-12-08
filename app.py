from __future__ import annotations

import base64
import io
import math
import os

import requests
import streamlit as st
from PIL import Image

from inspection import CATEGORY_LABELS, DEFAULT_CATEGORY, SUPPORTED_CATEGORIES

DEFAULT_API_URL = "http://127.0.0.1:8000"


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
) -> None:
    try:
        with st.spinner("Sending image to PatchCore inference service..."):
            result = request_inspection(image, api_url, category)
    except (requests.RequestException, RuntimeError, ValueError) as error:
        st.error(f"PatchCore inference failed: {error}")
        return

    image_column, results_column = st.columns(2)
    image_column.image(image, caption=image_caption, use_container_width=True)
    result_column, status_column = results_column.columns(2)
    result_column.metric("Result", str(result.get("result", "Unclassified")))
    result_column.metric("Anomaly score", f"{float(result['anomaly_score']):.4f}")
    status_column.metric("Inspection status", str(result["decision"]))
    st.caption(f"API inference time: {float(result['inference_seconds']):.3f} s")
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
    api_url = os.environ.get("INSPECTION_API_URL", DEFAULT_API_URL)
    category = st.selectbox(
        "MVTec category",
        SUPPORTED_CATEGORIES,
        format_func=CATEGORY_LABELS.__getitem__,
        key="inspection_category",
    )
    category_name = CATEGORY_LABELS[category].lower()
    st.caption(f"Inspect a {category_name} image with the PatchCore service at `{api_url}`.")

    upload_tab, webcam_tab, history_tab = st.tabs(("Upload image", "Webcam", "History"))
    with upload_tab:
        uploaded_file = st.file_uploader(
            "Upload a bottle image",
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
                    show_inspection(image, api_url, "Uploaded image", category)

    with webcam_tab:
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
                )

    with history_tab:
        if st.button("Refresh inspection history"):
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
