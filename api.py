from __future__ import annotations

import base64
import io
import logging
import sqlite3
import time
from contextlib import asynccontextmanager, closing
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from inspection import (
    DEFAULT_CATEGORY,
    DEFAULT_CHECKPOINT,
    DEFAULT_METRICS,
    category_artifacts,
    classify_score,
    configured_path,
    inspect_image,
    load_threshold,
    make_heatmap_overlay,
)


LOGGER = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
DATABASE_PATH = configured_path("INSPECTION_DATABASE", Path("data") / "inspection_history.sqlite3")
CHECKPOINT_PATH = configured_path("PATCHCORE_CHECKPOINT", DEFAULT_CHECKPOINT)
METRICS_PATH = configured_path("PATCHCORE_METRICS", DEFAULT_METRICS)


class InspectionResponse(BaseModel):
    timestamp: str
    category: str
    anomaly_score: float
    inference_seconds: float
    result: str
    decision: str
    threshold: float | None
    threshold_error: str | None = None
    heatmap_png_base64: str


class HistoryRecord(BaseModel):
    id: int
    timestamp: str
    category: str
    anomaly_score: float
    decision: str


def initialize_history_database(database_path: Path = DATABASE_PATH) -> None:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database_path)) as connection, connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                category TEXT NOT NULL,
                anomaly_score REAL NOT NULL,
                decision TEXT NOT NULL CHECK (decision IN ('PASS', 'REVIEW'))
            )
            """,
        )


def record_inspection(
    database_path: Path,
    category: str,
    anomaly_score: float,
    decision: str,
    timestamp: str | None = None,
) -> HistoryRecord:
    if decision not in ("PASS", "REVIEW"):
        raise ValueError("Inspection decision must be PASS or REVIEW.")
    inspected_at = timestamp or datetime.now(timezone.utc).isoformat()
    with closing(sqlite3.connect(database_path)) as connection, connection:
        cursor = connection.execute(
            """
            INSERT INTO inspections (timestamp, category, anomaly_score, decision)
            VALUES (?, ?, ?, ?)
            """,
            (inspected_at, category, anomaly_score, decision),
        )
        inspection_id = cursor.lastrowid
    return HistoryRecord(
        id=inspection_id,
        timestamp=inspected_at,
        category=category,
        anomaly_score=anomaly_score,
        decision=decision,
    )


def read_inspection_history(database_path: Path, limit: int = 50) -> list[HistoryRecord]:
    with closing(sqlite3.connect(database_path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT id, timestamp, category, anomaly_score, decision
            FROM inspections
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [HistoryRecord(**dict(row)) for row in rows]


def decode_uploaded_image(contents: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(contents)) as image:
            if image.format not in ("PNG", "JPEG", "BMP"):
                raise HTTPException(status_code=415, detail="Upload a PNG, JPEG, or BMP image.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image dimensions exceed the supported limit.")
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.") from error


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    initialize_history_database(DATABASE_PATH)
    yield


app = FastAPI(title="MVTec PatchCore Inspection API", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/inspect", response_model=InspectionResponse)
def inspect_upload(
    file: UploadFile = File(...),
    category: str = Form(default=DEFAULT_CATEGORY),
) -> InspectionResponse:
    contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 10 MiB upload limit.")
    image = decode_uploaded_image(contents)

    try:
        if category == DEFAULT_CATEGORY:
            checkpoint_path, metrics_path = CHECKPOINT_PATH, METRICS_PATH
        else:
            checkpoint_path, metrics_path = category_artifacts(category)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    threshold_error = None
    try:
        threshold = load_threshold(metrics_path, category)
    except ValueError as error:
        threshold = None
        threshold_error = str(error)

    if not checkpoint_path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"PatchCore checkpoint for category '{category}' is unavailable.",
        )

    inference_started = time.perf_counter()
    try:
        anomaly_score, anomaly_map = inspect_image(image, checkpoint_path)
    except FileNotFoundError as error:
        raise HTTPException(
            status_code=503,
            detail=f"PatchCore checkpoint for category '{category}' is unavailable.",
        ) from error
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        LOGGER.exception("PatchCore inference failed.")
        raise HTTPException(status_code=500, detail="PatchCore inference failed.") from error
    inference_seconds = time.perf_counter() - inference_started

    result, decision = classify_score(anomaly_score, threshold)
    timestamp = datetime.now(timezone.utc).isoformat()
    try:
        record_inspection(DATABASE_PATH, category, anomaly_score, decision, timestamp)
    except sqlite3.Error as error:
        LOGGER.exception("Could not save inspection history.")
        raise HTTPException(status_code=500, detail="Could not save inspection history.") from error

    heatmap = make_heatmap_overlay(image, anomaly_map)
    heatmap_buffer = io.BytesIO()
    heatmap.save(heatmap_buffer, format="PNG")
    return InspectionResponse(
        timestamp=timestamp,
        category=category,
        anomaly_score=anomaly_score,
        inference_seconds=inference_seconds,
        result=result,
        decision=decision,
        threshold=threshold,
        threshold_error=threshold_error,
        heatmap_png_base64=base64.b64encode(heatmap_buffer.getvalue()).decode("ascii"),
    )


@app.get("/history", response_model=list[HistoryRecord])
def inspection_history(limit: int = Query(default=50, ge=1, le=500)) -> list[HistoryRecord]:
    try:
        return read_inspection_history(DATABASE_PATH, limit)
    except sqlite3.Error as error:
        LOGGER.exception("Could not read inspection history.")
        raise HTTPException(status_code=500, detail="Could not read inspection history.") from error
