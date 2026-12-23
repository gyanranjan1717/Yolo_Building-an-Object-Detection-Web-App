import base64
import io
import os
import tempfile
import time
from functools import lru_cache
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

ALLOWED_MODELS = {
    "yolov8n": "yolov8n.pt",
    "yolov8s": "yolov8s.pt",
    "yolov8m": "yolov8m.pt",
}

app = FastAPI(
    title="YOLOv8 Object Detection API",
    description="FastAPI inference backend for real-time YOLOv8 image and video object detection.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=4)
def get_model(model_name: str):
    from ultralytics import YOLO

    weights = ALLOWED_MODELS.get(model_name, model_name)
    return YOLO(weights)


def _encode_image_b64(bgr_img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", bgr_img)
    if not ok:
        raise ValueError("Failed to encode annotated image")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def run_inference(
    image_bgr: np.ndarray,
    model_name: str = "yolov8n",
    confidence: float = 0.5,
    iou: float = 0.45,
) -> dict[str, Any]:
    if model_name not in ALLOWED_MODELS and not model_name.endswith((".pt", ".onnx")):
        raise HTTPException(status_code=400, detail=f"Unsupported model: {model_name}")

    model = get_model(model_name)
    t0 = time.perf_counter()
    results = model.predict(
        source=image_bgr,
        conf=confidence,
        iou=iou,
        verbose=False,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    result = results[0]
    annotated_bgr = result.plot()
    detections: list[dict[str, Any]] = []

    names = result.names or {}
    if result.boxes is not None:
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            conf = round(float(box.conf[0].item()), 4)
            x1, y1, x2, y2 = [round(float(v), 2) for v in box.xyxy[0].tolist()]
            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": names.get(cls_id, str(cls_id)),
                    "confidence": conf,
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                }
            )

    return {
        "model": model_name,
        "latency_ms": latency_ms,
        "count": len(detections),
        "detections": detections,
        "annotated_image_b64": _encode_image_b64(annotated_bgr),
    }


def _decode_upload_to_bgr(raw_bytes: bytes) -> np.ndarray:
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc
    rgb = np.array(pil_img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": list(ALLOWED_MODELS.keys()),
        "device": os.getenv("DEVICE", "auto"),
    }


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    confidence: float = Form(0.5),
    iou: float = Form(0.45),
    model: str = Form("yolov8n"),
):
    raw = await file.read()
    image_bgr = _decode_upload_to_bgr(raw)
    return run_inference(image_bgr, model_name=model, confidence=confidence, iou=iou)


@app.post("/detect/compare")
async def detect_compare(
    file: UploadFile = File(...),
    confidence: float = Form(0.5),
    iou: float = Form(0.45),
    model_a: str = Form("yolov8n"),
    model_b: str = Form("yolov8s"),
):
    raw = await file.read()
    image_bgr = _decode_upload_to_bgr(raw)
    res_a = run_inference(image_bgr, model_name=model_a, confidence=confidence, iou=iou)
    res_b = run_inference(image_bgr, model_name=model_b, confidence=confidence, iou=iou)
    return {"model_a": res_a, "model_b": res_b}


@app.post("/detect/video")
async def detect_video(
    file: UploadFile = File(...),
    confidence: float = Form(0.5),
    iou: float = Form(0.45),
    model: str = Form("yolov8n"),
    max_frames: int = Form(60),
):
    raw = await file.read()
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)
    if not cap.isOpened():
        os.unlink(tmp_path)
        raise HTTPException(status_code=400, detail="Could not decode video file")

    class_counts: dict[str, int] = {}
    frames_processed = 0
    total_latency_ms = 0.0

    try:
        while frames_processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            out = run_inference(frame, model_name=model, confidence=confidence, iou=iou)
            total_latency_ms += out["latency_ms"]
            for det in out["detections"]:
                name = det["class_name"]
                class_counts[name] = class_counts.get(name, 0) + 1
            frames_processed += 1
    finally:
        cap.release()
        os.unlink(tmp_path)

    return {
        "model": model,
        "frames_processed": frames_processed,
        "avg_latency_ms": round(total_latency_ms / max(frames_processed, 1), 2),
        "class_counts": class_counts,
    }
