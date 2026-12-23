import base64
import io
import os

import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image

from api import ALLOWED_MODELS, run_inference

st.set_page_config(
    page_title="YOLOv8 Object Detection Web App",
    page_icon="🎯",
    layout="wide",
)

API_URL = os.getenv("YOLO_API_URL", "").rstrip("/")

st.title("🎯 YOLOv8 Real-Time Object Detection")
st.caption("Upload an image, capture from webcam, load a URL, or benchmark YOLOv8 variants.")

with st.sidebar:
    st.header("Detection Settings")
    model_name = st.selectbox("Model Variant", list(ALLOWED_MODELS.keys()), index=0)
    confidence = st.slider("Confidence Threshold", 0.1, 0.9, 0.5, 0.05)
    iou = st.slider("NMS IoU Threshold", 0.1, 0.9, 0.45, 0.05)
    compare_mode = st.checkbox("Compare with YOLOv8s", value=False)


def _detect_image(pil_img: Image.Image, target_model: str) -> dict:
    if API_URL:
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG")
        buf.seek(0)
        resp = requests.post(
            f"{API_URL}/detect",
            files={"file": ("image.jpg", buf, "image/jpeg")},
            data={"confidence": confidence, "iou": iou, "model": target_model},
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()

    rgb = np.array(pil_img.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return run_inference(bgr, model_name=target_model, confidence=confidence, iou=iou)


def _render_result(result: dict, label: str = "Annotated Output"):
    img_bytes = base64.b64decode(result["annotated_image_b64"])
    st.image(img_bytes, caption=f"{label} ({result['model']} · {result['latency_ms']} ms)", use_container_width=True)

    detections = result["detections"]
    if not detections:
        st.info("No objects detected above the current confidence threshold.")
        return

    df = pd.DataFrame(
        [
            {
                "Class": d["class_name"],
                "Confidence": d["confidence"],
                "x1": d["bbox"]["x1"],
                "y1": d["bbox"]["y1"],
                "x2": d["bbox"]["x2"],
                "y2": d["bbox"]["y2"],
            }
            for d in detections
        ]
    )

    summary = (
        df.groupby("Class", as_index=False)
        .agg(Count=("Class", "count"), Mean_Confidence=("Confidence", "mean"))
        .sort_values("Count", ascending=False)
    )
    summary["Mean_Confidence"] = summary["Mean_Confidence"].round(3)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Detection Summary")
        st.dataframe(summary, use_container_width=True)
        st.download_button(
            "Download Detections CSV",
            df.to_csv(index=False).encode("utf-8"),
            file_name="detections.csv",
            mime="text/csv",
        )
    with col_b:
        st.subheader("Class Distribution")
        st.bar_chart(summary.set_index("Class")["Count"])


tab_upload, tab_webcam, tab_url = st.tabs(["📁 Image Upload", "📷 Webcam", "🌐 Image URL"])

pil_input = None

with tab_upload:
    uploaded = st.file_uploader("Upload an image (JPG, PNG, WebP)", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None:
        pil_input = Image.open(uploaded).convert("RGB")

with tab_webcam:
    cam_file = st.camera_input("Capture from webcam")
    if cam_file is not None:
        pil_input = Image.open(cam_file).convert("RGB")

with tab_url:
    img_url = st.text_input("Enter an image URL")
    if img_url:
        try:
            r = requests.get(img_url, timeout=15)
            r.raise_for_status()
            pil_input = Image.open(io.BytesIO(r.content)).convert("RGB")
        except Exception as exc:
            st.error(f"Could not load image from URL: {exc}")

if pil_input is not None:
    if compare_mode:
        c1, c2 = st.columns(2)
        with c1:
            with st.spinner(f"Running {model_name}..."):
                _render_result(_detect_image(pil_input, model_name), f"Model A ({model_name})")
        with c2:
            alt_model = "yolov8s" if model_name != "yolov8s" else "yolov8m"
            with st.spinner(f"Running {alt_model}..."):
                _render_result(_detect_image(pil_input, alt_model), f"Model B ({alt_model})")
    else:
        with st.spinner(f"Running {model_name} inference..."):
            _render_result(_detect_image(pil_input, model_name))
