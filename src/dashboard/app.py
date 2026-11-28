from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx2 as httpx
import streamlit as st

from src.vision.patchcore_service import PROJECT_ROOT

st.set_page_config(page_title="Industrial AI Prototype", layout="wide")
st.title("Industrial AI Prototype")
st.caption("PatchCore visual inspection and Claude-based RFQ extraction")

api_base = st.sidebar.text_input("API base URL", value="http://127.0.0.1:8000").rstrip("/")
st.sidebar.write("Start the API before using this dashboard.")


def artifact_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def show_error(response: httpx.Response) -> None:
    try:
        detail = response.json().get("detail", response.text)
    except Exception:
        detail = response.text
    st.error(f"API error {response.status_code}: {detail}")


def get_json(path: str) -> list[dict[str, Any]] | None:
    try:
        response = httpx.get(f"{api_base}{path}", timeout=30)
    except httpx.HTTPError as exc:
        st.error(f"Could not reach API: {exc}")
        return None
    if response.status_code != 200:
        show_error(response)
        return None
    return response.json()


inspection_tab, rfq_tab, history_tab = st.tabs(["Inspection", "RFQ Parser", "History"])

with inspection_tab:
    st.subheader("PatchCore anomaly detection")
    uploaded_image = st.file_uploader(
        "Upload a manufacturing image",
        type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"],
        key="inspection_image",
    )
    if st.button("Run inspection", key="run_inspection") and uploaded_image is not None:
        with st.spinner("Running PatchCore on GPU..."):
            try:
                response = httpx.post(
                    f"{api_base}/vision/predict",
                    files={
                        "file": (
                            uploaded_image.name,
                            uploaded_image.getvalue(),
                            uploaded_image.type or "application/octet-stream",
                        )
                    },
                    timeout=180,
                )
            except httpx.HTTPError as exc:
                st.error(f"Could not reach API: {exc}")
            else:
                if response.status_code != 200:
                    show_error(response)
                else:
                    result = response.json()
                    metric_left, metric_right = st.columns(2)
                    metric_left.metric("Anomaly score", f"{result['pred_score']:.6f}")
                    metric_right.metric("Predicted label", result["pred_label"])
                    image_left, image_middle, image_right = st.columns(3)
                    image_left.image(uploaded_image, caption="Uploaded image", use_container_width=True)
                    image_middle.image(
                        str(artifact_path(result["overlay"])),
                        caption="Overlay",
                        use_container_width=True,
                    )
                    image_right.image(
                        str(artifact_path(result["anomaly_map"])),
                        caption="Anomaly map",
                        use_container_width=True,
                    )
                    st.json(result)

with rfq_tab:
    st.subheader("RFQ PDF to structured JSON")
    st.info("The API reads the configured LLM provider key from the shell. No key file is created.")
    uploaded_pdf = st.file_uploader("Upload an RFQ PDF", type=["pdf"], key="rfq_pdf")
    if st.button("Parse RFQ", key="parse_rfq") and uploaded_pdf is not None:
        with st.spinner("Extracting text and calling the configured LLM..."):
            try:
                response = httpx.post(
                    f"{api_base}/rfq/parse",
                    files={"file": (uploaded_pdf.name, uploaded_pdf.getvalue(), "application/pdf")},
                    timeout=180,
                )
            except httpx.HTTPError as exc:
                st.error(f"Could not reach API: {exc}")
            else:
                if response.status_code != 200:
                    show_error(response)
                else:
                    st.json(response.json())

with history_tab:
    st.subheader("Stored inspections")
    inspections = get_json("/inspections?limit=50")
    if inspections is not None:
        st.dataframe(inspections, use_container_width=True)
    st.subheader("Stored RFQs")
    rfqs = get_json("/rfqs?limit=50")
    if rfqs is not None:
        st.dataframe(rfqs, use_container_width=True)
        for rfq in rfqs:
            with st.expander(f"RFQ #{rfq['id']} JSON"):
                st.json(rfq.get("data", {}))
