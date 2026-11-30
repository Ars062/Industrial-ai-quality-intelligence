from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx2 as httpx
import streamlit as st

from src.vision.patchcore_service import PROJECT_ROOT

st.set_page_config(page_title="Industrial AI Prototype", layout="wide")
st.title("Industrial AI Prototype")
st.caption("PatchCore visual inspection, RFQ extraction, and CAD dimensional validation")

api_base = st.sidebar.text_input("API base URL", value="http://127.0.0.1:8000").rstrip("/")
st.sidebar.write("Start the API before using this dashboard.")


def artifact_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def prediction_text(value: Any) -> str:
    return {0: "Normal", 1: "Defective"}.get(value, str(value))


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


inspection_tab, rfq_tab, cad_tab, history_tab = st.tabs(
    ["Inspection", "RFQ Parser", "CAD Intelligence", "History"]
)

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
                    metric_right.metric(
                        "Prediction",
                        result.get("pred_label_text") or prediction_text(result["pred_label"]),
                    )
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
                    data={"force_new": "true"},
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

with cad_tab:
    st.subheader("STEP geometry and dimensional validation")
    st.info("Measured values come from STEP geometry; nominal values and tolerances are user-supplied specifications.")
    uploaded_step = st.file_uploader("Upload a STEP/STP file", type=["step", "stp"], key="cad_step")
    nominal_col, tolerance_col = st.columns(2)
    with nominal_col:
        st.markdown("Nominal dimensions (mm; 0 skips the axis)")
        nominal_x = st.number_input("X", min_value=0.0, value=0.0, key="cad_nominal_x")
        nominal_y = st.number_input("Y", min_value=0.0, value=0.0, key="cad_nominal_y")
        nominal_z = st.number_input("Z", min_value=0.0, value=0.0, key="cad_nominal_z")
    with tolerance_col:
        st.markdown("Tolerances (mm)")
        tolerance_x = st.number_input("X tolerance", min_value=0.0, value=0.1, key="cad_tolerance_x")
        tolerance_y = st.number_input("Y tolerance", min_value=0.0, value=0.1, key="cad_tolerance_y")
        tolerance_z = st.number_input("Z tolerance", min_value=0.0, value=0.1, key="cad_tolerance_z")

    if st.button("Analyze CAD", key="analyze_cad") and uploaded_step is not None:
        form_data: dict[str, float] = {}
        for axis, nominal, tolerance in (
            ("x", nominal_x, tolerance_x),
            ("y", nominal_y, tolerance_y),
            ("z", nominal_z, tolerance_z),
        ):
            if nominal > 0:
                form_data[f"nominal_{axis}_mm"] = nominal
                form_data[f"tolerance_{axis}_mm"] = tolerance
        with st.spinner("Parsing STEP geometry..."):
            try:
                response = httpx.post(
                    f"{api_base}/cad/analyze",
                    files={
                        "file": (
                            uploaded_step.name,
                            uploaded_step.getvalue(),
                            "application/octet-stream",
                        )
                    },
                    data=form_data,
                    timeout=180,
                )
            except httpx.HTTPError as exc:
                st.error(f"Could not reach API: {exc}")
            else:
                if response.status_code != 200:
                    show_error(response)
                else:
                    result = response.json()
                    measured = result["result"]["measured_geometry"]
                    validation = result["result"]["dimensional_validation"]
                    metric_left, metric_right, metric_third = st.columns(3)
                    metric_left.metric("Validation", validation["status"])
                    metric_right.metric("Geometry valid", measured["geometry_valid"])
                    metric_third.metric("Volume (mm³)", f"{measured['volume_mm3']:.3f}")
                    dim_left, dim_middle, dim_right = st.columns(3)
                    dim_left.metric("X (mm)", f"{measured['bbox_dimensions_mm']['x_mm']:.3f}")
                    dim_middle.metric("Y (mm)", f"{measured['bbox_dimensions_mm']['y_mm']:.3f}")
                    dim_right.metric("Z (mm)", f"{measured['bbox_dimensions_mm']['z_mm']:.3f}")
                    st.json(result)

with history_tab:
    st.subheader("Stored inspections")
    inspections = get_json("/inspections?limit=50")
    if inspections is not None:
        display_inspections = [
            {**row, "pred_label": prediction_text(row.get("pred_label"))}
            for row in inspections
        ]
        st.dataframe(display_inspections, use_container_width=True)
    st.subheader("Stored RFQs")
    rfqs = get_json("/rfqs?limit=50")
    if rfqs is not None:
        st.dataframe(rfqs, use_container_width=True)
        for rfq in rfqs:
            with st.expander(f"RFQ #{rfq['id']} JSON"):
                st.json(rfq.get("data", {}))
    st.subheader("Stored CAD analyses")
    cad_analyses = get_json("/cad/analyses?limit=50")
    if cad_analyses is not None:
        st.dataframe(cad_analyses, use_container_width=True)
        for analysis in cad_analyses:
            with st.expander(f"CAD analysis #{analysis['id']} JSON"):
                st.json(analysis.get("data", {}))
