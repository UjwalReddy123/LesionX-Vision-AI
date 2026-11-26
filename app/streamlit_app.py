"""Professional Colab-first Streamlit dashboard with real-audit gating."""
from pathlib import Path
import json
import streamlit as st

st.set_page_config(page_title="LesionX Vision AI", page_icon="🔬", layout="wide")
st.title("LesionX Vision AI")
st.caption("Multimodal patient-centric dermoscopic analysis")
st.warning("Research software only: outputs are not clinical diagnoses.")

audit_path = Path("outputs/audit/dataset_audit.json")
if audit_path.is_file():
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    c1, c2, c3 = st.columns(3)
    c1.metric("Discovered images", audit.get("image_count", 0))
    c2.metric("Readable images", audit.get("readable_image_count", 0))
    c3.metric("Unreadable images", audit.get("corrupt_image_count", 0))
    st.subheader("Identifier and label evidence")
    st.json({"identifier_evidence": audit.get("identifier_evidence", []),
             "label_evidence": audit.get("label_evidence", [])})
else:
    st.info("Run dataset audit against the real SLICE-3D installation before using trained analysis.")

st.subheader("Capability status")
st.error("Patient-level risk: disabled until genuine patient-level ground truth and validation exist.")
st.error("Lesion ranking: disabled until ranking/relevance supervision exists.")
st.error("Longitudinal analysis: disabled until stable lesion IDs and reliable repeated visit dates exist.")
st.info("Individual lesion inference, within-patient outlier analysis, custom perturbation, and Grad-CAM can operate only with audited data and compatible checkpoints.")
