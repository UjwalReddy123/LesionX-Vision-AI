"""Main project dashboard; only real audit data or explicit capability notices are shown."""
from pathlib import Path
import json
import streamlit as st

st.set_page_config(page_title="LesionX Vision AI", page_icon="🔬", layout="wide")
st.title("LesionX Vision AI")
st.caption("Multimodal, patient-centric dermoscopic phenotype modeling")
st.warning("Research output only. Results are not diagnoses and must not replace clinician assessment.")

audit_path = Path("outputs/audit/dataset_audit.json")
if audit_path.is_file():
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    c1, c2, c3 = st.columns(3)
    c1.metric("Discovered images", audit.get("image_count", 0))
    c2.metric("Readable images", audit.get("readable_image_count", 0))
    c3.metric("Unreadable images", audit.get("corrupt_image_count", 0))
    st.subheader("Audit evidence")
    st.json({"identifier_evidence": audit.get("identifier_evidence", []),
             "label_evidence": audit.get("label_evidence", [])})
else:
    st.info("Run notebook 01 against the real dataset. No audit or inference result is currently available.")

st.subheader("Capability status")
st.error("Patient-level risk: disabled until audited patient-level labels and a patient-level model exist.")
st.error("Lesion ranking: disabled until audited ranking/relevance supervision exists.")
st.error("Longitudinal analysis: disabled until stable lesion IDs and reliable repeated visit dates exist.")
st.success("Patient-local outlier comparison, custom perturbation, and Grad-CAM can be used only with real compatible checkpoints and data.")
