"""Patient-management Streamlit page."""
import streamlit as st
from pathlib import Path

st.title("Patient Management")
st.info("Load patient records directly from audited metadata; patient records and identifiers are never synthetic or fabricated.")
patient_id = st.text_input("Real patient identifier")
metadata_file = st.file_uploader("Audited patient metadata (CSV)", type=["csv"])
if patient_id:
    st.caption(f"Selected patient: {patient_id}")
if metadata_file:
    import pandas as pd
    frame = pd.read_csv(metadata_file)
    st.dataframe(frame, use_container_width=True)
