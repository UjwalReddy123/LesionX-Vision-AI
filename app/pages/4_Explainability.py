"""Custom explainability page; SHAP is intentionally not used or referenced."""
import streamlit as st

st.title("LesionX Explainability")
st.subheader("Grad-CAM")
st.info("Use a validated visual checkpoint and real image; heatmaps show influential regions, not diagnosis proof.")
st.subheader("Metadata feature perturbation")
st.info("Occlusion and controlled perturbation results are correlational sensitivity findings.")
st.subheader("Patient-specific comparison")
st.info("Each score is compared only against lesions of the same patient.")
