"""Patient-level and set-model status page."""
import streamlit as st

st.title("Patient Analysis")
st.error("Patient-level risk disabled: requires genuine patient-level labels, patient-disjoint validation, and a trained/validated patient model.")
st.error("Exploratory ranking disabled unless audited ranking relevance supervision is available.")
