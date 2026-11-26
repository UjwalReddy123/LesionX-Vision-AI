"""Reusable Streamlit page components."""
import streamlit as st


def capability_notice():
    st.warning("Research output only. Individual predictions are not diagnoses.")


def patient_summary(patient_id, lesion_count):
    c1, c2 = st.columns(2)
    c1.metric("Patient", str(patient_id))
    c2.metric("Available lesions", int(lesion_count))
