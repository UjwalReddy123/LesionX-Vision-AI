"""Lesion analysis page with real checkpoint/data gating."""
import streamlit as st

st.title("Lesion Analysis")
st.info("Individual lesion results appear only after a compatible checkpoint is loaded and a real dermoscopic image is supplied.")
image = st.file_uploader("Upload one real dermoscopic lesion image", type=["jpg", "jpeg", "png", "tif", "tiff"])
if image:
    st.image(image, caption="Supplied lesion image", use_container_width=True)
    st.warning("No prediction is displayed until model inference is explicitly executed.")
