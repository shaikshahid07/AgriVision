"""Streamlit page for plant disease detection inference."""

import streamlit as st
from PIL import Image, UnidentifiedImageError

from utils.predict import predict_disease


st.set_page_config(page_title="Disease Detection", page_icon="🌿")


def render_page() -> None:
    """Render the disease detection page and image prediction workflow."""
    st.title("Plant Disease Detection")
    st.write("Upload a leaf image to detect disease.")

    uploaded_file = st.file_uploader(
        "Upload a leaf image", type=["jpg", "jpeg", "png"]
    )

    image = None
    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded leaf", use_column_width=True)
        except UnidentifiedImageError:
            st.error("The uploaded file is not a valid image.")
            return

    if st.button("Detect Disease"):
        if image is None:
            st.error("Please upload an image before running detection.")
            return

        try:
            with st.spinner("Analysing..."):
                disease, confidence = predict_disease(image)

            st.success(f"Detected: **{disease}**")
            st.metric("Confidence", f"{confidence:.1%}")
            if confidence < 0.6:
                st.warning("Low confidence - try a clearer image with good lighting.")
        except Exception as exc:
            st.error(f"Detection failed: {exc}")


render_page()
