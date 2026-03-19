"""Streamlit entrypoint for the AgriVision multipage application."""

import streamlit as st


st.set_page_config(page_title="AgriVision", layout="wide")


st.title("AgriVision")
st.subheader("Intelligent Crop Recommendation and Plant Disease Detection")
st.write(
    "AgriVision helps farmers and researchers make better decisions using machine "
    "learning models trained offline and served through a simple Streamlit interface."
)

col1, col2 = st.columns(2)

with col1:
    st.markdown("### Crop Recommendation")
    st.write(
        "Predict the most suitable crop based on soil nutrients and weather-related parameters."
    )
    st.page_link("pages/1_crop_recommendation.py", label="Open Crop Recommendation")

with col2:
    st.markdown("### Plant Disease Detection")
    st.write(
        "Upload a plant leaf image and detect likely disease class using a CNN model."
    )
    st.page_link("pages/2_disease_detection.py", label="Open Disease Detection")

st.divider()
st.info(
    "Models are loaded from the local models folder and cached with Streamlit for fast inference."
)
