"""Streamlit page for crop recommendation inference."""

import streamlit as st

from utils.predict import predict_crop


def render_page() -> None:
    """Render the crop recommendation page and prediction workflow."""
    st.title("Crop Recommendation")
    st.write(
        "Provide soil nutrients and weather conditions to get a recommended crop."
    )

    st.info(
        "N, P, K: Soil macronutrients (Nitrogen, Phosphorus, Potassium). "
        "Temperature: Ambient temperature in Celsius. "
        "Humidity: Relative humidity percentage. "
        "pH: Soil acidity/alkalinity. "
        "Rainfall: Rainfall in mm."
    )

    col1, col2 = st.columns(2)

    with col1:
        n_val = st.slider("Nitrogen (N)", 0, 140, 50)
        p_val = st.slider("Phosphorus (P)", 5, 145, 50)
        k_val = st.slider("Potassium (K)", 5, 205, 50)
        temp_val = st.slider("Temperature (C)", 8.0, 44.0, 25.0)

    with col2:
        humidity_val = st.slider("Humidity (%)", 14.0, 100.0, 60.0)
        ph_val = st.slider("Soil pH", 3.5, 10.0, 6.5)
        rainfall_val = st.slider("Rainfall (mm)", 20.0, 300.0, 100.0)

    if st.button("Recommend Crop"):
        try:
            result = predict_crop(
                n_val,
                p_val,
                k_val,
                temp_val,
                humidity_val,
                ph_val,
                rainfall_val,
            )
            st.success(f"Recommended Crop: {result}")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


render_page()
