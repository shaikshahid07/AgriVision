"""Prediction helpers for crop recommendation and disease detection."""

from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from utils import preprocess


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"


@st.cache_resource
def load_crop_model() -> Tuple[object, object, object]:
    """Load and cache the crop recommendation model, scaler, and label encoder."""
    model_path = MODELS_DIR / "crop_model.pkl"
    scaler_path = MODELS_DIR / "scaler.pkl"
    encoder_path = MODELS_DIR / "label_encoder.pkl"

    missing = [
        str(path.relative_to(PROJECT_ROOT))
        for path in [model_path, scaler_path, encoder_path]
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing crop model artifacts: "
            f"{', '.join(missing)}. Run ml/module1_train.py to generate them."
        )

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    encoder = joblib.load(encoder_path)
    return model, scaler, encoder


def predict_crop(
    N: int,
    P: int,
    K: int,
    temperature: float,
    humidity: float,
    ph: float,
    rainfall: float,
) -> str:
    """Predict the most suitable crop label from soil and weather features."""
    model, scaler, encoder = load_crop_model()
    features = scaler.transform([[N, P, K, temperature, humidity, ph, rainfall]])
    prediction = model.predict(features)
    return str(encoder.inverse_transform(prediction)[0])


@st.cache_resource
def load_disease_model() -> Tuple[tf.keras.Model, list]:
    """Load and cache the disease detection model and class labels."""
    model_path = MODELS_DIR / "disease_model.h5"
    labels_path = MODELS_DIR / "class_labels.pkl"

    missing = [
        str(path.relative_to(PROJECT_ROOT))
        for path in [model_path, labels_path]
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing disease model artifacts: "
            f"{', '.join(missing)}. Train/download them from ml/module2_train.ipynb."
        )

    model = tf.keras.models.load_model(model_path)
    labels = joblib.load(labels_path)
    return model, labels


def predict_disease(image: Image.Image) -> Tuple[str, float]:
    """Predict plant disease label and confidence score from a leaf image."""
    model, labels = load_disease_model()
    img = preprocess.prepare_image(image)
    preds = model.predict(img, verbose=0)
    idx = int(np.argmax(preds))
    confidence = float(np.max(preds))
    return str(labels[idx]), confidence
