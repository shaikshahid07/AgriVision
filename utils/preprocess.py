"""Image preprocessing utilities for disease detection inference."""

import numpy as np
from PIL import Image


def prepare_image(pil_image: Image.Image) -> np.ndarray:
    """Resize and normalize a PIL image for CNN model inference."""
    img = pil_image.convert("RGB").resize((128, 128))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)
