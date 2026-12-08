"""
disease_utils.py
-----------------
Runs disease prediction on an uploaded leaf image.

Two modes, chosen automatically:

1. REAL CNN MODE (used automatically once ml/disease_model.h5 exists,
   produced by train_disease_model.py on the PlantVillage dataset):
   loads the trained MobileNetV2 transfer-learning model and returns the
   softmax class + confidence.

2. DEMO MODE (used when no trained model file is present yet, so the
   application still works end-to-end out of the box):
   performs real HSV color-space analysis on the uploaded image with OpenCV
   to measure the proportion of brown/yellow/dark necrotic-looking pixels
   versus healthy green pixels, and maps that to the closest matching
   disease in disease_info.json for the selected crop. This is a
   placeholder/heuristic, clearly reported as such in the API response, and
   is meant to be replaced by mode 1 for a real submission/deployment.
"""

import json
import os

import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLASSES_PATH = os.path.join(BASE_DIR, "disease_classes.json")
INFO_PATH = os.path.join(BASE_DIR, "disease_info.json")
MODEL_PATH = os.path.join(BASE_DIR, "disease_model.h5")

with open(CLASSES_PATH) as f:
    CLASS_NAMES = json.load(f)

with open(INFO_PATH) as f:
    DISEASE_INFO = json.load(f)

# Diseases most commonly associated with brown/necrotic leaf-spot symptoms,
# grouped loosely by crop, used by the demo heuristic below.
_SPOT_DISEASE_BY_CROP = {
    "Tomato": "Tomato___Early_blight",
    "Potato": "Potato___Early_blight",
    "Apple": "Apple___Apple_scab",
    "Corn": "Corn___Common_rust",
    "Grape": "Grape___Black_rot",
    "Pepper": "Pepper___Bacterial_spot",
    "Peach": "Peach___Bacterial_spot",
    "Strawberry": "Strawberry___Leaf_scorch",
    "Cherry": "Cherry___Powdery_mildew",
    "Orange": "Orange___Huanglongbing",
}

_HEALTHY_BY_CROP = {
    "Tomato": "Tomato___healthy",
    "Potato": "Potato___healthy",
    "Apple": "Apple___healthy",
    "Corn": "Corn___healthy",
    "Grape": "Grape___healthy",
    "Pepper": "Pepper___healthy",
    "Peach": "Peach___healthy",
    "Strawberry": "Strawberry___healthy",
    "Cherry": "Cherry___healthy",
    "Blueberry": "Blueberry___healthy",
    "Soybean": "Soybean___healthy",
    "Raspberry": "Raspberry___healthy",
}


def _model_available():
    return os.path.exists(MODEL_PATH)


_keras_model = None


def _get_model():
    global _keras_model
    if _keras_model is None and _model_available():
        from tensorflow.keras.models import load_model
        _keras_model = load_model(MODEL_PATH)
    return _keras_model


def _normalize(name):
    """Lowercase, alphanumeric-only key so 'Tomato___Early_blight',
    'Tomato_Early_blight' and 'Tomato - Early Blight' all match the same
    entry - different downloads of PlantVillage use slightly different
    folder-naming styles."""
    return "".join(ch for ch in name.lower() if ch.isalnum())


_NORMALIZED_INFO = {_normalize(k): v for k, v in DISEASE_INFO.items()}


def _lookup_info(class_name):
    norm = _normalize(class_name)
    if norm in _NORMALIZED_INFO:
        return _NORMALIZED_INFO[norm]
    if "healthy" in norm:
        return DISEASE_INFO["__healthy__"]
    return DISEASE_INFO["__generic__"]


def _predict_real_cnn(image_path):
    """Mode 1: real trained CNN inference."""
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    model = _get_model()
    img = Image.open(image_path).convert("RGB").resize((224, 224))
    arr = np.array(img).astype("float32")
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)

    preds = model.predict(arr, verbose=0)[0]
    top_idx = int(np.argmax(preds))
    confidence = float(preds[top_idx]) * 100
    class_name = CLASS_NAMES[top_idx]
    return class_name, confidence, "cnn"


def _predict_demo_heuristic(image_path, selected_crop=None):
    """
    Mode 2: works today without any training data.
    Uses HSV color analysis to estimate how much of the leaf shows
    brown/yellow/black necrotic discoloration versus healthy green tissue,
    then reports the most common disease for that crop if discoloration is
    high, or a "healthy" result if the leaf looks predominantly green.
    """
    import cv2

    img = Image.open(image_path).convert("RGB")
    img = img.resize((300, 300))
    arr = np.array(img)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)

    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Healthy green leaf tissue: hue roughly 35-90 in OpenCV's 0-179 scale
    green_mask = (h >= 30) & (h <= 95) & (s > 40) & (v > 40)

    # Brown / yellow / necrotic tissue: hue roughly 0-35 (browns/yellows) with
    # some saturation, or very dark/black lesions (low value)
    brown_yellow_mask = (h < 35) & (s > 40) & (v > 30)
    dark_lesion_mask = (v < 60) & (s > 20)

    disease_mask = brown_yellow_mask | dark_lesion_mask

    total_leaf_pixels = int(np.sum(green_mask | disease_mask)) or 1
    diseased_ratio = float(np.sum(disease_mask)) / total_leaf_pixels

    crop = selected_crop if selected_crop in _SPOT_DISEASE_BY_CROP or selected_crop in _HEALTHY_BY_CROP else None

    if diseased_ratio < 0.06:
        class_name = _HEALTHY_BY_CROP.get(crop, "Tomato___healthy")
        # Confidence scaled so a very clean leaf reads high, borderline reads lower
        confidence = float(np.clip(96 - diseased_ratio * 300, 70, 99))
    else:
        class_name = _SPOT_DISEASE_BY_CROP.get(crop, "Tomato___Early_blight")
        # More discoloration -> higher reported confidence, capped sensibly
        confidence = float(np.clip(55 + diseased_ratio * 120, 55, 98))

    return class_name, round(confidence, 2), "demo_heuristic"


def predict_disease(image_path, selected_crop=None):
    """
    Main entry point used by app.py.

    Returns a dict:
    {
        "class_name": "...",
        "crop": "...",
        "disease": "...",
        "confidence": 96.35,
        "status": "Diseased" | "Healthy",
        "about": "...",
        "prevention": [...],
        "mode": "cnn" | "demo_heuristic"
    }
    """
    if _model_available():
        class_name, confidence, mode = _predict_real_cnn(image_path)
    else:
        class_name, confidence, mode = _predict_demo_heuristic(image_path, selected_crop)

    info = _lookup_info(class_name)
    status = "Healthy" if "healthy" in class_name.lower() else "Diseased"

    return {
        "class_name": class_name,
        "crop": info["crop"],
        "disease": info["disease"],
        "confidence": round(confidence, 2),
        "status": status,
        "about": info["about"],
        "prevention": info["prevention"],
        "mode": mode,
    }
