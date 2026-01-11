from fastapi import FastAPI, File, UploadFile
import shutil
from pathlib import Path
import joblib
import numpy as np

from .mediapipe_landmarks import extract_face_landmarks
from .asymmetry_features import extract_asymmetry_features
from .visualize_asymmetry import visualize_asymmetry

app = FastAPI()

MODEL_PATH = Path("models/stroke_hybrid_model.joblib")
UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

model = joblib.load(MODEL_PATH)

EXPECTED_FEATURES = model.n_features_in_

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_path = UPLOAD_DIR / file.filename

    with open(image_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # --- Feature extraction ---
    landmarks = extract_face_landmarks(image_path)
    if landmarks is None:
        return {"error": "No face detected"}

    asymmetry = extract_asymmetry_features(landmarks)
    landmarks = landmarks.flatten()
    asymmetry = np.array(asymmetry).flatten()

    features = np.concatenate([landmarks, asymmetry]).reshape(1, -1)


    if features.shape[1] != EXPECTED_FEATURES:
        return {
            "error": f"Feature mismatch: got {features.shape[1]}, expected {EXPECTED_FEATURES}"
        }

    # --- Prediction ---
    probability = float(model.predict_proba(features)[0][1])

    # --- Risk thresholding (IMPORTANT) ---
    if probability < 0.4:
        risk = "LOW"
        advice = "No strong facial asymmetry detected"
    elif probability < 0.65:
        risk = "MODERATE"
        advice = "Mild asymmetry detected — monitor symptoms"
    else:
        risk = "HIGH"
        advice = "Strong asymmetry detected — consult a doctor"

    # --- Visualization ---
    output_image = OUTPUT_DIR / f"overlay_{file.filename}"
    visualize_asymmetry(image_path, output_image)

    return {
        "risk_score": round(probability, 3),
        "risk_level": risk,
        "recommendation": advice,
        "overlay_image": str(output_image)
    }
