import numpy as np
from .asymmetry_features import extract_asymmetry_features

def extract_hybrid_features(landmarks):
    """
    landmarks: (468, 3) MediaPipe landmarks
    Returns: (1440,) hybrid feature vector
    """

    # Medical asymmetry features (6,)
    asymmetry = extract_asymmetry_features(landmarks)

    # Flatten landmarks (468 × 3 = 1404)
    flat_landmarks = landmarks.flatten()

    # Concatenate
    hybrid = np.concatenate([asymmetry, flat_landmarks])

    return hybrid
