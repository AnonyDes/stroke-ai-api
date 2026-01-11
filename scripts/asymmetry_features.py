import numpy as np

# MediaPipe landmark indices (official)
LEFT_EYE = [33, 160, 158, 133]
RIGHT_EYE = [362, 385, 387, 263]

LEFT_MOUTH = 61
RIGHT_MOUTH = 291

NOSE_TIP = 1
CHIN = 152
FOREHEAD = 10

def _vertical_distance(p1, p2):
    """Calculates the absolute vertical difference between two points."""
    return abs(p1[1] - p2[1])

def extract_asymmetry_features(landmarks):
    """
    landmarks: numpy array of shape (468, 3) or flattened array of 1404 elements.
    returns: numpy array of medical asymmetry features.
    """
    # --- FIX: Ensure landmarks is a 2D numpy array (468 points, 3 coordinates each) ---
    landmarks = np.array(landmarks)
    if landmarks.ndim == 1:
        # Reshapes flattened (1404,) array to (468, 3)
        landmarks = landmarks.reshape(-1, 3)

    # ---------- Eyes ----------
    # Using specific indices for upper and lower eyelid centers
    left_eye_top = landmarks[160]
    left_eye_bottom = landmarks[158]
    right_eye_top = landmarks[385]
    right_eye_bottom = landmarks[387]

    left_eye_opening = _vertical_distance(left_eye_top, left_eye_bottom)
    right_eye_opening = _vertical_distance(right_eye_top, right_eye_bottom)

    eye_asymmetry = abs(left_eye_opening - right_eye_opening)

    # ---------- Mouth ----------
    left_mouth_y = landmarks[LEFT_MOUTH][1]
    right_mouth_y = landmarks[RIGHT_MOUTH][1]

    mouth_asymmetry = abs(left_mouth_y - right_mouth_y)

    # ---------- Nose deviation ----------
    nose_x = landmarks[NOSE_TIP][0]
    mid_x = (landmarks[LEFT_MOUTH][0] + landmarks[RIGHT_MOUTH][0]) / 2

    nose_deviation = abs(nose_x - mid_x)

    # ---------- Face tilt ----------
    forehead = landmarks[FOREHEAD][:2]
    chin = landmarks[CHIN][:2]

    dx = chin[0] - forehead[0]
    dy = chin[1] - forehead[1]

    # Calculate angle in radians
    face_tilt = np.arctan2(dx, dy) 

    # ---------- Feature vector ----------
    features = np.array([
        left_eye_opening,
        right_eye_opening,
        eye_asymmetry,
        mouth_asymmetry,
        nose_deviation,
        face_tilt
    ])

    return features