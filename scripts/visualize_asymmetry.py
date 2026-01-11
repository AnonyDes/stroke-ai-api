import cv2
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

# Key landmark indices (MediaPipe Face Mesh)
LEFT_EYE = [33, 133]
RIGHT_EYE = [362, 263]
MOUTH_LEFT = 61
MOUTH_RIGHT = 291
NOSE_TIP = 1

def visualize_asymmetry(image_path, output_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError("Could not read image")

    h, w, _ = image.shape
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if not results.multi_face_landmarks:
        raise ValueError("No face detected")

    landmarks = results.multi_face_landmarks[0]

    pts = []
    for lm in landmarks.landmark:
        x = int(lm.x * w)
        y = int(lm.y * h)
        pts.append((x, y))

    pts = np.array(pts)

    # Draw all landmarks
    for (x, y) in pts:
        cv2.circle(image, (x, y), 1, (0, 255, 0), -1)

    # Compute face center line
    nose_x = pts[NOSE_TIP][0]
    cv2.line(image, (nose_x, 0), (nose_x, h), (255, 0, 0), 2)

    # Mouth asymmetry
    ml = pts[MOUTH_LEFT]
    mr = pts[MOUTH_RIGHT]
    cv2.line(image, tuple(ml), tuple(mr), (0, 0, 255), 2)

    # Eye alignment
    le = np.mean(pts[LEFT_EYE], axis=0).astype(int)
    re = np.mean(pts[RIGHT_EYE], axis=0).astype(int)
    cv2.line(image, tuple(le), tuple(re), (255, 255, 0), 2)

    cv2.imwrite(str(output_path), image)
    return output_path
