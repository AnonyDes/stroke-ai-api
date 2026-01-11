import mediapipe as mp
import cv2
import json
from pathlib import Path

mp_face = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True
)

DATA = Path("dataset/gold")
OUT = Path("annotations")
OUT.mkdir(exist_ok=True)

for label in ["stroke", "normal"]:
    for img_path in (DATA / label).glob("*"):
        img = cv2.imread(str(img_path))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = mp_face.process(rgb)

        if not res.multi_face_landmarks:
            continue

        h, w, _ = img.shape
        lm = res.multi_face_landmarks[0]

        landmarks = {
            i: {"x": int(p.x * w), "y": int(p.y * h)}
            for i, p in enumerate(lm.landmark)
        }

        with open(OUT / f"{img_path.stem}.json", "w") as f:
            json.dump({
                "image": img_path.name,
                "label": label,
                "landmarks": landmarks,
                "verified": False
            }, f, indent=2)
