import cv2
import math                      # new
import time
import numpy as np               # new
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


def head_angles(matrix):         # new
    rot = np.array(matrix)[:3, :3]
    rot = rot / np.linalg.norm(rot, axis=0)
    pitch = math.degrees(math.atan2(rot[2, 1], rot[2, 2]))
    yaw = math.degrees(math.atan2(-rot[2, 0], math.hypot(rot[2, 1], rot[2, 2])))
    return yaw, pitch


options = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    output_facial_transformation_matrixes=True,   # new
)
landmarker = vision.FaceLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(mp_image, int(time.monotonic() * 1000))

    if result.face_landmarks:
        h, w, _ = frame.shape
        for lm in result.face_landmarks[0]:
            px = int(lm.x * w)
            py = int(lm.y * h)
            cv2.circle(frame, (px, py), 1, (0, 255, 0), -1)

        # --- new: head angles ---
        if result.facial_transformation_matrixes:
            yaw, pitch = head_angles(result.facial_transformation_matrixes[0])
            cv2.putText(frame, f"yaw {yaw:+.0f}  pitch {pitch:+.0f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Focus Checker", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
landmarker.close()
cv2.destroyAllWindows()