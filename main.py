import cv2
import math
import time
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------- Settings ----------------
YAW_LIMIT = 25          # degrees left/right from your calibrated pose
PITCH_LIMIT = 20        # degrees up/down from your calibrated pose
ALPHA = 0.3             # NEW: smoothing, 0-1 (lower = smoother but slower)
GRACE_SECONDS = 1.0     # NEW: how long you must look away before it counts
SHOW_LANDMARKS = True
# ------------------------------------------


def head_angles(matrix):
    rot = np.array(matrix)[:3, :3]
    rot = rot / np.linalg.norm(rot, axis=0)
    pitch = math.degrees(math.atan2(rot[2, 1], rot[2, 2]))
    yaw = math.degrees(math.atan2(-rot[2, 0], math.hypot(rot[2, 1], rot[2, 2])))
    return yaw, pitch


def angle_diff(a, b):
    return (a - b + 180) % 360 - 180


def is_looking(yaw, pitch):
    return abs(yaw) < YAW_LIMIT and abs(pitch) < PITCH_LIMIT


options = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    output_facial_transformation_matrixes=True,
)
landmarker = vision.FaceLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

last_ts = -1                         # last timestamp given to MediaPipe
total_away = 0.0                     # seconds spent away, all time
last_time = time.perf_counter()      # when the previous frame was processed
smooth_yaw = smooth_pitch = None     # NEW: smoothed angles (None until first face)
neutral_yaw = neutral_pitch = 0.0    # your calibrated "looking at screen" pose
not_looking_since = None             # NEW: when the current look-away began

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    ts = int(time.perf_counter() * 1000)
    if ts <= last_ts:
        ts = last_ts + 1
    last_ts = ts
    result = landmarker.detect_for_video(mp_image, ts)

    looking = False                  # assume away until proven otherwise
    yaw = pitch = 0.0

    if result.face_landmarks:
        if SHOW_LANDMARKS:
            h, w, _ = frame.shape
            for lm in result.face_landmarks[0]:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 1, (0, 255, 0), -1)

        if result.facial_transformation_matrixes:
            raw_yaw, raw_pitch = head_angles(result.facial_transformation_matrixes[0])

            # NEW: exponential moving average (wrap-safe thanks to angle_diff)
            if smooth_yaw is None:
                smooth_yaw, smooth_pitch = raw_yaw, raw_pitch
            else:
                smooth_yaw += ALPHA * angle_diff(raw_yaw, smooth_yaw)
                smooth_pitch += ALPHA * angle_diff(raw_pitch, smooth_pitch)

            yaw = angle_diff(smooth_yaw, neutral_yaw)
            pitch = angle_diff(smooth_pitch, neutral_pitch)
            looking = is_looking(yaw, pitch)

    now = time.perf_counter()
    dt = now - last_time
    last_time = now

    # NEW: grace period
    if looking:
        not_looking_since = None
        away = False
    else:
        if not_looking_since is None:
            not_looking_since = now
        away = (now - not_looking_since) >= GRACE_SECONDS

    if away:
        total_away += dt

    if looking:
        label, color = "LOOKING", (0, 200, 0)
    elif away:
        label, color = "AWAY", (0, 0, 255)
    else:
        label, color = "...", (0, 165, 255)

    minutes, seconds = divmod(int(total_away), 60)

    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(frame, f"Total away {minutes:02d}:{seconds:02d}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"yaw {yaw:+.0f}  pitch {pitch:+.0f}", (10, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Focus Checker", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("c") and smooth_yaw is not None:   # calibrate
        neutral_yaw = smooth_yaw
        neutral_pitch = smooth_pitch
        print(f"Calibrated: yaw {neutral_yaw:.1f}, pitch {neutral_pitch:.1f}")
    if key == ord("r"):                              # reset the away total
        total_away = 0.0

cap.release()
landmarker.close()
cv2.destroyAllWindows()