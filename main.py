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
EYE_H_LIMIT = 0.5       # horizontal eye limit (score units, not degrees)
EYE_V_LIMIT = 0.5       # vertical eye limit
HEAD_WEIGHT = 0.3       # NEW: how much head position matters
EYE_WEIGHT = 0.7        # NEW: how much eye position matters (keep the two summing to 1)
HEAD_HARD_LIMIT = 2.0   # NEW: head turned this many times its limit = away, whatever the eyes say
ALPHA = 0.3             # smoothing, 0-1 (lower = smoother but slower)
GRACE_SECONDS = 1.0     # how long you must look away before it counts
USE_EYES = True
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


def get_eye_gaze(blendshapes):
    s = {b.category_name: b.score for b in blendshapes}
    horiz = ((s.get("eyeLookOutLeft", 0.0) + s.get("eyeLookInRight", 0.0))
             - (s.get("eyeLookInLeft", 0.0) + s.get("eyeLookOutRight", 0.0))) / 2
    vert = ((s.get("eyeLookUpLeft", 0.0) + s.get("eyeLookUpRight", 0.0))
            - (s.get("eyeLookDownLeft", 0.0) + s.get("eyeLookDownRight", 0.0))) / 2
    blink = (s.get("eyeBlinkLeft", 0.0) + s.get("eyeBlinkRight", 0.0)) / 2
    return horiz, vert, blink


# NEW: replaces is_looking(). Returns (combined, head_score, eye_score).
def gaze_score(yaw, pitch, eye_h, eye_v, have_eyes):
    head_score = max(abs(yaw) / YAW_LIMIT, abs(pitch) / PITCH_LIMIT)
    if not have_eyes:
        return head_score, head_score, 0.0       # fall back to head only
    eye_score = max(abs(eye_h) / EYE_H_LIMIT, abs(eye_v) / EYE_V_LIMIT)
    combined = HEAD_WEIGHT * head_score + EYE_WEIGHT * eye_score
    return combined, head_score, eye_score


options = vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    output_facial_transformation_matrixes=True,
    output_face_blendshapes=True,
)
landmarker = vision.FaceLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

last_ts = -1
total_away = 0.0
last_time = time.perf_counter()
smooth_yaw = smooth_pitch = None
neutral_yaw = neutral_pitch = 0.0
not_looking_since = None
smooth_eye_h = smooth_eye_v = None
neutral_eye_h = neutral_eye_v = 0.0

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

    looking = False
    have_head = False                              # NEW
    have_eyes = False                              # NEW
    yaw = pitch = 0.0
    eye_h = eye_v = 0.0
    combined = head_score = eye_score = 0.0        # NEW

    if result.face_landmarks:
        if SHOW_LANDMARKS:
            h, w, _ = frame.shape
            for lm in result.face_landmarks[0]:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 1, (0, 255, 0), -1)

        if result.facial_transformation_matrixes:
            raw_yaw, raw_pitch = head_angles(result.facial_transformation_matrixes[0])

            if smooth_yaw is None:
                smooth_yaw, smooth_pitch = raw_yaw, raw_pitch
            else:
                smooth_yaw += ALPHA * angle_diff(raw_yaw, smooth_yaw)
                smooth_pitch += ALPHA * angle_diff(raw_pitch, smooth_pitch)

            yaw = angle_diff(smooth_yaw, neutral_yaw)
            pitch = angle_diff(smooth_pitch, neutral_pitch)
            have_head = True

        if USE_EYES and result.face_blendshapes:
            raw_h, raw_v, blink = get_eye_gaze(result.face_blendshapes[0])
            if blink < 0.5:                        # skip frames where you're blinking
                if smooth_eye_h is None:
                    smooth_eye_h, smooth_eye_v = raw_h, raw_v
                else:
                    smooth_eye_h += ALPHA * (raw_h - smooth_eye_h)
                    smooth_eye_v += ALPHA * (raw_v - smooth_eye_v)
            if smooth_eye_h is not None:
                eye_h = smooth_eye_h - neutral_eye_h
                eye_v = smooth_eye_v - neutral_eye_v
                have_eyes = True

        # NEW: one combined decision instead of "head OK and eyes OK"
        if have_head:
            combined, head_score, eye_score = gaze_score(yaw, pitch, eye_h, eye_v, have_eyes)
            looking = combined < 1.0 and head_score < HEAD_HARD_LIMIT

    now = time.perf_counter()
    dt = now - last_time
    last_time = now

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
    cv2.putText(frame, f"eye h {eye_h:+.2f}  eye v {eye_v:+.2f}", (10, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(frame, f"score {combined:.2f}  (head {head_score:.2f}  eyes {eye_score:.2f})",
                (10, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)    # NEW

    cv2.imshow("Focus Checker", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("c") and smooth_yaw is not None:
        neutral_yaw = smooth_yaw
        neutral_pitch = smooth_pitch
        if smooth_eye_h is not None:
            neutral_eye_h = smooth_eye_h
            neutral_eye_v = smooth_eye_v
        print(f"Calibrated: yaw {neutral_yaw:.1f}, pitch {neutral_pitch:.1f}")
    if key == ord("r"):
        total_away = 0.0

cap.release()
landmarker.close()
cv2.destroyAllWindows()