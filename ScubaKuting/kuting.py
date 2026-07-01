import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
import urllib.request
import math
import numpy as np

# 1. Setup Model
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading model, wait lang...", flush=True)
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

# 2. MediaPipe setup
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2
)
detector = vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4), (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12), (9,13),(13,14),(14,15),(15,16),
    (0,17),(13,17),(17,18),(18,19),(19,20),
]

# Gesture Logic
def is_fist(hand_lms):
    wrist = hand_lms[0]
    return all(math.sqrt((hand_lms[tip].x - wrist.x)**2 + (hand_lms[tip].y - wrist.y)**2) < 0.25 for tip in [8, 12, 16, 20])

def is_open_palm(hand_lms):
    return all(hand_lms[tip].y < hand_lms[base].y for tip, base in [(8, 6), (12, 10), (16, 14), (20, 18)])

# --- CHROMA KEY OVERLAY (4 CATS VERSION) ---
def overlay_cat(background, cat_frame, x_offset, y_offset):
    cat_w, cat_h = 220, 240 # Made them bigger as requested
    cat_frame = cv2.resize(cat_frame, (cat_w, cat_h))
    
    rows, cols, _ = cat_frame.shape
    # Ensure ROI stays within camera frame bounds
    if y_offset + rows > background.shape[0] or x_offset + cols > background.shape[1]:
        return background
        
    roi = background[y_offset:y_offset+rows, x_offset:x_offset+cols]

    hsv = cv2.cvtColor(cat_frame, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 40, 40]) # Wider green range for better transparency
    upper_green = np.array([85, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    mask_inv = cv2.bitwise_not(mask)

    bg_part = cv2.bitwise_and(roi, roi, mask=mask)
    fg_part = cv2.bitwise_and(cat_frame, cat_frame, mask=mask_inv)

    dst = cv2.add(bg_part, fg_part)
    background[y_offset:y_offset+rows, x_offset:x_offset+cols] = dst
    return background

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cat_cap = cv2.VideoCapture('greenGato.mp4')
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

cat_active = False
fist_counter = 0
palm_counter = 0

print("Naimbag nga aldaw! 🐱", flush=True)

while cap.isOpened():
    success, frame = cap.read()
    if not success: continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    result = detector.detect(mp_img)

    hay_punio = False
    hay_palma = False

    if result.hand_landmarks:
        for hand in result.hand_landmarks:
            # --- RESTORED SKELETON TRACING ---
            for c in HAND_CONNECTIONS:
                x1, y1 = int(hand[c[0]].x * w), int(hand[c[0]].y * h)
                x2, y2 = int(hand[c[1]].x * w), int(hand[c[1]].y * h)
                cv2.line(frame, (x1, y1), (x2, y2), (220, 220, 220), 2, cv2.LINE_AA)
            for lm in hand:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 5, (0, 60, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 5, (255, 255, 255), 1, cv2.LINE_AA)
            
            if is_fist(hand): hay_punio = True
            elif is_open_palm(hand): hay_palma = True

    # State counters
    if hay_punio:
        fist_counter += 1
        palm_counter = 0
    elif hay_palma:
        palm_counter += 1
        fist_counter = 0

    if fist_counter >= 6: cat_active = True
    if palm_counter >= 6: cat_active = False

    # Overlay 4 Cats
    if cat_active:
        current_frame = cat_cap.get(cv2.CAP_PROP_POS_FRAMES)
        cat_cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame + 2) 
    
        ret_v, c_frame = cat_cap.read()
        
        # FIX: If video ends, loop back to the first frame
        if not ret_v:
            cat_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret_v, c_frame = cat_cap.read()
        
        if ret_v:
            # Positioned in the four corners of the feed
            frame = overlay_cat(frame, c_frame, 10, 10)     # Top Left
            frame = overlay_cat(frame, c_frame, 410, 10)    # Top Right
            frame = overlay_cat(frame, c_frame, 10, 230)    # Bottom Left
            frame = overlay_cat(frame, c_frame, 410, 230)   # Bottom Right

    # --- RESTORED INDICATORS ---
    status_text = "SCUBACAT: ACTIVE 🐱" if cat_active else "STATUS: STANDBY"
    color = (0, 255, 180) if cat_active else (200, 200, 200)
    cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    cv2.putText(frame, "Fist=ON | Palm=OFF", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.imshow("Main Feed", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cat_cap.release()
cv2.destroyAllWindows()