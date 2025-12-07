import cv2
import numpy as np
from collections import deque
from threading import Thread
import time
import os

# ----------------- USER SETTINGS -----------------
ALERT_SOUND = "alert.mp3"       # the mp3 file that must be in same folder
DETECTION_FRAMES_REQUIRED = 6   # consecutive frames required to confirm
ALERT_COOLDOWN = 6              # seconds between alerts
MIN_CONTOUR_AREA = 800          # minimum area for a candidate
MAX_CONTOUR_AREA = 500000       # maximum (avoid huge reflections)
# contour_area / convex_hull_area (lower ~ flame)
SOLIDITY_THRESHOLD = 0.4
ASPECT_RATIO_RANGE = (0.3, 3.0)  # width/height allowed
FLICKER_WINDOW = 8              # frames to compute brightness std (short-term)
# pixel-intensity std dev threshold — tune for your camera
FLICKER_STD_THRESHOLD = 8.0
SAVE_ALERT_SNAPSHOT = True
SNAPSHOT_DIR = "alerts"
# -------------------------------------------------

if SAVE_ALERT_SNAPSHOT:
    os.makedirs(SNAPSHOT_DIR, exist_ok=True)

# ---------------- PYGAME AUDIO SETUP ----------------
# pip install pygame
_pygame_ok = False
try:
    import pygame
    try:
        # Initialize mixer. Provide default params; adjust if needed.
        pygame.mixer.init()
        _pyg_args_ok = True
    except Exception as e:
        _pyg_args_ok = False
        print("pygame.mixer.init() failed:", e)

    if _pyg_args_ok:
        if os.path.exists(ALERT_SOUND):
            try:
                pygame.mixer.music.load(ALERT_SOUND)
                _pygame_ok = True
                print("Pygame: alert.mp3 loaded successfully.")
            except Exception as e:
                print("Pygame failed to load alert.mp3:", e)
                _pygame_ok = False
        else:
            print(
                f"Pygame: alert sound not found at '{ALERT_SOUND}'. Make sure it exists.")
            _pygame_ok = False
    else:
        _pygame_ok = False
except Exception as e:
    print("Pygame import failed:", e)
    _pygame_ok = False


def play_sound_nonblocking(sound_file):
    """
    Play sound_file non-blocking using pygame.
    If pygame or the file is not available, prints an informative message.
    """
    if not _pygame_ok:
        # graceful fallback message
        print("ALERT (sound unavailable):", sound_file)
        return

    try:
        # stop current playback if playing
        if pygame.mixer.music.get_busy():
            pygame.mixer.music.stop()
            # very small sleep can help on some systems, but keep minimal
            time.sleep(0.01)

        # reload only if a different file is requested (keeps preloaded fast)
        if os.path.basename(sound_file) != os.path.basename(ALERT_SOUND):
            if os.path.exists(sound_file):
                pygame.mixer.music.load(sound_file)
            else:
                print("Requested sound file not found:", sound_file)
                return

        # start playback (non-blocking)
        pygame.mixer.music.play()
    except Exception as e:
        print("Sound playback error (pygame):", e)


# --------------- VIDEO & DETECTION SETUP ----------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam (index 0).")

# Background subtractor for motion detection
bg_sub = cv2.createBackgroundSubtractorMOG2(
    history=200, varThreshold=50, detectShadows=False)

# For flicker: keep brightness history
frame_buffer = deque(maxlen=FLICKER_WINDOW)

# Debounce counter
consecutive_detected = 0
last_alert_time = 0
frame_index = 0

print("Starting improved fire detection. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame read failed; exiting.")
        break

    frame_index += 1
    frame = cv2.resize(frame, (640, 480))
    display = frame.copy()

    # Add to frame buffer (grayscale)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame_buffer.append(gray.astype(np.float32))

    # 1) Color mask (HSV ranges tuned for flame colors)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0, 100, 120])    # red/orange lower
    upper1 = np.array([25, 255, 255])   # yellowish upper
    lower2 = np.array([160, 100, 120])  # wrap-around red
    upper2 = np.array([179, 255, 255])
    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    color_mask = cv2.bitwise_or(mask1, mask2)

    # morphological clean
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    color_mask = cv2.morphologyEx(
        color_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    color_mask = cv2.morphologyEx(
        color_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 2) Motion mask via background subtractor
    fg_mask = bg_sub.apply(frame)
    fg_mask = cv2.morphologyEx(
        fg_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

    # 3) Combine masks: candidate pixels must be colored AND moving
    combined = cv2.bitwise_and(color_mask, fg_mask)

    # 4) Find contours in the combined mask
    contours, _ = cv2.findContours(
        combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_CONTOUR_AREA or area > MAX_CONTOUR_AREA:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        aspect = (w / float(h + 1e-6))
        if not (ASPECT_RATIO_RANGE[0] <= aspect <= ASPECT_RATIO_RANGE[1]):
            continue

        # Solidity
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        if hull_area <= 0:
            continue
        solidity = float(area) / hull_area

        # Brightness flicker (std of mean brightness)
        flicker_std = 0.0
        if len(frame_buffer) >= 3:
            roi_means = []
            for fb in frame_buffer:
                fx1, fy1 = max(0, x), max(0, y)
                fx2, fy2 = min(frame.shape[1], x+w), min(frame.shape[0], y+h)
                if fx2 <= fx1 or fy2 <= fy1:
                    continue
                roi = fb[fy1:fy2, fx1:fx2]
                if roi.size == 0:
                    continue
                roi_means.append(float(np.mean(roi)))
            if len(roi_means) >= 2:
                flicker_std = float(np.std(roi_means))

        # Check heuristics
        if solidity < 0.95 and flicker_std >= FLICKER_STD_THRESHOLD:
            candidates.append((cnt, (x, y, w, h), area, solidity, flicker_std))
        else:
            # Fallback check: accept if very low solidity and strong color
            mask_cnt = np.zeros_like(color_mask)
            cv2.drawContours(mask_cnt, [cnt], -1, 255, -1)
            mean_val = cv2.mean(hsv[:, :, 2], mask=mask_cnt)[
                0]  # V channel mean
            if solidity < SOLIDITY_THRESHOLD and mean_val > 160:
                candidates.append(
                    (cnt, (x, y, w, h), area, solidity, flicker_std))

    # Mark candidates on display
    fire_found = False
    for cnt, (x, y, w, h), area, solidity, flicker_std in candidates:
        fire_found = True
        cv2.rectangle(display, (x, y), (x+w, y+h), (0, 0, 255), 2)
        cv2.putText(display, f"FIRE? A:{int(area)} S:{solidity:.2f} Fstd:{flicker_std:.1f}",
                    (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    # Debounce logic
    if fire_found:
        consecutive_detected += 1
    else:
        consecutive_detected = max(0, consecutive_detected - 1)

    # Trigger alert if sustained detection
    now = time.time()
    if consecutive_detected >= DETECTION_FRAMES_REQUIRED and (now - last_alert_time) > ALERT_COOLDOWN:
        print("🔥 FIRE ALERT! — confirmed by combined heuristics.")
        last_alert_time = now
        consecutive_detected = 0

        # Non-blocking sound call
        # We launch a tiny thread so any tiny mixer re-load doesn't block the main loop
        Thread(target=play_sound_nonblocking, args=(
            ALERT_SOUND,), daemon=True).start()

        # save snapshot
        if SAVE_ALERT_SNAPSHOT:
            fname = os.path.join(SNAPSHOT_DIR, f"alert_{int(now)}.jpg")
            cv2.imwrite(fname, frame)
            print("Saved snapshot:", fname)

    # Visualization windows
    cv2.imshow("Camera", display)
    cv2.imshow("Color Mask", color_mask)
    cv2.imshow("Motion Mask", fg_mask)
    cv2.imshow("Combined", combined)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
if _pygame_ok:
    pygame.mixer.quit()
