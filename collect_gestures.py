"""
STEP 1 - Record examples of your gestures.

Run:  python collect_gestures.py

Press a number key (see the list on screen) -> after a 2-second countdown it
records your hand for about 5 seconds. While it records, keep doing that gesture
but MOVE A LITTLE: tilt your hand, turn it, go closer and further away. Variety
is what makes the model reliable.

Tips:
  - Record every gesture at least 3 times (in different spots, different lighting,
    both hands if you'll use both).
  - Record "none" (key 0) the MOST: relaxed hand, half-made gestures, your hand
    moving between gestures. This teaches it when NOT to do anything.
  - U = undo the last recording.   Q or Esc = save and quit.

Everything is saved to data/gesture_data.npz after each recording.
"""

import os
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

from gesture_common import (DATA_FILE, GESTURES, features, mp_draw, mp_hands,
                            open_camera, put_text)

RECORD_FRAMES = 150   # frames per recording (~5 seconds)
COUNTDOWN = 2.0       # seconds to get your hand ready


def load_data():
    if os.path.exists(DATA_FILE):
        d = np.load(DATA_FILE)
        return list(d["X"]), [str(v) for v in d["y"]], [int(v) for v in d["s"]]
    return [], [], []


def save_data(X, y, s):
    os.makedirs(os.path.dirname(DATA_FILE), exist_ok=True)
    np.savez(DATA_FILE,
             X=np.array(X, dtype=np.float32).reshape(len(X), -1) if X else np.zeros((0, 60), np.float32),
             y=np.array(y, dtype=str), s=np.array(s, dtype=np.int32))


def stats(y, s):
    frames = Counter(y)
    recordings = defaultdict(set)
    for name, sess in zip(y, s):
        recordings[name].add(sess)
    return frames, {k: len(v) for k, v in recordings.items()}


def main():
    X, y, s = load_data()
    session = (max(s) + 1) if s else 0
    keymap = {ord(key): name for name, key, _ in GESTURES}
    howto = {name: desc for name, _, desc in GESTURES}
    undo_stack = []
    frames, recs = stats(y, s)

    mode, target, t0, count, start_len = "idle", None, 0.0, 0, 0
    note, note_time = "Press a number key to record a gesture", time.time()

    cap = open_camera()
    if not cap.isOpened():
        print("Could not open the webcam. Close other apps using it (Zoom, Teams, Camera).")
        return

    with mp_hands.Hands(max_num_hands=1, model_complexity=1,
                        min_detection_confidence=0.6, min_tracking_confidence=0.5) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Lost the camera feed.")
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            now = time.time()

            hand = None
            if result.multi_hand_landmarks:
                hand = (result.multi_hand_landmarks[0].landmark,
                        result.multi_handedness[0].classification[0].label)
                mp_draw.draw_landmarks(frame, result.multi_hand_landmarks[0],
                                       mp_hands.HAND_CONNECTIONS)

            if mode == "countdown" and now - t0 >= COUNTDOWN:
                mode = "recording"
            if mode == "recording" and hand:
                X.append(features(*hand))
                y.append(target)
                s.append(session)
                count += 1
                if count >= RECORD_FRAMES:
                    undo_stack.append(start_len)
                    session += 1
                    save_data(X, y, s)
                    frames, recs = stats(y, s)
                    mode = "idle"
                    note, note_time = f"Saved {count} frames of '{target}'", now

            # ---------- display ----------
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (300, 30 + 22 * len(GESTURES)), (20, 20, 20), -1)
            frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
            put_text(frame, "key  gesture       frames  recs", (8, 20), 0.45, (180, 180, 180), 1)
            for i, (name, key, _) in enumerate(GESTURES):
                n_rec = recs.get(name, 0)
                color = (0, 220, 0) if n_rec >= 3 else ((0, 200, 255) if n_rec else (160, 160, 160))
                put_text(frame, f" {key}   {name:<12} {frames.get(name, 0):>5}   {n_rec}",
                         (8, 42 + 22 * i), 0.45, color, 1)

            if mode == "countdown":
                put_text(frame, f"Get ready: {target}  {COUNTDOWN - (now - t0):.1f}",
                         (10, h - 50), 0.8, (0, 255, 255))
                put_text(frame, howto[target], (10, h - 20), 0.55)
            elif mode == "recording":
                put_text(frame, f"RECORDING {target}  {count}/{RECORD_FRAMES}",
                         (10, h - 50), 0.8, (0, 0, 255))
                put_text(frame, "Keep the gesture, but tilt / turn / move closer + further"
                         if hand else "No hand seen - paused", (10, h - 20), 0.55)
                cv2.circle(frame, (w - 25, 25), 10, (0, 0, 255), -1)
            elif now - note_time < 4:
                put_text(frame, note, (10, h - 20), 0.6, (0, 255, 255))
            else:
                put_text(frame, "Number = record   U = undo   Q = save & quit",
                         (10, h - 20), 0.6, (200, 200, 200))

            cv2.imshow("Record gestures", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if mode == "idle" and key in keymap:
                mode, target, t0, count, start_len = "countdown", keymap[key], now, 0, len(X)
            elif mode == "idle" and key == ord("u") and undo_stack:
                cut = undo_stack.pop()
                removed = y[cut] if cut < len(y) else "?"
                del X[cut:], y[cut:], s[cut:]
                save_data(X, y, s)
                frames, recs = stats(y, s)
                note, note_time = f"Removed the last '{removed}' recording", now

    if mode == "recording" and count:  # quitting mid-recording: drop the partial one
        del X[start_len:], y[start_len:], s[start_len:]
    save_data(X, y, s)
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {len(X)} frames to {DATA_FILE}")
    print("Next step:  python train_model.py")


if __name__ == "__main__":
    main()
