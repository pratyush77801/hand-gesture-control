"""
STEP 3 - Control your PC with the gestures YOU trained.

Run:  python gesture_control.py      (after collect_gestures.py and train_model.py)

Gestures -> actions (control starts OFF):
  rock         hold ~0.5s  -> turn control ON / OFF
  point                    -> move mouse (keep your palm inside the blue box)
  click                    -> fold your index finger while pointing = left click
                              (fold twice quickly = double-click)
  scroll                   -> move hand up/down from where you started
  palm   held still        -> play / pause
  palm   swipe left/right  -> left / right arrow key
  palm   swipe down / up   -> minimize / maximize current window
  palm + palm (both hands) -> spread apart = zoom in, bring together = zoom out
  fist                     -> mute / unmute
  thumbs_up / thumbs_down  -> volume up / down (hold)
  peace                    -> screenshot

While pointing, folding your finger is a CLICK, not a fist. To mute, open your
hand first. Touching your real mouse pauses the gesture cursor for a second.
Press Q or Esc to quit. Emergency stop: real mouse into a screen corner.
"""

import math
import os
import sys
import time
from collections import Counter, deque

import cv2
import pyautogui

from gesture_common import (MODEL_FILE, SCREEN_H, SCREEN_W, Camera, CursorDriver,
                            GestureModel, OneEuroFilter, features, mp_draw, mp_hands,
                            open_camera, palm_center, put_text, set_window)

# ------------------------- Settings you can tweak -------------------------
MAX_HANDS = 2
MOUSE_HAND = "Right"      # which hand gets the mouse if both point
MODEL_COMPLEXITY = 1      # 0 = faster on slow laptops

MOUSE_STYLE = "absolute"  # "absolute" (like a touchscreen) or "relative" (like a touchpad)
CONTROL_BOX = (0.30, 0.25, 0.70, 0.65)  # palm area that covers the whole screen (absolute)
CURSOR_HZ = 200
GLIDE = 22                # higher = snappier, lower = silkier
CURSOR_SMOOTH = 1.0       # lower = steadier when aiming
CURSOR_RESPONSE = 0.04    # higher = less lag on fast moves
REL_SPEED = 1.6           # relative mode speed
REL_ACCEL = 2.5           # relative mode acceleration

MIN_CONFIDENCE = 0.6      # model must be this sure, otherwise it counts as "none"
VOTE_WINDOW = 5           # gesture must win most of the last N frames
VOTE_MIN = 3
STABLE_FRAMES = 4         # frames before a gesture acts
CLICK_FRAMES = 2          # frames of "click" in a row to fire a click
TOGGLE_HOLD_FRAMES = 15
PALM_HOLD_FRAMES = 10

SCROLL_DEAD_ZONE = 0.04
SCROLL_SPEED = 600
ZOOM_STEP = 0.10
SWIPE_DISTANCE = 0.25
SWIPE_TIME = 0.35
STILL_LIMIT = 0.05
VOLUME_REPEAT = 0.15
LOST_HAND_GRACE = 0.3

COOLDOWNS = {"toggle": 1.5, "click": 0.12, "playpause": 1.2, "mute": 1.2,
             "screenshot": 2.0, "swipe": 0.8}
MOUSE_GESTURES = ("point", "click", "fist", "none")  # all count as "still mousing"
# --------------------------------------------------------------------------


class HandState:
    """What we remember about one tracked hand between frames."""

    def __init__(self, label, now):
        self.label = label
        self.preds = deque(maxlen=VOTE_WINDOW)   # raw model guesses
        self.votes = deque(maxlen=VOTE_WINDOW)   # guesses used for voting
        self.candidate, self.count = None, 0
        self.fired = set()
        self.hist = deque()
        self.mouse_mode = False
        self.armed = False
        self.scroll_anchor = None
        self.lm, self.wrist, self.conf = None, None, 0.0
        self.last_seen = now

    def update(self, label, lm, pred, conf, now):
        self.label, self.lm, self.conf, self.last_seen = label, lm, conf, now
        self.wrist = (lm[0].x, lm[0].y)
        self.preds.append(pred)
        # While mousing, a folded finger (click / fist-looking) or a blurry
        # in-between frame shouldn't knock us out of mouse mode.
        self.votes.append("point" if self.mouse_mode and pred in MOUSE_GESTURES else pred)

        top, n = Counter(self.votes).most_common(1)[0]
        voted = top if n >= VOTE_MIN else self.candidate
        if voted == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = voted, 1
            self.fired.clear()
            self.hist.clear()
            self.scroll_anchor = None
            self.armed = False
            self.mouse_mode = False
        if self.stable == "point":
            self.mouse_mode = True

        self.hist.append((now, lm[0].x, lm[0].y))
        while self.hist and now - self.hist[0][0] > SWIPE_TIME:
            self.hist.popleft()

    @property
    def stable(self):
        return self.candidate if self.count >= STABLE_FRAMES else None

    def last_n(self, name, n):
        return len(self.preds) >= n and all(p in name for p in list(self.preds)[-n:])


def main():
    if not os.path.exists(MODEL_FILE):
        print("No trained model yet. First run:")
        print("  python collect_gestures.py   (record your gestures)")
        print("  python train_model.py        (train the model)")
        sys.exit(1)
    model = GestureModel.load()
    print(f"Loaded model with gestures: {', '.join(model.names)}")

    cap = open_camera()
    if not cap.isOpened():
        print("Could not open the webcam. Close other apps using it (Zoom, Teams, Camera).")
        return

    active = False
    states, next_id, mouse_owner = {}, 0, None
    filter_x = OneEuroFilter(CURSOR_SMOOTH, CURSOR_RESPONSE)
    filter_y = OneEuroFilter(CURSOR_SMOOTH, CURSOR_RESPONSE)
    prev_palm, zoom_anchor = None, None
    last_fired, last_volume = {}, 0.0
    fps, last_frame_time = 0.0, time.time()
    message, message_time = "Show the ROCK sign to turn control ON", time.time()
    bx1, by1, bx2, by2 = CONTROL_BOX

    camera = Camera(cap)
    camera.start()
    cursor = CursorDriver(CURSOR_HZ, GLIDE)
    cursor.start()
    seq = 0

    def cooldown_ok(action, now):
        if now - last_fired.get(action, 0) >= COOLDOWNS[action]:
            last_fired[action] = now
            return True
        return False

    def one_shot(st, action, now):
        if action in st.fired:
            return False
        st.fired.add(action)
        return cooldown_ok(action, now)

    with mp_hands.Hands(max_num_hands=MAX_HANDS, model_complexity=MODEL_COMPLEXITY,
                        min_detection_confidence=0.7, min_tracking_confidence=0.6) as hands:
        while True:
            ok, frame, stamp, seq = camera.latest(seq)
            if not ok or frame is None:
                print("Lost the camera feed.")
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - last_frame_time, 1e-3)
            last_frame_time = now

            # ---------- 1. Read each hand and ask the model what it is ----------
            present = set()
            if result.multi_hand_landmarks:
                for hand, handed in zip(result.multi_hand_landmarks, result.multi_handedness):
                    lm = hand.landmark
                    label = handed.classification[0].label
                    mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                    pred, conf = model.predict(features(lm, label), MIN_CONFIDENCE)
                    best, best_d = None, 0.3  # match to the same hand as last frame
                    for sid, st in states.items():
                        if sid in present or st.wrist is None:
                            continue
                        d = math.hypot(st.wrist[0] - lm[0].x, st.wrist[1] - lm[0].y)
                        if d < best_d:
                            best, best_d = sid, d
                    if best is None:
                        best, next_id = next_id, next_id + 1
                        states[best] = HandState(label, now)
                    states[best].update(label, lm, pred, conf, now)
                    present.add(best)
            for sid in [k for k, st in states.items() if now - st.last_seen > LOST_HAND_GRACE]:
                del states[sid]

            if mouse_owner not in present or not states[mouse_owner].mouse_mode:
                mouse_owner = None
                pointers = [k for k in present if states[k].stable == "point"]
                if pointers:
                    preferred = [k for k in pointers if states[k].label == MOUSE_HAND]
                    mouse_owner = (preferred or pointers)[0]
                    filter_x.reset()
                    filter_y.reset()
                    prev_palm = None
            if mouse_owner is None or not active:
                cursor.stop()

            if active:  # emergency stop: real mouse in a corner
                mx, my = pyautogui.position()
                if (mx <= 0 or mx >= SCREEN_W - 1) and (my <= 0 or my >= SCREEN_H - 1):
                    active = False
                    cursor.stop()
                    message, message_time = "Emergency stop - control OFF", now

            # ---------- 2. Act ----------
            try:
                palms = [k for k in present if states[k].candidate == "palm"]
                zooming = active and len(palms) == 2
                if zooming:
                    pa, pb = (palm_center(states[k].lm) for k in palms)
                    d = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
                    if zoom_anchor is None:
                        zoom_anchor = d
                        for k in palms:
                            states[k].fired.add("playpause")
                    elif d > zoom_anchor * (1 + ZOOM_STEP) or d < zoom_anchor * (1 - ZOOM_STEP):
                        zoom_in = d > zoom_anchor
                        pyautogui.keyDown("ctrl")
                        try:
                            pyautogui.scroll(120 if zoom_in else -120)
                        finally:
                            pyautogui.keyUp("ctrl")
                        zoom_anchor = d
                        message, message_time = ("Zoom in" if zoom_in else "Zoom out"), now
                    for k in palms:
                        states[k].hist.clear()
                else:
                    zoom_anchor = None

                for sid in present:
                    st = states[sid]
                    lm, stable = st.lm, st.stable

                    if st.candidate == "rock" and st.count >= TOGGLE_HOLD_FRAMES \
                            and one_shot(st, "toggle", now):
                        active = not active
                        message, message_time = ("Control ON" if active else "Control OFF"), now
                    if not active:
                        continue

                    if sid == mouse_owner and st.mouse_mode:
                        if st.preds[-1] == "point":
                            st.armed = True
                            cursor.start_following()
                            px, py = palm_center(lm)
                            fx = filter_x(px * SCREEN_W, stamp) / SCREEN_W
                            fy = filter_y(py * SCREEN_H, stamp) / SCREEN_H
                            if MOUSE_STYLE == "relative":
                                if prev_palm is not None:
                                    dx, dy = fx - prev_palm[0], fy - prev_palm[1]
                                    speed = math.hypot(dx, dy) * 30
                                    gain = REL_SPEED * (1 + REL_ACCEL * min(speed, 3.0))
                                    cursor.nudge(dx * SCREEN_W * gain, dy * SCREEN_H * gain)
                                prev_palm = (fx, fy)
                            else:
                                x = min(max((fx - bx1) / (bx2 - bx1), 0), 1)
                                y = min(max((fy - by1) / (by2 - by1), 0), 1)
                                cursor.set_target(x * (SCREEN_W - 1), y * (SCREEN_H - 1))
                        else:
                            cursor.freeze()  # not clearly pointing: hold the cursor still
                            prev_palm = None
                            if st.armed and st.last_n(("click", "fist"), CLICK_FRAMES):
                                st.armed = False
                                if cooldown_ok("click", now):
                                    pyautogui.click()
                                    message, message_time = "Click", now
                        continue

                    if stable == "scroll":
                        if st.scroll_anchor is None:
                            st.scroll_anchor = lm[9].y
                        offset = st.scroll_anchor - lm[9].y
                        if abs(offset) > SCROLL_DEAD_ZONE:
                            amount = (abs(offset) - SCROLL_DEAD_ZONE) * SCROLL_SPEED
                            pyautogui.scroll(int(amount if offset > 0 else -amount))
                            message, message_time = ("Scroll up" if offset > 0 else "Scroll down"), now
                    elif stable == "fist" and one_shot(st, "mute", now):
                        pyautogui.press("volumemute")
                        message, message_time = "Mute toggled", now
                    elif stable == "peace" and one_shot(st, "screenshot", now):
                        pyautogui.hotkey("win", "printscreen")
                        message, message_time = "Screenshot saved", now
                    elif stable in ("thumbs_up", "thumbs_down") and now - last_volume >= VOLUME_REPEAT:
                        pyautogui.press("volumeup" if stable == "thumbs_up" else "volumedown")
                        last_volume = now
                        message, message_time = ("Volume +" if stable == "thumbs_up" else "Volume -"), now

                    if st.candidate == "palm" and not zooming:
                        dx = dy = 0.0
                        if len(st.hist) > 1:
                            dx = st.hist[-1][1] - st.hist[0][1]
                            dy = st.hist[-1][2] - st.hist[0][2]
                        if max(abs(dx), abs(dy)) > SWIPE_DISTANCE and cooldown_ok("swipe", now):
                            if abs(dx) >= abs(dy):
                                key_name = "right" if dx > 0 else "left"
                                pyautogui.press(key_name)
                                message = f"Swipe {key_name}"
                            elif dy > 0:
                                set_window(6)
                                message = "Window minimized"
                            else:
                                set_window(3)
                                message = "Window maximized"
                            message_time = now
                            st.fired.add("playpause")
                            st.hist.clear()
                        elif st.count >= PALM_HOLD_FRAMES and abs(dx) < STILL_LIMIT \
                                and abs(dy) < STILL_LIMIT and one_shot(st, "playpause", now):
                            pyautogui.press("playpause")
                            message, message_time = "Play / Pause", now

            except pyautogui.FailSafeException:
                active = False
                message, message_time = "Emergency stop - control OFF", now

            # ---------- 3. Display ----------
            if active and MOUSE_STYLE == "absolute":
                cv2.rectangle(frame, (int(bx1 * w), int(by1 * h)), (int(bx2 * w), int(by2 * h)),
                              (255, 150, 0), 2)
            cv2.rectangle(frame, (0, 0), (w, 40), (30, 30, 30), -1)
            put_text(frame, "CONTROL ON" if active else "CONTROL OFF", (10, 28), 0.8,
                     (0, 200, 0) if active else (0, 0, 220))
            put_text(frame, f"{fps:.0f} fps", (w - 90, 28), 0.6, (200, 200, 200), 1)
            if zoom_anchor is not None:
                put_text(frame, "ZOOM", (w // 2 - 30, 28), 0.8, (0, 255, 255))

            for sid in present:  # what the model sees, per hand
                st = states[sid]
                wx, wy = int(st.lm[0].x * w), int(st.lm[0].y * h)
                text = f"{st.label}: {st.preds[-1]} {st.conf * 100:.0f}%"
                if sid == mouse_owner:
                    text += "  [mouse]"
                put_text(frame, text, (max(wx - 60, 5), min(wy + 30, h - 45)), 0.6, (255, 200, 0))

            if cursor.user_has_mouse:
                put_text(frame, "Real mouse in use - paused", (10, h - 45), 0.6, (0, 165, 255))
            if now - message_time < 2:
                put_text(frame, message, (10, h - 15), 0.7, (0, 255, 255))

            cv2.imshow("Gesture Control (ML)  -  Q to quit", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    cursor.stop()
    camera.ok = False
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
