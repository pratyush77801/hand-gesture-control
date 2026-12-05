"""
Shared code for the machine-learning hand-gesture controller.
Used by collect_gestures.py, train_model.py and gesture_control.py.
"""

import math
import os
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
import pyautogui

try:  # Windows-only: fast cursor control and window minimize/maximize
    import ctypes
    import ctypes.wintypes
    _user32 = ctypes.windll.user32
except (ImportError, AttributeError):
    _user32 = None

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "data", "gesture_data.npz")
MODEL_FILE = os.path.join(HERE, "data", "gesture_model.npz")
CAMERA_INDEX = 0          # change to 1 if the wrong camera opens

# The gestures you can teach it: (name, key to press while recording, how to do it)
GESTURES = [
    ("point",       "1", "Index finger up, other fingers folded"),
    ("click",       "2", "Like point, but the index finger FOLDED down"),
    ("scroll",      "3", "Index + middle finger up, held together"),
    ("palm",        "4", "Open palm, fingers spread"),
    ("fist",        "5", "Closed fist"),
    ("thumbs_up",   "6", "Thumbs up"),
    ("thumbs_down", "7", "Thumbs down"),
    ("rock",        "8", "Index + pinky up (turns control ON/OFF)"),
    ("peace",       "9", "Peace sign, fingers spread apart"),
    ("none",        "0", "NOT a gesture: relaxed hand, half-gestures, moving between poses"),
]
GESTURE_NAMES = [g[0] for g in GESTURES]

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = True
SCREEN_W, SCREEN_H = pyautogui.size()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


# --------------------------------------------------------------------------
# Turning a hand into numbers the model can learn from
# --------------------------------------------------------------------------
def features(lm, label):
    """21 MediaPipe landmarks -> 60 numbers that describe the hand's SHAPE only.

    - Left hands are mirrored, so one set of recordings works for both hands.
    - Everything is measured from the wrist, so it doesn't matter where the hand is.
    - Everything is scaled by hand size, so it doesn't matter how close you are.
    """
    pts = np.array([(p.x, p.y, p.z) for p in lm], dtype=np.float32)
    if label == "Left":
        pts[:, 0] = -pts[:, 0]
    pts -= pts[0]
    scale = float(np.max(np.linalg.norm(pts[:, :2], axis=1))) or 1e-6
    pts /= scale
    pts[:, 2] *= 0.5  # depth from a webcam is noisy, so it counts for less
    return pts[1:].ravel()  # the wrist itself is always (0, 0, 0), so drop it


class GestureModel:
    """k-nearest-neighbours classifier.

    To guess a new hand shape, it finds the k most similar hand shapes you
    recorded and lets them vote. If even the closest example is too different
    from anything you recorded, it answers "none" instead of guessing.
    """

    def __init__(self, X, y, names, reject, k=7):
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.names = list(names)
        self.reject = float(reject)
        self.k = k

    def predict(self, f, min_conf=0.6):
        """Return (gesture name, confidence 0-1)."""
        d = np.linalg.norm(self.X - f, axis=1)
        k = min(self.k, len(d))
        idx = np.argpartition(d, k - 1)[:k]
        weights = 1.0 / (d[idx] + 1e-3)  # closer examples get a bigger vote
        scores = np.bincount(self.y[idx], weights=weights, minlength=len(self.names))
        best = int(np.argmax(scores))
        conf = float(scores[best] / scores.sum())
        nearest = float(d[idx][self.y[idx] == best].min())
        if nearest > self.reject or conf < min_conf:
            return "none", conf
        return self.names[best], conf

    def save(self, path=MODEL_FILE):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, X=self.X, y=self.y, names=np.array(self.names), reject=self.reject)

    @staticmethod
    def load(path=MODEL_FILE):
        d = np.load(path)
        return GestureModel(d["X"], d["y"], [str(n) for n in d["names"]], float(d["reject"]))


# --------------------------------------------------------------------------
# Camera, cursor and smoothing helpers
# --------------------------------------------------------------------------
def open_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)  # fast on Windows
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 60)        # uses 60 if your webcam supports it
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # don't queue up old frames
    return cap


class Camera(threading.Thread):
    """Reads the webcam on its own thread and always hands out the NEWEST frame."""

    def __init__(self, cap):
        super().__init__(daemon=True)
        self.cap = cap
        self.cond = threading.Condition()
        self.frame, self.stamp, self.seq, self.ok = None, 0.0, 0, True

    def run(self):
        while self.ok:
            ok, frame = self.cap.read()
            with self.cond:
                self.ok = ok and self.ok
                if ok:
                    self.frame, self.stamp, self.seq = frame, time.time(), self.seq + 1
                self.cond.notify_all()

    def latest(self, last_seq):
        """Wait for a frame newer than last_seq; return (ok, frame, stamp, seq)."""
        with self.cond:
            self.cond.wait_for(lambda: self.seq != last_seq or not self.ok, timeout=1.0)
            return self.ok, self.frame, self.stamp, self.seq


class OneEuroFilter:
    """Adaptive smoothing: heavy when the hand moves slowly (kills jitter),
    light when it moves fast (kills lag)."""

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, x, t):
        if self.t is None:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = max(t - self.t, 1e-3)
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * abs(self.dx), dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x


class CursorDriver(threading.Thread):
    """Moves the real cursor many times a second, gliding toward the latest target,
    so it doesn't step between ~30 fps camera frames. Backs off when you use the
    real mouse."""

    def __init__(self, hz=200, glide=22, override_px=25):
        super().__init__(daemon=True)
        self.hz, self.glide, self.override_px = hz, glide, override_px
        self.lock = threading.Lock()
        self.enabled = False
        self.target = self.pos = self.last_set = None
        self.paused_until = 0.0

    @staticmethod
    def _get():
        if _user32:
            pt = ctypes.wintypes.POINT()
            _user32.GetCursorPos(ctypes.byref(pt))
            return float(pt.x), float(pt.y)
        x, y = pyautogui.position()
        return float(x), float(y)

    @staticmethod
    def _set(x, y):
        if _user32:
            _user32.SetCursorPos(x, y)
        else:
            pyautogui.moveTo(x, y, _pause=False)

    def start_following(self):
        with self.lock:
            if not self.enabled:
                self.pos = self.target = self._get()
                self.last_set = None
                self.enabled = True

    def stop(self):
        with self.lock:
            self.enabled = False

    def freeze(self):
        with self.lock:
            if self.pos:
                self.target = self.pos

    def set_target(self, x, y):
        with self.lock:
            self.target = (min(max(x, 2), SCREEN_W - 3), min(max(y, 2), SCREEN_H - 3))

    def nudge(self, dx, dy):
        with self.lock:
            base = self.target or self._get()
            self.target = (min(max(base[0] + dx, 2), SCREEN_W - 3),
                           min(max(base[1] + dy, 2), SCREEN_H - 3))

    @property
    def user_has_mouse(self):
        return time.time() < self.paused_until

    def run(self):
        period = 1.0 / self.hz
        last = time.perf_counter()
        while True:
            time.sleep(period)
            now = time.perf_counter()
            dt, last = now - last, now
            with self.lock:
                if not self.enabled or self.target is None:
                    continue
                real = self._get()
                if self.last_set and math.hypot(real[0] - self.last_set[0],
                                                real[1] - self.last_set[1]) > self.override_px:
                    self.paused_until = time.time() + 1.0
                    self.pos = self.target = real
                    self.last_set = None
                    continue
                if time.time() < self.paused_until:
                    self.pos = self.target = real
                    continue
                k = 1.0 - math.exp(-self.glide * dt)
                self.pos = (self.pos[0] + (self.target[0] - self.pos[0]) * k,
                            self.pos[1] + (self.target[1] - self.pos[1]) * k)
                ix, iy = int(round(self.pos[0])), int(round(self.pos[1]))
                if self.last_set != (ix, iy):
                    self._set(ix, iy)
                    self.last_set = (ix, iy)


def palm_center(lm):
    """Average of the wrist and four knuckles: steady, and it doesn't move when
    you fold your index finger."""
    pts = (0, 5, 9, 13, 17)
    return (sum(lm[i].x for i in pts) / 5.0, sum(lm[i].y for i in pts) / 5.0)


def set_window(cmd):
    """Minimize (6) or maximize (3) the window you're currently using."""
    if _user32:
        hwnd = _user32.GetForegroundWindow()
        if hwnd:
            _user32.ShowWindow(hwnd, cmd)
    else:
        pyautogui.hotkey("win", "down" if cmd == 6 else "up")


def put_text(frame, text, org, scale=0.6, color=(255, 255, 255), thick=2):
    """Text with a dark outline so it's readable on any background."""
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)
