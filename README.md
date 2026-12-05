# Hand Gesture PC Control (with Machine Learning)

Control your Windows PC with hand gestures through a normal webcam: move the
mouse, click, scroll, zoom, play/pause, change volume and more.

Instead of hand-written rules, it **learns your gestures from your own hand**:
you record a few seconds of each gesture, train a model in about a second, and the
controller uses it live.

## How it works

1. **MediaPipe Hands** finds 21 points on your hand in every webcam frame.
2. Those points are turned into 60 numbers that describe only the hand's
   **shape**. They are measured from the wrist and scaled by hand size, so
   position and distance don't matter, and left hands are mirrored.
3. A **k-nearest-neighbours** model compares the shape to the examples you
   recorded and lets the 7 closest vote. If nothing you recorded is close
   enough, it answers "none" instead of guessing.
4. A 5-frame majority vote smooths out flickering, and a separate 200 Hz thread
   glides the cursor between camera frames using a One Euro filter.

## Setup (Windows)

Requires **Python 3.11**.

```
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install mediapipe==0.10.14 numpy==1.26.4 pyautogui
```

## Use

```
python collect_gestures.py   # 1. record your gestures
python train_model.py        # 2. train + test the model
python gesture_control.py    # 3. control your PC
```

**Recording tips:** record every gesture 3 or more times. While recording, tilt
and turn your hand and move it closer and further away. Record **"none"** the
most (relaxed hand, half-gestures, moving between poses): that is what stops it
from firing by accident.

`train_model.py` reports honest accuracy by testing on whole recordings the model
never saw, and lists which gestures it mixes up.

## Gestures

| Gesture | Action |
|---|---|
| Rock sign (hold) | Turn control ON / OFF |
| Point | Move the mouse |
| Fold index finger while pointing | Click (twice = double-click) |
| Index + middle together, move up/down | Scroll |
| Open palm, still | Play / pause |
| Open palm, swipe left/right | Arrow keys |
| Open palm, swipe down / up | Minimize / maximize window |
| Both palms, spread / close | Zoom in / out |
| Fist | Mute |
| Thumbs up / down | Volume up / down |
| Peace sign | Screenshot |

Settings such as cursor speed, smoothing and "absolute" vs "relative"
(touchpad-style) mouse mode are at the top of `gesture_control.py`.

## Files

- `gesture_common.py`: shared code (features, model, camera, cursor smoothing)
- `collect_gestures.py`: records training examples
- `train_model.py`: tests and saves the model
- `gesture_control.py`: the live controller

Built with Python, OpenCV, MediaPipe, NumPy and PyAutoGUI.
