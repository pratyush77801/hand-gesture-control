"""
STEP 2 - Train the model on your recordings.

Run:  python train_model.py

It tests the model honestly: for each test it HIDES whole recordings from the
model and checks whether it still recognises them. (Testing on frames from the
same recording would be cheating - neighbouring frames look almost identical.)

Then it saves the model to data/gesture_model.npz for gesture_control.py.
"""

import os
import sys

import numpy as np

from gesture_common import DATA_FILE, GESTURE_NAMES, GestureModel

FOLDS = 5
REJECT_PERCENTILE = 95   # how far from your examples a hand may be and still count
REJECT_MARGIN = 1.5      # ...times this safety margin


def nearest_distances(X, y, s):
    """For each frame: distance to the closest frame of the SAME gesture from a
    DIFFERENT recording. Tells us how much natural variation each gesture has."""
    out = np.full(len(X), np.nan, dtype=np.float32)
    for g in np.unique(y):
        idx = np.where(y == g)[0]
        Xg, sg = X[idx], s[idx]
        for j, i in enumerate(idx):
            other = sg != sg[j]
            if not other.any():
                other = np.arange(len(idx)) != j
            if other.any():
                out[i] = np.linalg.norm(Xg[other] - Xg[j], axis=1).min()
    return out


def main():
    if not os.path.exists(DATA_FILE):
        print("No recordings yet. Run:  python collect_gestures.py")
        sys.exit(1)

    d = np.load(DATA_FILE)
    X, y_names, s = d["X"].astype(np.float32), np.array([str(v) for v in d["y"]]), d["s"]
    names = [n for n in GESTURE_NAMES if n in set(y_names)]
    if len(names) < 2:
        print("Record at least two different gestures first.")
        sys.exit(1)
    y = np.array([names.index(n) for n in y_names])

    # ---------- what we have ----------
    print(f"\n{len(X)} frames, {len(np.unique(s))} recordings\n")
    print(f"  {'gesture':<12} {'frames':>7} {'recordings':>11}")
    weak = []
    for i, n in enumerate(names):
        n_rec = len(np.unique(s[y == i]))
        flag = "" if n_rec >= 3 else "   <- record more (aim for 3+)"
        if n_rec < 2:
            weak.append(n)
        print(f"  {n:<12} {int((y == i).sum()):>7} {n_rec:>11}{flag}")
    if "none" not in names:
        print("\n  WARNING: no 'none' recordings. Without them it will think every hand")
        print("  is a gesture. Record some with key 0 in collect_gestures.py.")

    # ---------- honest test: hide whole recordings ----------
    rng = np.random.default_rng(0)
    sessions = rng.permutation(np.unique(s))
    folds = np.array_split(sessions, min(FOLDS, len(sessions)))
    confusion = np.zeros((len(names), len(names)), dtype=int)
    for test_sessions in folds:
        test = np.isin(s, test_sessions)
        if test.all() or not test.any():
            continue
        model = GestureModel(X[~test], y[~test], names, reject=np.inf)
        for f, true in zip(X[test], y[test]):
            pred, _ = model.predict(f, min_conf=0.0)
            confusion[true, names.index(pred)] += 1

    total = confusion.sum()
    if total:
        acc = np.trace(confusion) / total
        print(f"\nAccuracy on recordings it had never seen: {acc * 100:.1f}%\n")
        for i, n in enumerate(names):
            row = confusion[i].sum()
            if row:
                print(f"  {n:<12} {confusion[i, i] / row * 100:5.1f}%")
        mix = [(confusion[i, j], names[i], names[j])
               for i in range(len(names)) for j in range(len(names)) if i != j and confusion[i, j]]
        mix.sort(reverse=True)
        if mix:
            print("\nMost often mixed up:")
            for c, a, b in mix[:5]:
                print(f"  {a} -> read as {b}: {c} frames")
            print("Fix: record more (and more varied) examples of those gestures,")
            print("or make the gestures look more different from each other.")
        if weak:
            print(f"\n(Gestures with only 1 recording can't be tested fairly: {', '.join(weak)})")

    # ---------- final model on everything ----------
    nd = nearest_distances(X, y, s)
    reject = float(np.nanpercentile(nd, REJECT_PERCENTILE) * REJECT_MARGIN)
    GestureModel(X, y, names, reject).save()
    print(f"\nModel saved ({len(names)} gestures). Next step:  python gesture_control.py\n")


if __name__ == "__main__":
    main()
