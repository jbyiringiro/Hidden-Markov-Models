"""
prepare_collected.py
====================
Turns the *real* Physics-Toolbox recordings in ``collected data/`` into the
standardised layout the notebook consumes (``data/train/<activity>/*.csv`` and
``data/test/*.csv``).

Raw format quirks handled here
------------------------------
* Accelerometer and gyroscope are exported as **separate files** with slightly
  different sample counts / sampling rates (~99 Hz accel, ~98 Hz gyro) and, for
  some activities, different durations. We merge them onto **one common time
  grid** over the overlapping interval.
* The recordings are **linear acceleration** (gravity already removed), columns
  ``ax (m/s^2)`` etc.; we rename to ``accel_x`` / ``gyro_x`` and drop ``aT``.
* ``Flat`` is the *still* activity; the gyro file for jumping is mis-spelled
  ``Jumping Gyeoscope.csv``.

Train / test split
------------------
There is only **one continuous recording per activity**, so a genuinely separate
session does not exist. We therefore hold out the **last 40 %** of each activity
(a temporal hold-out, no window overlap across the split) and assemble it into
**two unseen test sessions** with different activity orderings, each carrying a
``ground_truth`` column. The first 60 % is sliced into short training clips.

Run:  python scripts/prepare_collected.py
"""
from __future__ import annotations
import os, glob
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(ROOT, "collected data")
TRAIN_DIR = os.path.join(ROOT, "data", "train")
TEST_DIR = os.path.join(ROOT, "data", "test")

GRID_FS = 100          # common grid the merged stream is written at (Hz)
TRAIN_FRAC = 0.60      # first 60% -> training, last 40% -> unseen test
CLIP_SEC = 4.0         # length of each training clip
MIN_CLIP_SEC = 2.0     # keep a trailing partial clip only if this long

# activity -> (accelerometer file, gyroscope file); "Flat" == still
FILES = {
    "still":    ("Flat.csv",     "Flat Gyroscope.csv"),
    "standing": ("Standing.csv", "Standing Gyroscope.csv"),
    "walking":  ("Walking.csv",  "Walking Gyroscope.csv"),
    "jumping":  ("Jumping.csv",  "Jumping Gyeoscope.csv"),
}
ACCEL_MAP = {"ax (m/s^2)": "accel_x", "ay (m/s^2)": "accel_y", "az (m/s^2)": "accel_z"}
GYRO_MAP = {"wx (rad/s)": "gyro_x", "wy (rad/s)": "gyro_y", "wz (rad/s)": "gyro_z"}


def load_merged(activity):
    """Load accel+gyro for one activity, merge onto a common GRID_FS grid."""
    acc = pd.read_csv(os.path.join(SRC, FILES[activity][0])).rename(columns=ACCEL_MAP)
    gyr = pd.read_csv(os.path.join(SRC, FILES[activity][1])).rename(columns=GYRO_MAP)
    ta, tg = acc["time"].values, gyr["time"].values
    t0, t1 = max(ta[0], tg[0]), min(ta[-1], tg[-1])      # overlapping interval
    n = int(np.floor((t1 - t0) * GRID_FS)) + 1
    tn = t0 + np.arange(n) / GRID_FS
    out = {"timestamp": np.round(tn - t0, 6)}             # start at 0
    for c in ["accel_x", "accel_y", "accel_z"]:
        out[c] = np.interp(tn, ta, acc[c].values)
    for c in ["gyro_x", "gyro_y", "gyro_z"]:
        out[c] = np.interp(tn, tg, gyr[c].values)
    return pd.DataFrame(out)


def slice_clips(df, clip_sec=CLIP_SEC, fs=GRID_FS):
    w = int(clip_sec * fs)
    clips = []
    for s in range(0, len(df), w):
        chunk = df.iloc[s:s + w]
        if len(chunk) >= int(MIN_CLIP_SEC * fs):
            clips.append(chunk.reset_index(drop=True))
    return clips


def main():
    # create the output folders (idempotent; re-running overwrites the clips)
    for act in FILES:
        os.makedirs(os.path.join(TRAIN_DIR, act), exist_ok=True)
    os.makedirs(TEST_DIR, exist_ok=True)

    test_tails = {}
    print(f"{'activity':10s} {'merged_s':>9s} {'train_s':>8s} {'test_s':>7s} {'clips':>6s}")
    for act in FILES:
        df = load_merged(act)
        split = int(len(df) * TRAIN_FRAC)
        train_df = df.iloc[:split].reset_index(drop=True)
        test_df = df.iloc[split:].reset_index(drop=True)
        test_df["timestamp"] = np.round(test_df["timestamp"] -
                                        test_df["timestamp"].iloc[0], 6)
        test_tails[act] = test_df

        clips = slice_clips(train_df)
        for i, clip in enumerate(clips, 1):
            clip = clip.copy()
            clip["timestamp"] = np.round(clip["timestamp"] -
                                         clip["timestamp"].iloc[0], 6)
            clip.to_csv(os.path.join(TRAIN_DIR, act, f"{act}_{i:02d}.csv"),
                        index=False)
        dur = df["timestamp"].iloc[-1]
        print(f"{act:10s} {dur:9.1f} {train_df['timestamp'].iloc[-1]:8.1f} "
              f"{test_df['timestamp'].iloc[-1]:7.1f} {len(clips):6d}")

    # --- build two unseen test sessions from the held-out tails -------------
    orders = [
        ("session1", ["still", "standing", "walking", "jumping"]),
        ("session2", ["walking", "jumping", "standing", "still"]),
    ]
    for name, order in orders:
        frames, t_off = [], 0.0
        for act in order:
            tail = test_tails[act]
            half = len(tail) // 2
            part = (tail.iloc[:half] if name == "session1"
                    else tail.iloc[half:]).reset_index(drop=True)
            part = part.copy()
            part["timestamp"] = t_off + np.arange(len(part)) / GRID_FS
            part["ground_truth"] = act
            frames.append(part)
            t_off += len(part) / GRID_FS
        session = pd.concat(frames, ignore_index=True)
        session["timestamp"] = np.round(np.arange(len(session)) / GRID_FS, 6)
        session.to_csv(os.path.join(TEST_DIR, f"test_{name}.csv"), index=False)

    n_train = len(glob.glob(os.path.join(TRAIN_DIR, "*", "*.csv")))
    print(f"\nWrote {n_train} training clips and 2 test sessions.")


if __name__ == "__main__":
    main()
