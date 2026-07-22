"""
check_structure.py

Week 1 wrap-up check: confirm the data structure is consistent across
all 31 characters (26 letters + 5 punctuation marks), and figure out
how trial timing (delay/go period onsets) is actually stored.

Usage:
    python check_structure.py
"""

import string
import numpy as np
import scipy.io as sio


DATA_PATH = r"C:\Users\charl\handwriting_bci_pipeline\singleLetters.mat"


def main():
    print(f"Loading: {DATA_PATH}\n")
    mat = sio.loadmat(DATA_PATH, squeeze_me=True, struct_as_record=False)

    letters = list(string.ascii_lowercase)
    special_chars = ["greaterThan", "comma", "apostrophe", "tilde", "questionMark"]
    all_chars = letters + special_chars

    # ---- 1. Check cube shape consistency across all characters ----
    print("=" * 70)
    print("Checking neuralActivityCube shape for all 31 characters")
    print("=" * 70)

    shapes = {}
    for ch in all_chars:
        key = f"neuralActivityCube_{ch}"
        if key in mat:
            shapes[ch] = np.array(mat[key]).shape
        else:
            shapes[ch] = None

    for ch, shp in shapes.items():
        print(f"  {ch:15s} shape={shp}")

    # Summarize: are channel counts consistent? do trial counts vary?
    valid_shapes = [s for s in shapes.values() if s is not None]
    n_timebins_set = set(s[1] for s in valid_shapes)
    n_channels_set = set(s[2] for s in valid_shapes)
    n_trials_list = [s[0] for s in valid_shapes]

    print("\n--- Summary ---")
    print(f"Distinct time-bin counts across letters: {n_timebins_set}")
    print(f"Distinct channel counts across letters:   {n_channels_set}")
    print(f"Trial counts per letter: min={min(n_trials_list)}, "
          f"max={max(n_trials_list)}, mean={np.mean(n_trials_list):.1f}")

    if len(n_channels_set) == 1:
        print("-> Good: channel count is consistent across all letters.")
    else:
        print("-> WARNING: channel count differs between letters!")

    if len(n_timebins_set) == 1:
        print("-> Time-bin count (trial length) is the same for every letter.")
    else:
        print("-> Time-bin count varies between letters (may need padding/truncating later).")

    # ---- 2. Investigate timing variables ----
    print("\n" + "=" * 70)
    print("Investigating per-trial timing variables")
    print("=" * 70)

    for key in ["goPeriodOnsetTimeBin", "delayPeriodOnsetTimeBin"]:
        if key not in mat:
            print(f"  {key}: MISSING")
            continue
        val = np.array(mat[key])
        print(f"\n  {key}")
        print(f"    shape: {val.shape}")
        print(f"    dtype: {val.dtype}")
        print(f"    first 10 values: {val.flatten()[:10]}")

    # ---- 3. Check characterCues length vs total trial count ----
    print("\n" + "=" * 70)
    print("Cross-checking characterCues against trial counts")
    print("=" * 70)
    total_trials = sum(n_trials_list)
    print(f"  Sum of trials across all neuralActivityCube_X: {total_trials}")
    if "characterCues" in mat:
        cues = np.array(mat["characterCues"]).flatten()
        print(f"  characterCues length: {len(cues)}")
        if len(cues) == total_trials:
            print("  -> Matches! characterCues likely labels the trials in "
                  "neuralActivityTimeSeries (the continuous, non-cube data).")
        else:
            print("  -> Does not match total cube trial count directly — "
                  "characterCues may correspond to a different structure "
                  "(e.g. block-level cues, or the continuous time series).")

    print("\nDone.")


if __name__ == "__main__":
    main()