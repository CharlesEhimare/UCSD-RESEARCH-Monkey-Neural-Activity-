"""
compare_warping.py

Sanity check for Week 2: visually compare the naive trial-average
(no warping) against the DTW-aligned trial-average for one letter,
to confirm the warping step in preprocess.py is actually helping.

Usage:
    python compare_warping.py
"""

import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

# Reuse the same preprocessing functions so we're comparing apples to apples
from preprocess import zscore_channels, smooth_time, process_letter


DATA_PATH = "singleLetters.mat"
LETTER_TO_CHECK = "a"


def main():
    print(f"Loading: {DATA_PATH}")
    mat = sio.loadmat(DATA_PATH, squeeze_me=True, struct_as_record=False)

    key = f"neuralActivityCube_{LETTER_TO_CHECK}"
    cube = np.array(mat[key])  # (trials, timeBins, channels)
    print(f"Loaded '{LETTER_TO_CHECK}' cube: shape {cube.shape}")

    # ---- Version 1: naive average, no warping (but WITH smoothing, so the
    # comparison isolates warping's effect, not smoothing's effect) ----
    cube_z = zscore_channels(cube)
    cube_z = smooth_time(cube_z, sigma=3)
    naive_avg = cube_z.mean(axis=0)              # (timeBins, channels)
    naive_pop = naive_avg.mean(axis=1)            # (timeBins,) population signal

    # ---- Version 2: DTW-aligned average (same function preprocess.py uses) ----
    aligned_avg = process_letter(cube, LETTER_TO_CHECK)   # (timeBins, channels)
    aligned_pop = aligned_avg.mean(axis=1)                 # (timeBins,)

    # ---- Plot both on the same axes for direct comparison ----
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(naive_pop, label="Smoothed, no warping", linewidth=2, alpha=0.7)
    ax.plot(aligned_pop, label="Smoothed + DTW-aligned", linewidth=2, alpha=0.9)
    ax.set_xlabel("Time bin")
    ax.set_ylabel("Population activity (z-scored)")
    ax.set_title(f"Effect of DTW time-warping on trial averaging (letter '{LETTER_TO_CHECK}')\n(both smoothed - isolating warping's effect)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out_path = f"warping_comparison_{LETTER_TO_CHECK}.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")

    print("\nWhat to look for:")
    print("  - The aligned (orange) line should look SHARPER / more defined")
    print("    than the naive (blue) line, especially around the peak.")
    print("  - If they look nearly identical, warping may not be doing much")
    print("    for this letter (which can happen if trials were already")
    print("    well-aligned in time).")
    print("  - If the aligned line looks WORSE or noisier, that's worth")
    print("    flagging - it could mean DTW is over-fitting to noise.")

    plt.show()


if __name__ == "__main__":
    main()