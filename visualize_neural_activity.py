"""
visualize_neural_activity.py

First visualization pass on the Willett handwriting BCI dataset
(singleLetters.mat). Confirms cube shapes, then plots:
  1. A trial-averaged heatmap (channels x time) for one letter
  2. The population-averaged firing rate time course for that letter
  3. A comparison of population firing rates across a few letters

Usage:
    python visualize_neural_activity.py
"""

import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt


DATA_PATH = r"C:\Users\charl\handwriting_bci_pipeline\singleLetters.mat"
OUTPUT_DIR = r"C:\Users\charl\handwriting_bci_pipeline"

# Letters to compare in the multi-letter plot
COMPARE_LETTERS = ["a", "b", "c", "d"]


def load_data():
    print(f"Loading: {DATA_PATH}")
    mat = sio.loadmat(DATA_PATH, squeeze_me=True, struct_as_record=False)
    return mat


def get_cube(mat, letter):
    key = f"neuralActivityCube_{letter}"
    if key not in mat:
        raise KeyError(f"{key} not found in data")
    return np.array(mat[key])


def main():
    mat = load_data()

    # ---- Confirm shape convention ----
    cube_a = get_cube(mat, "a")
    print(f"\nneuralActivityCube_a shape: {cube_a.shape}")
    print("Interpreting axes as (trials, timeBins, channels) based on dataset docs.")
    n_trials, n_timebins, n_channels = cube_a.shape
    print(f"  -> {n_trials} trials, {n_timebins} time bins, {n_channels} channels")

    # ---- Plot 1: trial-averaged heatmap (channels x time) ----
    trial_avg = cube_a.mean(axis=0)          # (timeBins, channels)
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    im = ax1.imshow(
        trial_avg.T, aspect="auto", origin="lower", cmap="viridis"
    )
    ax1.set_xlabel("Time bin")
    ax1.set_ylabel("Channel")
    ax1.set_title("Trial-averaged neural activity for letter 'a'\n(channels x time)")
    fig1.colorbar(im, ax=ax1, label="Activity (a.u.)")
    fig1.tight_layout()
    out1 = f"{OUTPUT_DIR}\\neural_heatmap_a.png"
    fig1.savefig(out1, dpi=150)
    print(f"Saved: {out1}")

    # ---- Plot 2: population-averaged firing rate time course for 'a' ----
    pop_rate = trial_avg.mean(axis=1)        # average across channels -> (timeBins,)
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    ax2.plot(pop_rate, color="steelblue", linewidth=2)
    ax2.set_xlabel("Time bin")
    ax2.set_ylabel("Mean activity across channels (a.u.)")
    ax2.set_title("Population-averaged neural activity for letter 'a'")
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    out2 = f"{OUTPUT_DIR}\\population_rate_a.png"
    fig2.savefig(out2, dpi=150)
    print(f"Saved: {out2}")

    # ---- Plot 3: compare population rate across a few letters ----
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    for letter in COMPARE_LETTERS:
        cube = get_cube(mat, letter)
        rate = cube.mean(axis=0).mean(axis=1)  # avg over trials, then channels
        ax3.plot(rate, label=f"'{letter}'", linewidth=2)
    ax3.set_xlabel("Time bin")
    ax3.set_ylabel("Mean activity across channels (a.u.)")
    ax3.set_title(f"Population activity comparison: {', '.join(COMPARE_LETTERS)}")
    ax3.legend()
    ax3.grid(alpha=0.3)
    fig3.tight_layout()
    out3 = f"{OUTPUT_DIR}\\population_rate_comparison.png"
    fig3.savefig(out3, dpi=150)
    print(f"Saved: {out3}")

    print("\nDone. Displaying plots (close windows to exit)...")
    plt.show()


if __name__ == "__main__":
    main()