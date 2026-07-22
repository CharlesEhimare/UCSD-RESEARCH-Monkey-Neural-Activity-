"""
preprocess.py

Week 2 - Data pipeline preprocessing step.

For each of the 31 characters:
  1. Z-score each channel (normalize so all electrodes are comparable)
  2. Time-warp each trial to align it to a reference template shape,
     using Dynamic Time Warping (DTW) on the population-averaged signal
  3. Average the aligned trials together -> one clean template per letter

Output: processed_data.npz containing, for every character:
  - the aligned/averaged template (timeBins x channels)
  - the character label

Usage:
    python preprocess.py
"""

import string
import numpy as np
import scipy.io as sio
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from scipy.ndimage import gaussian_filter1d


DATA_PATH = "singleLetters.mat"          # relative path - works locally AND in Docker
OUTPUT_PATH = "processed_data.npz"

LETTERS = list(string.ascii_lowercase)
SPECIAL_CHARS = ["greaterThan", "comma", "apostrophe", "tilde", "questionMark"]
ALL_CHARS = LETTERS + SPECIAL_CHARS


def zscore_channels(cube):
    """
    Normalize each channel independently so all electrodes are on a
    comparable scale.
    cube: (trials, timeBins, channels)
    """
    # Compute mean/std per channel, across all trials and time bins
    mean = cube.mean(axis=(0, 1), keepdims=True)   # shape (1, 1, channels)
    std = cube.std(axis=(0, 1), keepdims=True)
    std[std == 0] = 1.0  # avoid divide-by-zero for any dead channels
    return (cube - mean) / std


def smooth_time(cube, sigma=3):
    """
    Apply light Gaussian smoothing along the time axis (independently for
    every trial and channel). This reduces bin-to-bin noise so that DTW
    aligns trials based on real, broad timing differences rather than
    chasing random jitter.

    cube: (trials, timeBins, channels)
    sigma: smoothing width in time bins (larger = more smoothing)
    """
    return gaussian_filter1d(cube, sigma=sigma, axis=1)


def warp_trial_to_template(trial, template, dtw_radius=10):
    """
    Align a single trial (timeBins x channels) to a reference template
    (timeBins x channels) using DTW on the population-averaged (1D) signal,
    then apply that same alignment to all channels.
    """
    trial_pop = trial.mean(axis=1)       # (timeBins,) - population signal for this trial
    template_pop = template.mean(axis=1) # (timeBins,) - population signal for template

    # fastdtw needs each time point as a 1-D vector (even if it's a single
    # number), so reshape from (timeBins,) to (timeBins, 1)
    trial_pop = trial_pop.reshape(-1, 1)
    template_pop = template_pop.reshape(-1, 1)

    # Find the optimal alignment path between trial and template.
    # radius limits how far the alignment can stretch/jump at once,
    # preventing DTW from chasing small noise fluctuations.
    _, path = fastdtw(trial_pop, template_pop, dist=euclidean, radius=dtw_radius)

    # path is a list of (trial_index, template_index) pairs.
    # For each template time bin, average all trial bins that mapped to it.
    n_timebins, n_channels = template.shape
    warped = np.zeros((n_timebins, n_channels))
    counts = np.zeros(n_timebins)

    for trial_idx, template_idx in path:
        warped[template_idx] += trial[trial_idx]
        counts[template_idx] += 1

    counts[counts == 0] = 1  # safety
    warped = warped / counts[:, None]
    return warped


def process_letter(cube, letter, smoothing_sigma=3, dtw_radius=10):
    """
    Full pipeline for one letter's cube: normalize, smooth, warp all
    trials to align with a reference template, then average.
    """
    cube = zscore_channels(cube)
    cube = smooth_time(cube, sigma=smoothing_sigma)

    # Initial rough template = simple mean across trials (before warping)
    template = cube.mean(axis=0)

    # Warp every trial to match the template, then re-average
    # (one pass is usually sufficient; could iterate for a refined template)
    warped_trials = np.stack([
        warp_trial_to_template(cube[t], template, dtw_radius=dtw_radius)
        for t in range(cube.shape[0])
    ])
    aligned_template = warped_trials.mean(axis=0)

    return aligned_template


def main():
    print(f"Loading: {DATA_PATH}")
    mat = sio.loadmat(DATA_PATH, squeeze_me=True, struct_as_record=False)

    templates = {}
    for ch in ALL_CHARS:
        key = f"neuralActivityCube_{ch}"
        if key not in mat:
            print(f"  Skipping {ch} (missing)")
            continue

        cube = np.array(mat[key])  # (trials, timeBins, channels)
        print(f"  Processing '{ch}'  (input shape {cube.shape})...")
        aligned_template = process_letter(cube, ch)
        templates[ch] = aligned_template

    # Stack everything into one array + label list for easy downstream use
    labels = list(templates.keys())
    data_stack = np.stack([templates[l] for l in labels])  # (numChars, timeBins, channels)

    print(f"\nFinal processed data shape: {data_stack.shape}")
    print(f"  -> {data_stack.shape[0]} characters, "
          f"{data_stack.shape[1]} time bins, {data_stack.shape[2]} channels")

    np.savez(OUTPUT_PATH, data=data_stack, labels=np.array(labels))
    print(f"\nSaved processed data to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()