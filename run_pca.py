"""
run_pca.py

Week 3 - Connect the pipeline to a simple model.

Loads the processed, DTW-aligned neural data (processed_data.npz) and
runs PCA to reduce each letter's activity down to a low-dimensional
representation. Plots the letters in this reduced space to visually
check whether different characters produce distinguishable neural
activity patterns.

Usage:
    python run_pca.py
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


INPUT_PATH = "processed_data.npz"
OUTPUT_PATH = "pca_data.npz"
N_COMPONENTS = 3   # how many principal components to keep


def main():
    print(f"Loading: {INPUT_PATH}")
    npz = np.load(INPUT_PATH)
    data = npz["data"]      # shape (numChars, timeBins, channels)
    labels = npz["labels"]  # shape (numChars,)

    print(f"Loaded data shape: {data.shape}")
    n_chars, n_timebins, n_channels = data.shape

    # ---- Reshape for PCA ----
    # PCA works on a 2D matrix: (samples, features).
    # Here, we treat each (letter, time bin) pair as one "sample",
    # and the 192 channels at that moment as its "features".
    # This lets PCA find the dominant patterns of channel activity
    # across all letters and all time points at once.
    reshaped = data.reshape(n_chars * n_timebins, n_channels)
    print(f"Reshaped for PCA: {reshaped.shape} "
          f"({n_chars} letters x {n_timebins} time bins, {n_channels} channels)")

    # ---- Fit PCA ----
    pca = PCA(n_components=N_COMPONENTS)
    reduced = pca.fit_transform(reshaped)  # (n_chars * n_timebins, N_COMPONENTS)

    explained = pca.explained_variance_ratio_
    print(f"\nExplained variance by component:")
    for i, var in enumerate(explained):
        print(f"  PC{i+1}: {var*100:.1f}%")
    print(f"  Total (first {N_COMPONENTS}): {explained.sum()*100:.1f}%")

    # Reshape back to (numChars, timeBins, N_COMPONENTS) so each letter's
    # trajectory through PCA space is easy to work with
    reduced = reduced.reshape(n_chars, n_timebins, N_COMPONENTS)

    # ---- Plot: each letter's trajectory in PC1 vs PC2 space ----
    fig, ax = plt.subplots(figsize=(9, 8))
    cmap = plt.get_cmap("tab20")
    for i, label in enumerate(labels):
        traj = reduced[i]  # (timeBins, N_COMPONENTS)
        color = cmap(i / len(labels))
        ax.plot(traj[:, 0], traj[:, 1], color=color, alpha=0.6, linewidth=1.5)
        # Mark the endpoint with the letter label so we can identify each trace
        ax.text(traj[-1, 0], traj[-1, 1], str(label), color=color,
                fontsize=9, fontweight="bold")

    ax.set_xlabel(f"PC1 ({explained[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained[1]*100:.1f}% variance)")
    ax.set_title("Neural activity trajectories per letter (PCA space)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("pca_trajectories.png", dpi=150)
    print("\nSaved: pca_trajectories.png")

    # ---- Plot 2: cleaner scatter - one averaged point per letter ----
    # Collapses each letter's full time-course down to a single representative
    # point (its average position in PC space), so it's much easier to see
    # whether letters actually separate, without 31 overlapping trajectories
    # cluttering the view.
    avg_position = reduced.mean(axis=1)  # (numChars, N_COMPONENTS)

    fig2, ax2 = plt.subplots(figsize=(9, 8))
    for i, label in enumerate(labels):
        color = cmap(i / len(labels))
        ax2.scatter(avg_position[i, 0], avg_position[i, 1], color=color, s=120,
                    edgecolors="black", linewidth=0.7, zorder=3)
        ax2.annotate(str(label), (avg_position[i, 0], avg_position[i, 1]),
                     xytext=(5, 5), textcoords="offset points",
                     fontsize=10, fontweight="bold", color=color)

    ax2.set_xlabel(f"PC1 ({explained[0]*100:.1f}% variance)")
    ax2.set_ylabel(f"PC2 ({explained[1]*100:.1f}% variance)")
    ax2.set_title("Average neural activity per letter (PCA space)")
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("pca_scatter_avg.png", dpi=150)
    print("Saved: pca_scatter_avg.png")

    # ---- Save PCA output for the Week 4 dashboard ----
    np.savez(OUTPUT_PATH, reduced=reduced, labels=labels,
              explained_variance=explained)
    print(f"Saved: {OUTPUT_PATH}")

    plt.show()


if __name__ == "__main__":
    main()