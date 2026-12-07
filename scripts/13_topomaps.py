"""Topographic maps of group differences (Cohen's d) in log relative band power."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu

from src.data import RESULTS
from src.experiments import load_features

CHANNELS = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
            "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
RENAME = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}  # old -> current 10-20 names
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
CONTRASTS = [("AD", "CN"), ("FTD", "CN"), ("AD", "FTD")]


def make_info() -> mne.Info:
    info = mne.create_info([RENAME.get(c, c) for c in CHANNELS], sfreq=500, ch_types="eeg")
    info.set_montage("standard_1020")
    return info


def cohens_d(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    pooled = np.sqrt(((len(a) - 1) * a.var(0, ddof=1) + (len(b) - 1) * b.var(0, ddof=1))
                     / (len(a) + len(b) - 2))
    return (a.mean(0) - b.mean(0)) / pooled


def main():
    df, _ = load_features()
    keys, d_all, p_all = [], [], []
    for g1, g2 in CONTRASTS:
        for band in BANDS:
            cols = [f"relpow_{band}_{ch}" for ch in CHANNELS]
            a = df.loc[df["group"] == g1, cols].to_numpy()
            b = df.loc[df["group"] == g2, cols].to_numpy()
            keys.append((g1, g2, band))
            d_all.append(cohens_d(a, b))
            p_all.append([mannwhitneyu(a[:, i], b[:, i]).pvalue for i in range(len(CHANNELS))])

    # FDR correction over every test in the figure (15 maps x 19 channels)
    q_all = false_discovery_control(np.concatenate(p_all)).reshape(len(keys), len(CHANNELS))

    rows = [
        {"contrast": f"{g1} vs {g2}", "band": band, "channel": ch,
         "cohens_d": d_all[k][i], "p": p_all[k][i], "q_fdr": q_all[k][i]}
        for k, (g1, g2, band) in enumerate(keys) for i, ch in enumerate(CHANNELS)
    ]
    pd.DataFrame(rows).round(4).to_csv(RESULTS / "topomap_effects.csv", index=False)

    info = make_info()
    vmax = np.abs(np.array(d_all)).max()
    fig, axes = plt.subplots(len(CONTRASTS), len(BANDS), figsize=(3.2 * len(BANDS), 3.2 * len(CONTRASTS)))
    for k, (g1, g2, band) in enumerate(keys):
        i, j = divmod(k, len(BANDS))
        ax = axes[i, j]
        im, _ = mne.viz.plot_topomap(
            d_all[k], info, axes=ax, show=False, cmap="RdBu_r", vlim=(-vmax, vmax),
            mask=q_all[k] < 0.05,
            mask_params=dict(marker="o", markerfacecolor="w", markeredgecolor="k", markersize=8),
        )
        if i == 0:
            ax.set_title(band, fontsize=14)
        if j == 0:
            ax.text(-0.15, 0.5, f"{g1} - {g2}", transform=ax.transAxes,
                    rotation=90, va="center", ha="center", fontsize=14)

    fig.colorbar(im, ax=axes, shrink=0.6, label="Cohen's d (log relative power)")
    fig.savefig(RESULTS / "topomaps_group_differences.png", dpi=200, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    main()