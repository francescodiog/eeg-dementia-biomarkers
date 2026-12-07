"""Explore the OpenNeuro ds004504 dataset: participants, recording durations, one example."""
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ds004504"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

GROUPS = {"A": "AD", "F": "FTD", "C": "CN"}

# 1. Participants table
participants = pd.read_csv(DATA / "participants.tsv", sep="\t")
print("Columns:", participants.columns.tolist())
participants["group"] = participants["Group"].map(GROUPS)
print("\nSubjects per group:")
print(participants["group"].value_counts(dropna=False))
print("\nAge and MMSE by group:")
print(participants.groupby("group")[["Age", "MMSE"]].agg(["mean", "std", "min", "max"]).round(1))

# 2. Recording info (header only, no data loaded)
files = sorted((DATA / "derivatives").rglob("*.set"))
print(f"\nFound {len(files)} preprocessed recordings")

rows = []
for f in files:
    raw = mne.io.read_raw_eeglab(f, preload=False, verbose="error")
    rows.append({
        "participant_id": f.name.split("_")[0],
        "sfreq": raw.info["sfreq"],
        "n_channels": len(raw.ch_names),
        "duration_min": raw.times[-1] / 60,
    })
recordings = pd.DataFrame(rows).merge(participants, on="participant_id")
recordings.to_csv(RESULTS / "recordings_summary.csv", index=False)
print("\nRecording duration (min) by group:")
print(recordings.groupby("group")["duration_min"].describe().round(1))
print("\nSampling rates:", recordings["sfreq"].unique())
print("Channel counts:", recordings["n_channels"].unique())

# 3. One example recording
example = mne.io.read_raw_eeglab(files[0], preload=True, verbose="error")
print("\nChannels:", example.ch_names)
example.plot(duration=10, n_channels=19, scalings="auto", show=False)
example.compute_psd(fmin=0.5, fmax=45).plot(show=False)
plt.show()