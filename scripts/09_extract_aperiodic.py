"""Extract aperiodic-corrected alpha features and save them to results/features_aperiodic.csv."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.data import RESULTS, load_participants, recording_path
from src.features_aperiodic import aperiodic_features
from src.preprocessing import load_recording, make_epochs

rows = []
for _, p in load_participants().iterrows():
    pid = p["participant_id"]
    epochs = make_epochs(load_recording(recording_path(pid)))
    rows.append({"participant_id": pid, "group": p["group"], **aperiodic_features(epochs)})
    print(pid, p["group"])

df = pd.DataFrame(rows)
df.to_csv(RESULTS / "features_aperiodic.csv", index=False)
print(f"\nSaved {df.shape[0]} subjects x {df.shape[1] - 2} features")

# Sanity check: channel-averaged values by group
summary = pd.DataFrame({
    name: df[[c for c in df.columns if c.startswith(f"{name}_")]].mean(axis=1)
    for name in ["aperiodic_exponent", "alpha_peak_height", "alpha_peak_freq", "alpha_area"]
})
summary["group"] = df["group"]
print(summary.groupby("group").mean().round(3))