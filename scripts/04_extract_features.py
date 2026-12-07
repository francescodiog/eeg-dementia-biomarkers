"""Extract spectral features for all subjects and save them to results/features.csv."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.data import RESULTS, load_participants, recording_path
from src.features import BANDS, subject_features
from src.preprocessing import load_recording, make_epochs

rows = []
for _, p in load_participants().iterrows():
    pid = p["participant_id"]
    epochs = make_epochs(load_recording(recording_path(pid)))
    feats = subject_features(epochs)
    rows.append({"participant_id": pid, "group": p["group"], **feats})
    print(pid, p["group"], len(epochs), "epochs")

df = pd.DataFrame(rows)
df.to_csv(RESULTS / "features.csv", index=False)
print(f"\nSaved {df.shape[0]} subjects x {df.shape[1] - 2} features")

# Quick sanity check: relative power averaged over channels, by group
summary = pd.DataFrame({
    band: df[[c for c in df.columns if c.startswith(f"relpow_{band}_")]].mean(axis=1)
    for band in BANDS
})
summary["group"] = df["group"]
print(summary.groupby("group").mean().round(3))