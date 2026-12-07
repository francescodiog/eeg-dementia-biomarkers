"""Count epochs per subject to check the amount of data available per group."""
from src.data import RESULTS, load_participants, recording_path
from src.preprocessing import load_recording, make_epochs

import pandas as pd

rows = []
for _, p in load_participants().iterrows():
    pid = p["participant_id"]
    epochs = make_epochs(load_recording(recording_path(pid)))
    rows.append({"participant_id": pid, "group": p["group"], "n_epochs": len(epochs)})
    print(pid, len(epochs))

df = pd.DataFrame(rows)
df.to_csv(RESULTS / "epochs_per_subject.csv", index=False)
print(df.groupby("group")["n_epochs"].describe().round(1))