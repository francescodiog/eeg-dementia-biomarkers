"""Plot the mean power spectrum of each diagnostic group."""
import matplotlib.pyplot as plt
import numpy as np

from src.data import RESULTS, load_participants, recording_path
from src.preprocessing import load_recording

participants = load_participants()
spectra = {"AD": [], "FTD": [], "CN": []}

for _, p in participants.iterrows():
    raw = load_recording(recording_path(p["participant_id"]))
    psd = raw.compute_psd(method="welch", fmin=0.5, fmax=45, n_fft=2048,
                          n_overlap=1024, verbose="error")
    data, freqs = psd.get_data(return_freqs=True)
    spectra[p["group"]].append(np.log10(data.mean(axis=0)))  # mean over channels
    print(p["participant_id"], p["group"])

fig, ax = plt.subplots(figsize=(8, 5))
for group, curves in spectra.items():
    curves = np.array(curves)
    mean = curves.mean(axis=0)
    sem = curves.std(axis=0) / np.sqrt(len(curves))
    ax.plot(freqs, mean, label=f"{group} (n={len(curves)})")
    ax.fill_between(freqs, mean - sem, mean + sem, alpha=0.2)

ax.axvspan(8, 13, color="grey", alpha=0.1, label="alpha band")
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("log10 power (V²/Hz)")
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS / "psd_by_group.png", dpi=200)
plt.show()