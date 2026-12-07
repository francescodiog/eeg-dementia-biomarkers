"""Spectral feature extraction from epoched EEG."""
import numpy as np

BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),
}
TOTAL_RANGE = (0.5, 45)


def _power(psd: np.ndarray, freqs: np.ndarray, band: tuple) -> np.ndarray:
    """Sum of the PSD inside a band. Shape: (n_epochs, n_channels)."""
    mask = (freqs >= band[0]) & (freqs < band[1])
    return psd[..., mask].sum(axis=-1)


def subject_features(epochs) -> dict:
    """One feature vector per subject: median over epochs of per-epoch features."""
    psd, freqs = epochs.compute_psd(
        method="welch", fmin=TOTAL_RANGE[0], fmax=TOTAL_RANGE[1],
        n_fft=1000, n_overlap=500, verbose="error",
    ).get_data(return_freqs=True)  # (n_epochs, n_channels, n_freqs)

    channels = epochs.ch_names
    total = _power(psd, freqs, (TOTAL_RANGE[0], TOTAL_RANGE[1] + 1e-6))
    band_power = {name: _power(psd, freqs, rng) for name, rng in BANDS.items()}

    feats = {}

    # Relative band power
    for name, power in band_power.items():
        values = np.median(power / total, axis=0)
        feats.update({f"relpow_{name}_{ch}": v for ch, v in zip(channels, values)})

    # Theta/alpha ratio
    ratio = np.median(band_power["theta"] / band_power["alpha"], axis=0)
    feats.update({f"theta_alpha_{ch}": v for ch, v in zip(channels, ratio)})

    # Spectral entropy (normalised to 0-1)
    p = psd / psd.sum(axis=-1, keepdims=True)
    entropy = -(p * np.log(p)).sum(axis=-1) / np.log(psd.shape[-1])
    entropy = np.median(entropy, axis=0)
    feats.update({f"spec_entropy_{ch}": v for ch, v in zip(channels, entropy)})

    return feats