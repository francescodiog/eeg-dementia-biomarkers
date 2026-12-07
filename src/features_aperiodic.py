"""Aperiodic-corrected alpha features: 1/f line fitted outside the alpha range."""
import numpy as np

FIT_RANGES = [(2, 6), (15, 35)]
ALPHA_RANGE = (6, 14)


def _mask(freqs, ranges):
    return np.any([(freqs >= lo) & (freqs <= hi) for lo, hi in ranges], axis=0)


def aperiodic_features(epochs) -> dict:
    psd, freqs = epochs.compute_psd(
        method="welch", fmin=1, fmax=40, n_fft=1000, n_overlap=500, verbose="error"
    ).get_data(return_freqs=True)
    psd = np.median(psd, axis=0)  # (n_channels, n_freqs), median over epochs
    log_f, log_p = np.log10(freqs), np.log10(psd)

    fit_mask = _mask(freqs, FIT_RANGES)
    alpha_mask = _mask(freqs, [ALPHA_RANGE])
    step = freqs[1] - freqs[0]

    feats = {}
    for i, ch in enumerate(epochs.ch_names):
        slope, offset = np.polyfit(log_f[fit_mask], log_p[i, fit_mask], 1)
        resid = log_p[i] - (offset + slope * log_f)
        alpha_resid = resid[alpha_mask]
        peak = np.argmax(alpha_resid)
        feats[f"aperiodic_exponent_{ch}"] = -slope
        feats[f"aperiodic_offset_{ch}"] = offset
        feats[f"alpha_peak_height_{ch}"] = alpha_resid[peak]
        feats[f"alpha_peak_freq_{ch}"] = freqs[alpha_mask][peak]
        feats[f"alpha_area_{ch}"] = np.clip(alpha_resid, 0, None).sum() * step
    return feats