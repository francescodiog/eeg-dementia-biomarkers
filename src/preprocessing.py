"""Loading and epoching of the EEG recordings."""
import mne


def load_recording(path) -> mne.io.BaseRaw:
    return mne.io.read_raw_eeglab(path, preload=True, verbose="error")


def make_epochs(raw, duration: float = 4.0, overlap: float = 2.0) -> mne.Epochs:
    """Split a recording into fixed-length epochs with 50% overlap."""
    return mne.make_fixed_length_epochs(
        raw, duration=duration, overlap=overlap, preload=True, verbose="error"
    )