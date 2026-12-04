"""Log band-power features used by the two reproduction datasets."""

from __future__ import annotations

import numpy as np
from scipy.signal import welch

BANDS = ((4, 8), (8, 13), (13, 20), (20, 30))


def band_power_features(epochs: np.ndarray, fs: float,
                        bands=BANDS) -> np.ndarray:
    """Convert (trials, channels, samples) epochs to log band power.

    Returns an array of shape (trials, channels * len(bands)).  Bands are
    concatenated in order; within a band, channels follow the input order.
    """
    epochs = np.asarray(epochs, float)
    out = []
    for trial in epochs:
        f, P = welch(trial, fs=fs, nperseg=min(256, trial.shape[1]), axis=1)
        row = []
        for lo, hi in bands:
            m = (f >= lo) & (f <= hi)
            row.append(np.log(P[:, m].mean(1) + 1e-12))
        out.append(np.concatenate(row))
    return np.asarray(out, float)


def epoch_signal(X: np.ndarray, onsets, fs: float,
                 t0: float = 0.2, t1: float = 1.2,
                 offset: int = 1) -> np.ndarray:
    """Cut epochs from a (channels, samples) array.

    ``onsets`` are event latencies in samples (1-based by default, matching
    EEGLAB).  Epochs that exceed the recording are skipped.
    """
    a = int(t0 * fs)
    b = int(t1 * fs)
    epochs = []
    for onset in onsets:
        start = int(onset) - offset + a
        stop = int(onset) - offset + b
        if start < 0 or stop > X.shape[1]:
            continue
        epochs.append(X[:, start:stop])
    return np.asarray(epochs, float)


def band_power_from_signal(X: np.ndarray, onsets, fs: float,
                           t0: float = 0.2, t1: float = 1.2,
                           offset: int = 1) -> np.ndarray:
    epochs = epoch_signal(X, onsets, fs, t0=t0, t1=t1, offset=offset)
    return band_power_features(epochs, fs)
