"""ds007169 download and feature preparation.

OpenNeuro ds007169 (CC0): 18 subjects, 19 EEG channels, 250 Hz, 1--4-back
auditory n-back.  The reproduction uses the 1-back and 4-back conditions;
the tutorial block is the source and the main block is the target.
"""

from __future__ import annotations

import csv
import urllib.request
from pathlib import Path

import mne
import numpy as np

from .features import band_power_features

S3 = "https://s3.amazonaws.com/openneuro.org/ds007169"
SUBJECTS = tuple(f"sub-{i:03d}" for i in
                 (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                  14, 15, 16, 18, 19, 20))
FILES = ("_task-nback_eeg.vhdr", "_task-nback_eeg.eeg", "_task-nback_eeg.vmrk",
         "_task-nback_eeg.json", "_task-nback_channels.tsv",
         "_task-nback_events.tsv")


def download(dest: str | Path, force: bool = False) -> None:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for sub in SUBJECTS:
        for suffix in FILES:
            name = f"{sub}{suffix}"
            target = dest / sub / "eeg" / name
            if target.exists() and not force:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            print(f"download {name}")
            with urllib.request.urlopen(f"{S3}/{sub}/eeg/{name}", timeout=120) as r, \
                    target.open("wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)


def prepare(root: str | Path, out: str | Path) -> None:
    root = Path(root)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for sub in SUBJECTS:
        cp = out / f"{sub}.npz"
        if cp.exists():
            continue
        base = root / sub / "eeg"
        raw = mne.io.read_raw_brainvision(
            base / f"{sub}_task-nback_eeg.vhdr", preload=True, verbose="ERROR")
        raw.pick_types(eeg=True, eog=False, ecg=False, misc=False)
        if len(raw.ch_names) != 19:
            raise RuntimeError(f"expected 19 EEG channels, got {len(raw.ch_names)}")
        X = raw.get_data()
        sf = raw.info["sfreq"]
        rows = list(csv.DictReader(
            open(base / f"{sub}_task-nback_events.tsv", encoding="utf-8"),
            delimiter="\t"))
        trials = [r for r in rows if r["trial_type"] in ("1-back", "4-back")]
        epochs, y, tutorial, matched = [], [], [], []
        for r in trials:
            onset = float(r["onset"])
            a = int(round(onset * sf)) + int(0.2 * sf)
            b = int(round(onset * sf)) + int(1.2 * sf)
            if a < 0 or b > X.shape[1]:
                continue
            epochs.append(X[:, a:b])
            y.append(0 if r["trial_type"] == "1-back" else 1)
            tutorial.append(r["istutorial"].lower() == "true")
            matched.append(r["matched"].lower() == "true")
        F = band_power_features(np.stack(epochs), sf)
        np.savez_compressed(cp, X=F, y=np.asarray(y), tutorial=np.asarray(tutorial),
                            matched=np.asarray(matched))
        print(f"prepared {sub} {F.shape}")


def load_subject(out: str | Path, sub: str):
    d = np.load(Path(out) / f"{sub}.npz")
    return d["X"], d["y"], d["tutorial"], d["matched"]
