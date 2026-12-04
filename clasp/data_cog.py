"""COG-BCI download and feature preparation.

COG-BCI is distributed on Zenodo (record 7413650, CC BY 4.0).  The raw files
are EEGLAB .set/.fdt recordings.  This module downloads the subject archives,
extracts 4-band log power for the 0-back and 2-back conditions, and saves one
NumPy archive per subject/session.
"""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import scipy.io as sio

from .features import band_power_from_signal

ZENODO_API = "https://zenodo.org/api/records/7413650"
SESSIONS = ("ses-S1", "ses-S2", "ses-S3")
CONDITIONS = {"zeroBACK": "6021", "twoBACK": "6221"}


def download(dest: str | Path, subjects=None, force: bool = False) -> None:
    """Download and unzip COG-BCI subject archives.

    The full dataset is large (~30 GB).  ``subjects`` can be an iterable of
    integers to download a subset.
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(ZENODO_API, timeout=60) as r:
        record = json.load(r)
    files = {f["key"]: f["links"]["self"] for f in record.get("files", [])}
    wanted = set(range(1, 30)) if subjects is None else set(subjects)
    for key, url in files.items():
        if key.startswith("sub-"):
            try:
                n = int(key.split("-")[1].split(".")[0])
            except ValueError:
                continue
            if n not in wanted:
                continue
            target = dest / key
            if target.exists() and not force:
                print(f"skip {key}")
                continue
            print(f"download {key}")
            _download(url, target)
            with zipfile.ZipFile(target) as zf:
                zf.extractall(dest)
        elif key in ("notebook.mat", "COG-BCI_info.pdf"):
            target = dest / key
            if not target.exists() or force:
                print(f"download {key}")
                _download(url, target)


def _download(url: str, target: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as r, target.open("wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)


def _channel_labels(set_path: Path):
    d = sio.loadmat(str(set_path), squeeze_me=True, struct_as_record=False)
    return [str(c.labels) for c in d["chanlocs"]]


def _load_condition(set_path: Path, labels):
    d = sio.loadmat(str(set_path), squeeze_me=True, struct_as_record=False)
    srate = int(d["srate"])
    nb = int(d["nbchan"])
    pnts = int(d["pnts"])
    X = np.fromfile(str(set_path).replace(".set", ".fdt"),
                    dtype=np.float32).reshape(pnts, nb).T.astype(float)
    if labels is not None:
        current = _channel_labels(set_path)
        pos = [current.index(c) for c in labels]
        X = X[pos]
    pref = CONDITIONS[set_path.stem]
    onsets = [int(e.latency) for e in d["event"] if str(e.type) == pref]
    return band_power_from_signal(X, onsets, srate)


def prepare(root: str | Path, out: str | Path) -> None:
    """Extract features for every subject/session in ``root``."""
    root = Path(root)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    base_labels = _channel_labels(root / "sub-01" / "ses-S1" / "eeg" / "zeroBACK.set")
    for sub_dir in sorted(p for p in root.glob("sub-*") if p.is_dir()):
        sub = sub_dir.name
        labels = _channel_labels(sub_dir / "ses-S1" / "eeg" / "zeroBACK.set")
        common = [c for c in base_labels if c in labels]
        for ses in SESSIONS:
            eeg = sub_dir / ses / "eeg"
            if not (eeg / "zeroBACK.set").exists():
                continue
            parts = []
            for cond in CONDITIONS:
                F = _load_condition(eeg / f"{cond}.set", common)
                parts.append(F)
            if parts[0].shape[0] != parts[1].shape[0]:
                raise RuntimeError("zeroBACK and twoBACK trial counts differ")
            X = np.vstack(parts)
            y = np.repeat(np.arange(len(CONDITIONS)), parts[0].shape[0])
            np.savez_compressed(out / f"{sub}_{ses}.npz", X=X, y=y)
            print(f"prepared {sub} {ses} {X.shape}")


def load_session(out: str | Path, sub: str, ses: str):
    d = np.load(Path(out) / f"{sub}_{ses}.npz")
    return d["X"], d["y"]
