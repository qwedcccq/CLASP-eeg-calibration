"""Reproduce the two reported data sets with CLASP.

Examples
--------
python -m clasp.reproduce --dataset cog --features data/cog_features
python -m clasp.reproduce --dataset ds007169 --features data/ds007169_features
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data_cog import load_session
from .data_ds007169 import load_subject
from .full import CLASPFull
from .model import CLASP, LabelOnly, balanced_accuracy

B = 10
N_TEST = 20
N_POOL = 40

COG_SUBJECTS = tuple(f"sub-{i:02d}" for i in
                     (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                      17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 28, 29))
DS007169_SUBJECTS = tuple(f"sub-{i:03d}" for i in
                          (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                           14, 15, 16, 18, 19, 20))


def _blocks(y: np.ndarray, B: int = B):
    out = {k: [] for k in ("pool", "late", "test")}
    for k in np.unique(y):
        idx = np.where(y == k)[0]
        n = len(idx)
        out["test"].append(idx[n - N_TEST:])
        out["late"].append(idx[n - N_TEST - B:n - N_TEST])
        out["pool"].append(idx[:N_POOL])
    return {k: np.concatenate(v) for k, v in out.items()}


def _sessions(sub: str):
    if sub == "sub-28":
        return ("ses-S2", "ses-S3")
    return ("ses-S1", "ses-S2", "ses-S3")


def run_cog(features: str | Path, seed: int = 0, mode: str = "pca") -> dict:
    data = {}
    for sub in COG_SUBJECTS:
        for ses in _sessions(sub):
            data[(sub, ses)] = load_session(features, sub, ses)
    rows = []
    for sub in COG_SUBJECTS:
        per_clasp, per_label = [], []
        for a in _sessions(sub):
            for b in _sessions(sub):
                if a == b:
                    continue
                Fs, ys = data[(sub, a)]
                Ft, yt = data[(sub, b)]
                blk = _blocks(yt)
                cls = CLASP if mode == "pca" else CLASPFull
                model = cls(random_state=seed).fit(
                    Fs, ys, Ft[blk["pool"]], Ft[blk["late"]], yt[blk["late"]])
                base = LabelOnly().fit(Ft[blk["late"]], yt[blk["late"]])
                per_clasp.append(model.score(Ft[blk["test"]], yt[blk["test"]]))
                per_label.append(base.score(Ft[blk["test"]], yt[blk["test"]]))
        rows.append({"subject": sub, "clasp": float(np.mean(per_clasp)),
                     "label_only": float(np.mean(per_label))})
    return _summary(rows, "COG-BCI")


def run_ds007169(features: str | Path, seed: int = 0, mode: str = "pca") -> dict:
    rows = []
    for sub in DS007169_SUBJECTS:
        X, y, tutorial, _ = load_subject(features, sub)
        src = np.where(tutorial)[0]
        tgt = np.where(~tutorial)[0]
        Fs, ys = X[src], y[src]
        Ft, yt = X[tgt], y[tgt]
        blk = _blocks(yt)
        cls = CLASP if mode == "pca" else CLASPFull
        model = cls(random_state=seed).fit(
            Fs, ys, Ft[blk["pool"]], Ft[blk["late"]], yt[blk["late"]])
        base = LabelOnly().fit(Ft[blk["late"]], yt[blk["late"]])
        rows.append({"subject": sub,
                     "clasp": model.score(Ft[blk["test"]], yt[blk["test"]]),
                     "label_only": base.score(Ft[blk["test"]], yt[blk["test"]])})
    return _summary(rows, "ds007169")


def _summary(rows, name):
    clasp = np.array([r["clasp"] for r in rows])
    label = np.array([r["label_only"] for r in rows])
    diff = clasp - label
    out = {
        "dataset": name,
        "n_subjects": len(rows),
        "clasp_mean": float(clasp.mean()),
        "label_mean": float(label.mean()),
        "difference": float(diff.mean()),
        "positive_fraction": float(np.mean(diff > 0)),
        "rows": rows,
    }
    print(f"{name}: CLASP {clasp.mean() * 100:.2f} vs label-only "
          f"{label.mean() * 100:.2f}; difference {diff.mean() * 100:+.2f} "
          f"({np.mean(diff > 0):.0%} subjects positive)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("cog", "ds007169"), required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mode", choices=("pca", "full"), default="pca")
    args = ap.parse_args()
    if args.dataset == "cog":
        result = run_cog(args.features, seed=args.seed, mode=args.mode)
    else:
        result = run_ds007169(args.features, seed=args.seed, mode=args.mode)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1, ensure_ascii=False),
                       encoding="utf-8")


if __name__ == "__main__":
    main()
