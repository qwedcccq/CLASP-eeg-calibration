"""CLASP: common / class-differential calibration for two-class EEG decoders.

The estimator has three parts:
1. A common component c, estimated from unlabeled target data under equal class
   weights.
2. A class-differential component s, estimated from a small, recent labeled
   block.
3. A hierarchical weight w that interpolates between the source-anchored
   estimate and the target label-only estimate.  An unsupervised PCA subspace
   and a source/target covariance mixture are selected by cross-validation
   inside the labeled block.

Only the labeled block is used for model selection; test labels are not used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = np.unique(y_true)
    return float(np.mean([np.mean(y_pred[y_true == k] == k) for k in classes]))


def fit_lda(X: np.ndarray, y: np.ndarray, reg: float = 1e-3):
    """Shared-covariance nearest-centroid classifier."""
    classes = np.unique(y)
    means = np.stack([X[y == k].mean(0) for k in classes])
    Sw = np.zeros((X.shape[1], X.shape[1]))
    for i, k in enumerate(classes):
        R = X[y == k] - means[i]
        Sw += R.T @ R
    Sw /= max(len(y) - len(classes), 1)
    Sw += reg * np.trace(Sw) / Sw.shape[0] * np.eye(Sw.shape[0])
    return means, np.linalg.inv(Sw)


def predict_lda(X: np.ndarray, means: np.ndarray, Sinv: np.ndarray) -> np.ndarray:
    diff = X[:, None, :] - means[None, :, :]
    d = np.einsum("nkd,df,nkf->nk", diff, Sinv, diff)
    return np.argmin(d, axis=1)


def pca_fit(X: np.ndarray, d: int):
    mu = X.mean(0)
    Xc = X - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    d = min(d, Vt.shape[0])
    return mu, Vt[:d].T


def _split_labeled(y: np.ndarray, rng: np.random.Generator):
    A, B = [], []
    for k in np.unique(y):
        idx = np.where(y == k)[0]
        idx = rng.permutation(idx)
        h = max(len(idx) // 2, 1)
        A.append(idx[:h])
        B.append(idx[h:])
    return np.concatenate(A), np.concatenate(B)


def _counts(y: np.ndarray) -> dict:
    return {int(k): int(np.sum(y == k)) for k in np.unique(y)}


def _weights(mu_l, mu_s, c, Sinv, n_source_per_class, n_pool, n_label_per_class):
    """Hierarchical weight w from the whitened total-anchor discrepancy."""
    dk = mu_l - (mu_s + c)
    sig_c2 = 1.0 / (2.0 * n_source_per_class) + 1.0 / n_pool
    sig_l2 = 1.0 / max(n_label_per_class, 1)
    d = Sinv.shape[0]
    tau = float(np.mean([dk[k] @ Sinv @ dk[k] for k in range(len(dk))])) / d
    tau = max(0.0, tau - sig_c2 - sig_l2)
    if tau <= 0:
        return 0.0
    return (tau + sig_c2) / (tau + sig_c2 + sig_l2)


def _mixed_covariance(Z_labeled, y_labeled, Sw_source, alpha, reg=1e-3):
    _, Sinv_l = fit_lda(Z_labeled, y_labeled, reg=reg)
    Sw_t = np.linalg.inv(Sinv_l)
    Sw = (1.0 - alpha) * Sw_t + alpha * Sw_source
    Sw += reg * np.trace(Sw) / Sw.shape[0] * np.eye(Sw.shape[0])
    return np.linalg.inv(Sw)


@dataclass
class CLASP:
    """Two-class common / class-differential calibration.

    Parameters
    ----------
    d_grid:
        Candidate PCA dimensions.  The default grid covers 10--252 dimensions
        and is clipped to the available rank.
    alpha_grid:
        Candidate source-covariance mixture weights.
    n_splits:
        Number of repeated stratified half-splits used inside the labeled block.
    random_state:
        Seed for the splits.
    reg:
        Covariance regularization.
    """

    d_grid: Sequence[int] | None = None
    alpha_grid: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0)
    n_splits: int = 10
    random_state: int = 0
    reg: float = 1e-3

    def fit(self, X_source, y_source, X_pool, X_labeled, y_labeled):
        X_source = np.asarray(X_source, float)
        X_pool = np.asarray(X_pool, float)
        X_labeled = np.asarray(X_labeled, float)
        y_source = np.asarray(y_source, int)
        y_labeled = np.asarray(y_labeled, int)
        if set(np.unique(y_source)) != {0, 1}:
            raise ValueError("CLASP requires labels 0 and 1")
        if set(np.unique(y_labeled)) != {0, 1}:
            raise ValueError("CLASP requires labels 0 and 1")

        n_source_per_class = min(_counts(y_source).values())
        max_d = min(X_source.shape[1], len(X_source) + len(X_pool))
        default_grid = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100,
                        120, 150, 200, 252, max_d)
        base = self.d_grid if self.d_grid is not None else default_grid
        d_grid = sorted({min(int(d), max_d) for d in base if 2 <= d <= max_d})

        rng = np.random.default_rng(self.random_state)
        best = (-1.0, None)
        for d in d_grid:
            mu_p, comp = pca_fit(np.vstack([X_source, X_pool]), d)
            Zs = (X_source - mu_p) @ comp
            Zp = (X_pool - mu_p) @ comp
            Zl = (X_labeled - mu_p) @ comp
            mu_s, Sinv_s = fit_lda(Zs, y_source, reg=self.reg)
            Sw_s = np.linalg.inv(Sinv_s)
            c = Zp.mean(0) - mu_s.mean(0)
            for alpha in self.alpha_grid:
                scores = []
                for _ in range(self.n_splits):
                    A, B = _split_labeled(y_labeled, rng)
                    mu_A = np.stack([Zl[A][y_labeled[A] == k].mean(0)
                                     for k in range(2)])
                    w = _weights(mu_A, mu_s, c, Sinv_s,
                                 n_source_per_class, len(X_pool),
                                 min(_counts(y_labeled[A]).values()))
                    means = np.stack([
                        (1 - w) * (mu_s[0] + c) + w * mu_A[0],
                        (1 - w) * (mu_s[1] + c) + w * mu_A[1],
                    ])
                    S = _mixed_covariance(Zl[A], y_labeled[A], Sw_s, alpha, self.reg)
                    pred = predict_lda(Zl[B], means, S)
                    scores.append(balanced_accuracy(y_labeled[B], pred))
                score = float(np.mean(scores))
                if score > best[0]:
                    best = (score, (d, alpha))
        if best[1] is None:
            raise RuntimeError("no candidate model was fitted")

        d, alpha = best[1]
        mu_p, comp = pca_fit(np.vstack([X_source, X_pool]), d)
        Zs = (X_source - mu_p) @ comp
        Zp = (X_pool - mu_p) @ comp
        Zl = (X_labeled - mu_p) @ comp
        mu_s, Sinv_s = fit_lda(Zs, y_source, reg=self.reg)
        Sw_s = np.linalg.inv(Sinv_s)
        c = Zp.mean(0) - mu_s.mean(0)
        mu_l = np.stack([Zl[y_labeled == k].mean(0) for k in range(2)])
        w = _weights(mu_l, mu_s, c, Sinv_s, n_source_per_class,
                     len(X_pool), min(_counts(y_labeled).values()))
        means = np.stack([
            (1 - w) * (mu_s[0] + c) + w * mu_l[0],
            (1 - w) * (mu_s[1] + c) + w * mu_l[1],
        ])
        S = _mixed_covariance(Zl, y_labeled, Sw_s, alpha, self.reg)

        self.pca_mean_ = mu_p
        self.pca_components_ = comp
        self.source_means_ = mu_s
        self.source_precision_ = Sinv_s
        self.common_ = c
        self.label_means_ = mu_l
        self.means_ = means
        self.precision_ = S
        self.weight_ = float(w)
        self.d_ = int(d)
        self.alpha_ = float(alpha)
        self.cv_score_ = float(best[0])
        return self

    def _project(self, X):
        return (np.asarray(X, float) - self.pca_mean_) @ self.pca_components_

    def predict(self, X):
        return predict_lda(self._project(X), self.means_, self.precision_)

    def score(self, X, y):
        return balanced_accuracy(y, self.predict(X))


class LabelOnly:
    """Few-shot target-only LDA baseline."""

    def __init__(self, reg: float = 1e-3):
        self.reg = reg

    def fit(self, X_labeled, y_labeled):
        if set(np.unique(np.asarray(y_labeled, int))) != {0, 1}:
            raise ValueError("LabelOnly requires labels 0 and 1")
        self.means_, self.precision_ = fit_lda(
            np.asarray(X_labeled, float), np.asarray(y_labeled, int), reg=self.reg)
        return self

    def predict(self, X):
        return predict_lda(np.asarray(X, float), self.means_, self.precision_)

    def score(self, X, y):
        return balanced_accuracy(y, self.predict(X))


class COnly:
    """Source classifier with a label-free common-component correction."""

    def __init__(self, reg: float = 1e-3):
        self.reg = reg

    def fit(self, X_source, y_source, X_pool):
        X_source = np.asarray(X_source, float)
        X_pool = np.asarray(X_pool, float)
        y_source = np.asarray(y_source, int)
        if set(np.unique(y_source)) != {0, 1}:
            raise ValueError("COnly requires labels 0 and 1")
        mu_s, Sinv = fit_lda(X_source, y_source, reg=self.reg)
        c = X_pool.mean(0) - mu_s.mean(0)
        self.means_ = mu_s + c
        self.precision_ = Sinv
        return self

    def predict(self, X):
        return predict_lda(np.asarray(X, float), self.means_, self.precision_)

    def score(self, X, y):
        return balanced_accuracy(y, self.predict(X))
