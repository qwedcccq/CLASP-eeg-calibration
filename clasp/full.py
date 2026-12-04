"""Full-dimensional CLASP variant.

This variant keeps all features and selects, inside the labeled block, the
hierarchical weight w and a covariance source from
{label, source, pool, label+source, label+pool, source+pool, equal}.
It is the variant reported for ds007169 in the README.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import (_counts, _split_labeled, balanced_accuracy, fit_lda,
                    predict_lda)

W_GRID = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
COV_WEIGHTS = (
    (1.0, 0.0, 0.0),   # label
    (0.0, 1.0, 0.0),   # source
    (0.0, 0.0, 1.0),   # pool
    (0.5, 0.5, 0.0),   # label + source
    (0.5, 0.0, 0.5),   # label + pool
    (0.0, 0.5, 0.5),   # source + pool
    (1 / 3, 1 / 3, 1 / 3),
)


def _psd(S: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    w, V = np.linalg.eigh((S + S.T) / 2)
    w = np.maximum(w, floor)
    return V @ np.diag(w) @ V.T


@dataclass
class CLASPFull:
    n_splits: int = 5
    random_state: int = 0
    reg: float = 1e-3

    def fit(self, X_source, y_source, X_pool, X_labeled, y_labeled):
        X_source = np.asarray(X_source, float)
        X_pool = np.asarray(X_pool, float)
        X_labeled = np.asarray(X_labeled, float)
        y_source = np.asarray(y_source, int)
        y_labeled = np.asarray(y_labeled, int)
        if set(np.unique(y_source)) != {0, 1} or set(np.unique(y_labeled)) != {0, 1}:
            raise ValueError("CLASPFull requires labels 0 and 1")

        mu_s, Sinv_s = fit_lda(X_source, y_source, reg=self.reg)
        Sw_s = np.linalg.inv(Sinv_s)
        d = X_source.shape[1]
        Sw_pool = np.cov(X_pool.T)
        Sw_pool += 1e-6 * np.trace(Sw_pool) / d * np.eye(d)
        c = X_pool.mean(0) - mu_s.mean(0)
        rng = np.random.default_rng(self.random_state)
        best = (-1.0, None)
        for w in W_GRID:
            for weights in COV_WEIGHTS:
                scores = []
                for _ in range(self.n_splits):
                    A, B = _split_labeled(y_labeled, rng)
                    mu_A = np.stack([X_labeled[A][y_labeled[A] == k].mean(0)
                                     for k in (0, 1)])
                    delta = mu_A[1] - mu_A[0]
                    Sw_pw = _psd(Sw_pool - 0.25 * np.outer(delta, delta))
                    _, Sinv_A = fit_lda(X_labeled[A], y_labeled[A], reg=self.reg)
                    Sw_A = np.linalg.inv(Sinv_A)
                    wl, ws, wp = weights
                    Sw = wl * Sw_A + ws * Sw_s + wp * Sw_pw
                    Sw += self.reg * np.trace(Sw) / d * np.eye(d)
                    means = (1 - w) * (mu_s + c) + w * mu_A
                    pred = predict_lda(X_labeled[B], means, np.linalg.inv(Sw))
                    scores.append(balanced_accuracy(y_labeled[B], pred))
                score = float(np.mean(scores))
                if score > best[0]:
                    best = (score, (w, weights))
        if best[1] is None:
            raise RuntimeError("no candidate model was fitted")

        w, weights = best[1]
        mu_l = np.stack([X_labeled[y_labeled == k].mean(0) for k in (0, 1)])
        delta = mu_l[1] - mu_l[0]
        Sw_pw = _psd(Sw_pool - 0.25 * np.outer(delta, delta))
        _, Sinv_l = fit_lda(X_labeled, y_labeled, reg=self.reg)
        Sw_l = np.linalg.inv(Sinv_l)
        wl, ws, wp = weights
        Sw = wl * Sw_l + ws * Sw_s + wp * Sw_pw
        Sw += self.reg * np.trace(Sw) / d * np.eye(d)
        self.means_ = (1 - w) * (mu_s + c) + w * mu_l
        self.precision_ = np.linalg.inv(Sw)
        self.weight_ = float(w)
        self.cov_weights_ = weights
        self.cv_score_ = float(best[0])
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return predict_lda(np.asarray(X, float), self.means_, self.precision_)

    def score(self, X, y):
        return balanced_accuracy(y, self.predict(X))
