import numpy as np
from clasp import CLASP, LabelOnly


def make_data(seed=0):
    rng = np.random.default_rng(seed)
    D = 40
    mu0 = rng.normal(0, 1, D)
    mu1 = rng.normal(0, 1, D) + 1.5
    Xs = np.vstack([rng.normal(mu0, 1, (80, D)), rng.normal(mu1, 1, (80, D))])
    ys = np.repeat([0, 1], 80)
    c = rng.normal(0, 0.3, D)
    s = rng.normal(0, 0.6, D)
    Xp = np.vstack([rng.normal(mu0 + c - s, 1, (40, D)),
                    rng.normal(mu1 + c + s, 1, (40, D))])
    Xl = np.vstack([rng.normal(mu0 + c - s, 1, (10, D)),
                    rng.normal(mu1 + c + s, 1, (10, D))])
    yl = np.repeat([0, 1], 10)
    Xt = np.vstack([rng.normal(mu0 + c - s, 1, (50, D)),
                    rng.normal(mu1 + c + s, 1, (50, D))])
    yt = np.repeat([0, 1], 50)
    return Xs, ys, Xp, Xl, yl, Xt, yt


def test_clasp_runs():
    Xs, ys, Xp, Xl, yl, Xt, yt = make_data()
    model = CLASP(n_splits=3, random_state=0).fit(Xs, ys, Xp, Xl, yl)
    assert model.predict(Xt).shape == yt.shape
    assert model.score(Xt, yt) > 0.6
    base = LabelOnly().fit(Xl, yl)
    assert base.predict(Xt).shape == yt.shape
