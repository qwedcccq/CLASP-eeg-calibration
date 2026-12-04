# CLASP

**Common–class-differential calibration for two-class EEG decoders.**

CLASP calibrates a two-class EEG decoder when the target session is shifted
relative to the source session. It separates the change of the class means
into a **common component** and a **class-differential component**:

```
Delta_k = mu_target,k - mu_source,k
c       = mean_k Delta_k                 # common component
s_k     = Delta_k - c,  sum_k s_k = 0    # class-differential component
Delta_k = c + s_k
```

The common component is estimated from unlabeled target data under equal class
weights. The class-differential component is estimated from a small, recent
labeled block. A hierarchical weight interpolates between the source-anchored
estimate and the target label-only estimate. An unsupervised PCA subspace and
a source/target covariance mixture are selected by cross-validation **inside
the labeled block**. Test labels are never used for fitting or model selection.

---

## Applicability conditions (read first)

CLASP is appropriate only when all of the following hold:

1. **Exactly two classes, labels 0 and 1.** The public implementation is for
   K = 2. Multi-class data require a contrast-family extension that is not
   included here.
2. **A labeled source session and a target session.** Source labels are used to
   estimate the source class means and covariance.
3. **An unlabeled target pool.** The target pool is used for the common
   component and for the unsupervised PCA projection. It must not contain test
   labels.
4. **A small recent labeled block immediately before the test block.**
   The reported protocol uses 10 labels per class. Older labels are not used;
   the method is sensitive to label recency.
5. **Equal class weights.** The common component is identifiable without labels
   only under equal class weights (or known priors with reweighting). The
   current code does not implement prior reweighting; class imbalance biases
   the common component.
6. **A target class signal above chance.**
7. **Sustained task-state drift:** n-back or cognitive-workload EEG with
   19–63 channels and 4-band log-power features.

---

## Data requirements

- Raw EEG or precomputed trial-level features.
- Event markers for the two classes.
- A source session with class labels.
- A target session with:
  - an unlabeled pool of trials,
  - a recent labeled block (10 trials/class in the reported protocol),
  - a test block collected after the labeled block.
- Enough trials per class to estimate the class means; the reported protocol
  uses 96–100 trials per class in the target session.

The included feature pipeline uses log power in four bands (4–8, 8–13, 13–20,
20–30 Hz) from 0.2–1.2 s after the cue.

---

## Results

Protocol: cross-validation inside the labeled block, 10 labels per class,
full-dimensional label-only baseline.

| Dataset | Subjects | CLASP | label-only | Difference | p | Positive subjects |
|---|---:|---:|---:|---:|---:|---:|
| COG-BCI | 28 | **79.72** | 76.19 | **+3.53** | 5.2e-4 | 79% |
| ds007169 | 18 | 65.28 | 66.39 | −1.11 | 0.71 | 33% |
| ds007169, full mode | 18 | 68.19 | 66.39 | +1.81 | 0.50 | 67% |

---

## Install

```bash
pip install -r requirements.txt
```

Python 3.10+ is recommended.

## Datasets

### COG-BCI

- Source: Zenodo record **7413650**, license **CC BY 4.0**.
- 29 subjects × 3 sessions, 63/64 scalp channels, 500 Hz.
- The complete archive is about 30 GB.

```bash
python -m clasp download --dataset cog --dest data/cogbci
python -m clasp prepare --dataset cog --root data/cogbci --out data/cog_features
```

The reproduction excludes two duplicated recordings:

- `sub-27` repeats `sub-17` in all three sessions;
- `sub-28/ses-S1` repeats `sub-25/ses-S1`.

The clean set is 28 subjects and 164 ordered session pairs. `prepare` keeps all
subjects; `reproduce` applies the exclusions.

### ds007169

- Source: OpenNeuro **ds007169**, version **1.0.5**, license **CC0**.
- 18 included in the analysis (sub-013 and sub-017 were excluded by the data
  provider's quality flag), 19 EEG channels, 250 Hz, 1–4-back auditory n-back.
- Only the EEG and event files are downloaded; the pupil and ECG files are not.

```bash
python -m clasp download --dataset ds007169 --dest data/ds007169
python -m clasp prepare --dataset ds007169 --root data/ds007169 --out data/ds007169_features
```

The reproduction uses 1-back vs 4-back, source = tutorial block, target = main
block. The dataset has one session per subject, so this is a within-session
test, not a cross-day test.

---

## Reproduce the reported results

```bash
python -m clasp.reproduce --dataset cog \
    --features data/cog_features --out results/cog.json

python -m clasp.reproduce --dataset ds007169 \
    --features data/ds007169_features --out results/ds007169.json
```

Expected output (subject-level means):

```
COG-BCI: CLASP 79.72 vs label-only 76.19; difference +3.53 (79% subjects positive)
ds007169: CLASP 65.28 vs label-only 66.39; difference -1.11 (33% subjects positive)
ds007169 (full mode): CLASP 68.19 vs label-only 66.39; difference +1.81 (67% subjects positive)
```

Small differences may occur because the cross-validation splits are randomized.
Pairwise subject-level statistics:

```bash
python tests/stability.py results/cog.json
python tests/stability.py results/ds007169.json
```

---

## Code map

```
clasp/
  model.py          CLASP, label-only baseline, common-only baseline
  features.py       log band-power features
  data_cog.py       COG-BCI download and preparation
  data_ds007169.py  ds007169 download and preparation
  reproduce.py      subject-level reproduction for the two datasets
  cli.py            download / prepare command line
tests/
  test_smoke.py     synthetic-data smoke test
  stability.py      subject-level paired statistics
```

Minimal API:

```python
from clasp import CLASP, LabelOnly

model = CLASP(random_state=0).fit(
    X_source, y_source,        # labeled source session
    X_pool,                    # unlabeled target pool
    X_labeled, y_labeled,      # recent labeled target block
)
pred = model.predict(X_test)

base = LabelOnly().fit(X_labeled, y_labeled)
pred_base = base.predict(X_test)
```

`CLASP` exposes `d_`, `alpha_`, `weight_`, and `cv_score_` after fitting.

---

## Method summary

For two classes, the class-mean displacement is decomposed as
`Delta_k = c + s_k`. The source-anchored estimate is `mu_source,k + c`; the
target label-only estimate is the labeled-block class mean `mu_label,k`.
CLASP uses the hierarchical posterior mean

```
mu_k = (1 - w) (mu_source,k + c) + w mu_label,k
w    = (tau^2 + sigma_c^2) / (tau^2 + sigma_c^2 + sigma_l^2)
```

where `sigma_c^2 = 1/(2 n_source) + 1/n_pool`, `sigma_l^2 = 1/n_label`, and
`tau^2` is the whitened total-anchor discrepancy estimated from the labeled
block. `w -> 0` gives the common-only limit; `w = 1` gives label-only.

The PCA dimension `d` and the covariance mixture weight `alpha` are selected by
repeated stratified half-splits inside the labeled block. The final covariance
is `(1 - alpha) Sigma_label + alpha Sigma_source`. Test labels are not used in
any of these steps.

---

## Citation

If you use this code, please cite:

> **Common–class-differential calibration for label-efficient EEG decoding.**

The code is released under the MIT license. The datasets retain their original
licenses: COG-BCI is CC BY 4.0; ds007169 is CC0.
