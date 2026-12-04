"""Print subject-level paired statistics from a reproduction JSON."""
import json
import sys
import numpy as np
from scipy import stats

rows = json.load(open(sys.argv[1], encoding="utf-8"))["rows"]
clasp = np.array([r["clasp"] for r in rows])
label = np.array([r["label_only"] for r in rows])
diff = clasp - label
t, p = stats.ttest_rel(clasp, label)
rng = np.random.default_rng(0)
boot = np.array([np.mean(rng.choice(diff, len(diff), replace=True))
                 for _ in range(10000)])
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"n={len(diff)}  CLASP={clasp.mean()*100:.2f}  label={label.mean()*100:.2f}")
print(f"difference={diff.mean()*100:+.2f}  95% CI=[{lo*100:+.2f},{hi*100:+.2f}]  "
      f"p={p:.3g}  positive={np.mean(diff>0):.0%}")
