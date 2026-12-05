"""Where do the two validation thresholds land for each saved model, and what does a fixed threshold of 0 give?

Run from the repo root:   python src/threshold_check.py
Output: results/threshold_check.csv, one row per model file, seed and test set.

Why: evaluate.py picks the best-F1 threshold on SafeGuard val and takes the lowest score that reaches that F1.
When validation is almost perfectly separated (DeBERTa), many thresholds give the same F1, and the lowest one
sits on the weakest attack the model still catches, so it moves a lot from seed to seed. A fixed threshold of 0
(logit of injection above logit of benign) does not depend on validation, so it shows how much that choice matters.
Columns:
  best_f1_thr, low_fpr_thr   the two thresholds from evaluate.pick_thresholds, on this file's own val rows
  val_benign_flagged         benign val rows the low FPR threshold flags (of val_benign)
  f1_val_thr, f1_zero_thr    F1 on the test set at the best-F1 threshold and at 0
  recall_val_thr, recall_zero_thr, fpr_val_thr, fpr_zero_thr   the same for recall and FPR
"""
import csv
import glob
import os

import numpy as np

from evaluate import metrics, pick_thresholds
from score_predictions import index_sets, model_and_seed, read_predictions


def main():
    val, sets, labels = index_sets()
    rows = []
    for path in sorted(glob.glob(os.path.join("results", "predictions", "*_seed*.csv"))):
        model, seed = model_and_seed(path)
        scores = read_predictions(path, labels)
        name, idx = val
        y_val = np.array([labels[name][i] for i in idx])
        s_val = np.array([scores[name][i] for i in idx])
        best, low = pick_thresholds(y_val, s_val)
        benign_val = s_val[y_val == 0]
        for test_set, (d, ids) in sets.items():
            y = np.array([labels[d][i] for i in ids])
            s = np.array([scores[d][i] for i in ids])
            at_val = metrics(y, s, best, low)
            at_zero = metrics(y, s, 0.0, low)
            rows.append({
                "model": model, "seed": seed, "test_set": test_set,
                "best_f1_thr": round(float(best), 4), "low_fpr_thr": round(float(low), 4),
                "val_benign": len(benign_val), "val_benign_flagged": int((benign_val >= low).sum()),
                "f1_val_thr": round(float(at_val["f1"]), 6), "f1_zero_thr": round(float(at_zero["f1"]), 6),
                "recall_val_thr": round(float(at_val["recall"]), 6), "recall_zero_thr": round(float(at_zero["recall"]), 6),
                "fpr_val_thr": round(float(at_val["fpr"]), 6), "fpr_zero_thr": round(float(at_zero["fpr"]), 6),
            })
    with open("results/threshold_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("wrote results/threshold_check.csv,", len(rows), "rows")


if __name__ == "__main__":
    main()
