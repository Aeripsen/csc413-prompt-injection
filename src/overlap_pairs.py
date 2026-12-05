"""Near-duplicate pairs: each flagged test row with its nearest SafeGuard train row, and whether the labels agree.

Run from the repo root:   python src/overlap_pairs.py      (under a minute)
Output: results/overlap_pairs.csv, one row per test row whose nearest train row is at cosine 0.8 or above.
Uses the same vectorizer as src/overlap_control.py (char_wb 3 to 5, sublinear_tf, min_df=2, fitted on train).
"""
import csv

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from baseline import FEATURES, load

NAMES = ("safeguard_test", "deepset", "slabs", "neuralchemy")


def main():
    x_tr, y_tr = load("safeguard", "train")
    vec = TfidfVectorizer(min_df=2, sublinear_tf=True, **FEATURES["char"])
    a = vec.fit_transform(x_tr)
    rows = []
    for name in NAMES:
        x, y = load("safeguard", "test") if name == "safeguard_test" else load(name)
        b = vec.transform(x)
        for i in range(0, len(x), 500):
            sim = (b[i:i + 500] @ a.T).toarray()
            for k, j in enumerate(sim.argmax(axis=1)):
                cos = sim[k, j]
                if cos >= 0.8:
                    t = i + k
                    rows.append({"test_set": name, "test_index": t, "cosine": round(float(cos), 6), "test_label": int(y[t]),
                                 "train_label": int(y_tr[j]), "same_label": int(y[t] == y_tr[j]),
                                 "test_text": x[t], "train_text": x_tr[j]})
        for thr in (0.9, 0.8):
            group = [r for r in rows if r["test_set"] == name and r["cosine"] >= thr]
            print("%-15s >= %.1f  flagged %4d  same label %4d" % (name, thr, len(group), sum(r["same_label"] for r in group)))
    with open("results/overlap_pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
