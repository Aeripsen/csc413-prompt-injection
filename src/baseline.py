"""Baseline: TF-IDF features + logistic regression, trained on SafeGuard only.

Run from the repo root:   python src/baseline.py
Sanity check:             python src/baseline.py --shuffle
                          (random train/val labels, ROC-AUC should fall to about 0.5, saves nothing)

Two versions: "word" counts words and word pairs, "char" counts pieces of 3 to 5 characters.
SafeGuard train fits the features and the model, SafeGuard val picks C and the thresholds,
and the test sets are only scored at the end.
Output: results/baseline.csv, one row per model and test set (columns explained in evaluate.py).
"""
import csv
import os
import sys

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from evaluate import evaluate

SEED = 0
CS = [0.1, 1, 10, 100, 1000]           # smaller C = stronger regularization
FEATURES = {
    "word": dict(analyzer="word", ngram_range=(1, 2)),
    "char": dict(analyzer="char_wb", ngram_range=(3, 5)),
}


def load(name, part=None):
    """Texts and labels of one dataset. part = train/val/test, or None for every row."""
    rows = [r for r in pq.read_table("splits/%s.parquet" % name).to_pylist() if part in (None, r["split"])]
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])


def train(kind, x_train, y_train, x_val, y_val):
    """Fit on train, keep the C with the best PR-AUC on val (a tie keeps the smaller C)."""
    vec = TfidfVectorizer(min_df=2, sublinear_tf=True, **FEATURES[kind])    # min_df=2: skip one-off n-grams
    a_train, a_val = vec.fit_transform(x_train), vec.transform(x_val)       # val is only transformed, not fitted
    best = None
    for c in CS:
        model = LogisticRegression(C=c, max_iter=5000).fit(a_train, y_train)
        score = average_precision_score(y_val, model.decision_function(a_val))
        print("%s  C=%-5g val PR-AUC %.4f" % (kind, c, score))
        if best is None or score > best[0]:
            best = (score, c, model)
    return vec, best[2], best[1]


def test_sets():
    """Every test set: SafeGuard test, the same without near-duplicates of train, and three other datasets whole."""
    x, y = load("safeguard", "test")
    with open("results/near_duplicates_safeguard.csv", encoding="utf-8-sig", newline="") as f:
        near = {r["test_text"] for r in csv.DictReader(f) if float(r["score"]) >= 0.9}    # cosine to a train row
    keep = [i for i, text in enumerate(x) if text not in near]
    assert len(x) - len(keep) == 69, "near-duplicate file does not match the split"
    sets = {"safeguard_test": (x, y), "safeguard_no_near_dup": ([x[i] for i in keep], y[keep])}
    for name in ("deepset", "slabs", "neuralchemy"):
        sets[name] = load(name)
    return sets


def main():
    shuffle = "--shuffle" in sys.argv
    x_train, y_train = load("safeguard", "train")
    x_val, y_val = load("safeguard", "val")
    if shuffle:
        rng = np.random.default_rng(SEED)
        y_train, y_val = rng.permutation(y_train), rng.permutation(y_val)

    rows = []
    for kind in FEATURES:
        vec, model, c = train(kind, x_train, y_train, x_val, y_val)
        s_val = model.decision_function(vec.transform(x_val))               # log-odds, higher = injection
        for name, (x, y) in test_sets().items():
            s = model.decision_function(vec.transform(x))
            result = evaluate(y_val, s_val, y, s, n_boot=0 if shuffle else 1000)
            rows.append({"model": "tfidf_" + kind, "C": c, "n_features": len(vec.vocabulary_), "test_set": name, **result})
            print("%s  %-22s" % (kind, name), "  ".join("%s %.3f" % (k, result[k]) for k in
                  ("precision", "recall", "f1", "fpr", "pr_auc", "roc_auc", "recall_low_fpr", "test_fpr_low")))

    if not shuffle:
        with open("results/baseline.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
