"""Score any model's saved predictions with the same metrics and thresholds as the baseline.

Run from the repo root:
    python src/score_predictions.py                    every file in results/predictions/
    python src/score_predictions.py FILE [FILE ...]     only these files
    python src/score_predictions.py --selftest          check this script against results/baseline.csv

THE FILE FORMAT (one CSV per trained model, e.g. one per DeBERTa seed)
  name     results/predictions/<model>_seed<k>.csv, e.g. deberta_seed0.csv, deberta_seed1.csv
  columns  dataset, row, label, score
    dataset  safeguard, deepset, slabs or neuralchemy
    row      0-based position of the row in splits/<dataset>.parquet (the whole file, all splits)
    label    the 0/1 label from the parquet. Used only as a check that the rows line up.
    score    one number per row, higher = injection. For DeBERTa: injection logit minus benign logit,
             not the softmax probability (probabilities round to 1.0 and break the 1% FPR threshold).
  rows     safeguard: every val AND every test row (val picks the thresholds, so it is required).
           deepset, slabs, neuralchemy: every row.
  Writing it from a notebook, for each dataset name:
      rows = pq.read_table("splits/%s.parquet" % name).to_pylist()
      keep = [i for i, r in enumerate(rows) if name != "safeguard" or r["split"] in ("val", "test")]
      logits = predict([rows[i]["text"] for i in keep])          # shape (len(keep), 2)
      score = logits[:, 1] - logits[:, 0]
      then one line per i in keep: name, i, rows[i]["label"], score

OUTPUT
  results/<model>.csv        one row per seed and test set, the same columns as results/baseline.csv
  results/<model>_mean.csv   one row per test set: mean and sd over the seeds for every metric
Thresholds come from SafeGuard val of the same file, through evaluate() (best F1, and 1% FPR).
The test sets are the same five as the baseline, including SafeGuard test without the 69 near-duplicates.
"""
import csv
import glob
import os
import re
import sys
import tempfile

import numpy as np
import pyarrow.parquet as pq

from evaluate import evaluate

N_BOOT = 1000
EXTERNAL = ("deepset", "slabs", "neuralchemy")
METRICS = ["n", "injection_rate", "precision", "recall", "f1", "fpr", "pr_auc", "roc_auc", "recall_low_fpr",
           "test_fpr_low", "f1_lo", "f1_hi", "pr_auc_lo", "pr_auc_hi", "recall_low_fpr_lo", "recall_low_fpr_hi"]


def parquet_rows(name):
    return pq.read_table("splits/%s.parquet" % name).to_pylist()


def index_sets():
    """Row positions of every evaluation set, in parquet order (the order baseline.py uses)."""
    sg = parquet_rows("safeguard")
    val = [i for i, r in enumerate(sg) if r["split"] == "val"]
    test = [i for i, r in enumerate(sg) if r["split"] == "test"]
    with open("results/near_duplicates_safeguard.csv", encoding="utf-8-sig", newline="") as f:
        near = {r["test_text"] for r in csv.DictReader(f) if float(r["score"]) >= 0.9}
    no_near = [i for i in test if sg[i]["text"] not in near]
    assert len(test) - len(no_near) == 69, "near-duplicate file does not match the split"
    sets = {"safeguard_test": ("safeguard", test), "safeguard_no_near_dup": ("safeguard", no_near)}
    for name in EXTERNAL:
        sets[name] = (name, list(range(len(parquet_rows(name)))))
    labels = {name: [r["label"] for r in parquet_rows(name)] for name in ("safeguard",) + EXTERNAL}
    return ("safeguard", val), sets, labels


def read_predictions(path, labels):
    """{dataset: {row: score}} from one file, after checking labels and coverage."""
    scores = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            name, row = r["dataset"], int(r["row"])
            if name not in labels:
                continue
            if r.get("label", "") != "" and int(float(r["label"])) != labels[name][row]:
                sys.exit("%s: label of %s row %d is %s, the parquet says %d. Rows are out of order."
                         % (path, name, row, r["label"], labels[name][row]))
            scores.setdefault(name, {})[row] = float(r["score"])
    return scores


def score_file(path, val, sets, labels):
    """One prediction file in, one result dict per test set out."""
    scores = read_predictions(path, labels)

    def pick(name, rows):
        missing = [i for i in rows if i not in scores.get(name, {})]
        if missing:
            sys.exit("%s: %d %s rows have no score (first missing row: %d)" % (path, len(missing), name, missing[0]))
        return np.array([labels[name][i] for i in rows]), np.array([scores[name][i] for i in rows])

    y_val, s_val = pick(*val)
    out = {}
    for test_set, (name, rows) in sets.items():
        y, s = pick(name, rows)
        out[test_set] = evaluate(y_val, s_val, y, s, n_boot=N_BOOT)
    return out


def model_and_seed(path):
    m = re.match(r"(.+)_seed(\d+)\.csv$", os.path.basename(path))
    if not m:
        sys.exit("%s: name it <model>_seed<k>.csv" % path)
    return m.group(1), int(m.group(2))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def score_all(paths, out_dir="results"):
    val, sets, labels = index_sets()
    by_model = {}
    for path in sorted(paths):
        model, seed = model_and_seed(path)
        for test_set, result in score_file(path, val, sets, labels).items():
            by_model.setdefault(model, []).append({"model": model, "seed": seed, "test_set": test_set, **result})
        print("scored", path)
    for model, rows in by_model.items():
        write_csv(os.path.join(out_dir, model + ".csv"), rows)
        mean_rows = []
        for test_set in sets:
            group = [r for r in rows if r["test_set"] == test_set]
            row = {"model": model, "test_set": test_set, "n_seeds": len(group)}
            for k in METRICS:
                v = np.array([g[k] for g in group], dtype=float)
                row[k] = round(float(v.mean()), 6)
                row[k + "_sd"] = round(float(v.std(ddof=1)), 6) if len(v) > 1 else 0.0
            mean_rows.append(row)
        write_csv(os.path.join(out_dir, model + "_mean.csv"), mean_rows)
        print("wrote %s.csv (%d seeds) and %s_mean.csv" % (model, len({r['seed'] for r in rows}), model))
    return by_model


def selftest():
    """Write the two baselines' scores in the file format above, score them here, and compare with baseline.csv."""
    import baseline
    x_train, y_train = baseline.load("safeguard", "train")
    x_val, y_val = baseline.load("safeguard", "val")
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for kind in baseline.FEATURES:
            vec, model, c = baseline.train(kind, x_train, y_train, x_val, y_val)
            path = os.path.join(tmp, "tfidf_%s_seed0.csv" % kind)
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["dataset", "row", "label", "score"])
                for name in ("safeguard",) + EXTERNAL:
                    rows = parquet_rows(name)
                    keep = [i for i, r in enumerate(rows) if name != "safeguard" or r["split"] in ("val", "test")]
                    s = model.decision_function(vec.transform([rows[i]["text"] for i in keep]))
                    for i, v in zip(keep, s):
                        w.writerow([name, i, rows[i]["label"], repr(float(v))])
            paths.append(path)
        got = score_all(paths, out_dir=tmp)
    with open("results/baseline.csv", newline="") as f:
        want = {(r["model"], r["test_set"]): r for r in csv.DictReader(f)}
    worst = 0.0
    for model, rows in got.items():
        for r in rows:
            for k in METRICS:
                worst = max(worst, abs(float(r[k]) - float(want[(model, r["test_set"])][k])))
    print("selftest: %d rows compared, largest difference from results/baseline.csv = %.2e" %
          (sum(len(v) for v in got.values()), worst))
    assert worst < 1e-6, "score_predictions.py does not reproduce baseline.csv"
    print("selftest PASSED")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    paths = sys.argv[1:] or glob.glob(os.path.join("results", "predictions", "*_seed*.csv"))
    if not paths:
        sys.exit("no prediction files: put <model>_seed<k>.csv in results/predictions/ (format at the top of this file)")
    score_all(paths)


if __name__ == "__main__":
    main()
