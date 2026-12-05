"""Overlap control: does removing near-duplicate training rows change the baseline, compared with removing random rows?

Run from the repo root:   python src/overlap_control.py
Output: results/overlap_control.csv (one row per training, test set, threshold and scope)
        results/overlap_control_summary.csv (removed arm against the random draws)

What it does, per test set (SafeGuard test, deepset, S-Labs, neuralchemy) and per threshold (0.9, then 0.8):
  1. Near-duplicates: char 3 to 5 gram TF-IDF (the same vectorizer as the "char" baseline, fitted on SafeGuard
     train) and cosine similarity between every test row and every train row.
     flagged test rows  = rows with a train row at or above the threshold
     overlapping train rows = train rows at or above the threshold to some row of this test set
  2. Three trainings of the same baseline (same C as baseline.py, thresholds from SafeGuard val):
     full train | overlapping train rows removed | the same number removed at random, matched by class (N_DRAWS draws)
  3. Each training is scored on the full, fixed test set, on the flagged rows only, and on the rest.
Random draws never take a train row that is at 0.8 or above to the same test set (see the notes for why).
"""
import contextlib
import csv
import io
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import baseline
from baseline import FEATURES, load, train
from evaluate import SEED, evaluate, pick_thresholds

THRESHOLDS = (0.9, 0.8)
N_DRAWS = 25
WORKERS = 3
NAMES = ("safeguard_test", "deepset", "slabs", "neuralchemy")
KNOWN = {"safeguard_test": {0.9: 69, 0.8: 134}, "deepset": {0.9: 10}, "slabs": {0.9: 3}, "neuralchemy": {0.9: 1}}
METRICS = ["precision", "recall", "f1", "fpr", "pr_auc", "roc_auc", "recall_low_fpr", "test_fpr_low", "acc"]
SUMMARY_METRICS = ["f1", "recall", "fpr", "roc_auc", "acc"]
MIN_ROWS = 30          # smaller groups are scored by hand (evaluate() needs both classes and enough rows)


def test_sets():
    sets = {"safeguard_test": load("safeguard", "test")}
    for name in NAMES[1:]:
        sets[name] = load(name)
    return sets


def neighbours(x_train, tests):
    """Per test set: best cosine of each test row to train, and per threshold which train rows are near a test row."""
    vec = TfidfVectorizer(min_df=2, sublinear_tf=True, **FEATURES["char"])
    a = vec.fit_transform(x_train)
    out = {}
    for name, (x, _) in tests.items():
        b = vec.transform(x)
        best = np.zeros(len(x))
        near = {t: np.zeros(len(x_train), bool) for t in THRESHOLDS}
        for i in range(0, len(x), 500):
            sim = (b[i:i + 500] @ a.T).toarray()
            best[i:i + 500] = sim.max(axis=1)
            for t in THRESHOLDS:
                near[t] |= (sim >= t).any(axis=0)
        out[name] = (best, near)
    return out


_data = {}


def data():
    """Loaded once per process."""
    if not _data:
        _data["train"], _data["val"], _data["tests"] = load("safeguard", "train"), load("safeguard", "val"), test_sets()
    return _data["train"], _data["val"], _data["tests"]


def fit_score(job):
    """Train the baseline on train minus the rows in drop, with a fixed C. Return val scores and test scores."""
    kind, c, drop, names = job
    (x_tr, y_tr), (x_val, y_val), tests = data()
    keep = np.setdiff1d(np.arange(len(x_tr)), drop)
    baseline.CS = [c]                                    # a single C, so train() fits exactly one model
    with contextlib.redirect_stdout(io.StringIO()):
        vec, model, _ = train(kind, [x_tr[i] for i in keep], y_tr[keep], x_val, y_val)
    return model.decision_function(vec.transform(x_val)), {n: model.decision_function(vec.transform(tests[n][0])) for n in names}


def score(y_val, s_val, y, s):
    """Metrics of one group of test rows. Small or one-class groups get the by-hand numbers only."""
    cut, _ = pick_thresholds(y_val, s_val)
    flag, atk = s >= cut, y == 1
    tp, fp, fn = (flag & atk).sum(), (flag & ~atk).sum(), (~flag & atk).sum()
    row = {"n": len(y), "n_attack": int(atk.sum()), "acc": (flag == atk).mean(),
           "recall": tp / (tp + fn) if atk.any() else None,
           "fpr": fp / (~atk).sum() if (~atk).any() else None,
           "f1": 2 * tp / (2 * tp + fp + fn) if atk.any() else None}
    if len(y) >= MIN_ROWS and atk.any() and not atk.all():
        row.update(evaluate(y_val, s_val, y, s))
    return {k: (round(float(v), 6) if v is not None and k not in ("n", "n_attack") else v) for k, v in row.items()}


def scopes(best, thr, y_val, s_val, y, s):
    flagged = best >= thr
    return {"all": score(y_val, s_val, y, s), "flagged": score(y_val, s_val, y[flagged], s[flagged]),
            "rest": score(y_val, s_val, y[~flagged], s[~flagged])}


def main():
    (x_tr, y_tr), (x_val, y_val), tests = data()

    # 1. near-duplicate counts, which must match the audit
    nb = neighbours(x_tr, tests)
    print("test set        rows  flagged test rows at 0.9 / 0.8   train rows near them at 0.9 / 0.8 (attack, benign)")
    for name in NAMES:
        best, near = nb[name]
        t9, t8 = near[0.9], near[0.8]
        print("%-14s %6d  %5d / %-5d                         %4d (%d, %d) / %4d (%d, %d)" % (
            name, len(best), (best >= 0.9).sum(), (best >= 0.8).sum(),
            t9.sum(), (y_tr[t9] == 1).sum(), (y_tr[t9] == 0).sum(), t8.sum(), (y_tr[t8] == 1).sum(), (y_tr[t8] == 0).sum()))
        for t, want in KNOWN[name].items():
            if (best >= t).sum() != want:
                sys.exit("STOP: %s at %s gives %d flagged rows, the audit says %d" % (name, t, (best >= t).sum(), want))
    x_te = tests["safeguard_test"][0]
    with open("results/near_duplicates_safeguard.csv", encoding="utf-8-sig", newline="") as f:
        audit = {r["test_text"] for r in csv.DictReader(f) if float(r["score"]) >= 0.9}
    assert audit == {t for t, b in zip(x_te, nb["safeguard_test"][0]) if b >= 0.9}, "not the same 69 rows as the audit file"
    print("counts match the audit (69 and 134 on SafeGuard test, 10, 3, 1 at 0.9 elsewhere); the 69 rows are the audit's rows\n")

    # 2. C, exactly as baseline.py picks it (full sweep on val), then the full-train arm
    with open("results/baseline.csv", newline="") as f:
        base = {(r["model"], r["test_set"]): r for r in csv.DictReader(f)}
    cs = {}
    for kind in FEATURES:
        _, _, cs[kind] = train(kind, x_tr, y_tr, x_val, y_val)
        assert float(base[("tfidf_" + kind, "safeguard_test")]["C"]) == cs[kind], "C differs from baseline.csv"
    baseline.CS = [0.1, 1, 10, 100, 1000]

    # 3. all jobs, in a fixed order
    jobs, keys = [], []
    for kind in FEATURES:
        jobs.append((kind, cs[kind], (), NAMES))
        keys.append((kind, None, None, "full", ""))
        for name in NAMES:
            best, near = nb[name]
            pool = {1: np.flatnonzero(~near[0.8] & (y_tr == 1)), 0: np.flatnonzero(~near[0.8] & (y_tr == 0))}
            for thr in THRESHOLDS:
                drop = np.flatnonzero(near[thr])
                jobs.append((kind, cs[kind], tuple(drop), (name,)))
                keys.append((kind, name, thr, "removed", ""))
                k1, k0 = int((y_tr[drop] == 1).sum()), int((y_tr[drop] == 0).sum())
                for d in range(N_DRAWS):
                    rng = np.random.default_rng([SEED, d])
                    pick = np.concatenate([rng.choice(pool[1], k1, replace=False), rng.choice(pool[0], k0, replace=False)])
                    jobs.append((kind, cs[kind], tuple(np.sort(pick)), (name,)))
                    keys.append((kind, name, thr, "random", d))
    print("%d trainings, %d workers" % (len(jobs), WORKERS), flush=True)
    with ProcessPoolExecutor(WORKERS) as pool_:
        outs = list(pool_.map(fit_score, jobs, chunksize=4))

    # 4. score and write
    fields = ["model", "C", "test_set", "threshold", "arm", "draw", "removed", "removed_attack", "removed_benign", "scope", "n", "n_attack"]
    rows = []
    for (kind, name, thr, arm, d), (kind_, c, drop, names), (s_val, s_tests) in zip(keys, jobs, outs):
        for nm in names:
            for t in ([thr] if thr else THRESHOLDS):
                y = tests[nm][1]
                dr = np.array(drop, int)
                for scope, m in scopes(nb[nm][0], t, y_val, s_val, y, s_tests[nm]).items():
                    rows.append({"model": "tfidf_" + kind, "C": c, "test_set": nm, "threshold": t, "arm": arm, "draw": d,
                                 "removed": len(dr), "removed_attack": int((y_tr[dr] == 1).sum()), "removed_benign": int((y_tr[dr] == 0).sum()),
                                 "scope": scope, **{k: m.get(k) for k in ("n", "n_attack", *METRICS)}})
    # the removed and random rows of the full arm are repeated per threshold, so sort them into a fixed order
    order = {"full": 0, "removed": 1, "random": 2}
    rows.sort(key=lambda r: (r["model"], NAMES.index(r["test_set"]), -r["threshold"], order[r["arm"]], -1 if r["draw"] == "" else r["draw"], ["all", "flagged", "rest"].index(r["scope"])))

    # check: the full-train arm is the baseline
    for r in rows:
        if r["arm"] == "full" and r["scope"] == "all" and r["threshold"] == 0.9:
            ref = base[(r["model"], r["test_set"])]
            for k in ("n", "precision", "recall", "f1", "fpr", "pr_auc", "roc_auc", "recall_low_fpr", "test_fpr_low"):
                assert abs(float(r[k]) - float(ref[k])) < 1e-6, (r["model"], r["test_set"], k, r[k], ref[k])
    print("full-train rows match results/baseline.csv")

    with open("results/overlap_control.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields + METRICS)
        w.writeheader()
        w.writerows(rows)
    write_summary(rows)


def write_summary(rows):
    """Removed arm against the random draws, one line per model, test set, threshold, scope and metric."""
    out = []
    keys = sorted({(r["model"], NAMES.index(r["test_set"]), -r["threshold"], r["scope"]) for r in rows})
    for model, ti, nthr, scope in keys:
        part = [r for r in rows if r["model"] == model and r["test_set"] == NAMES[ti] and r["threshold"] == -nthr and r["scope"] == scope]
        get = {a: [r for r in part if r["arm"] == a] for a in ("full", "removed", "random")}
        for m in SUMMARY_METRICS:
            rnd = np.array([r[m] for r in get["random"] if r[m] is not None], float)
            if len(rnd) == 0 or get["removed"][0][m] is None:
                continue
            rem, ful = get["removed"][0][m], get["full"][0][m]
            r0 = get["removed"][0]
            out.append({"model": model, "test_set": NAMES[ti], "threshold": -nthr, "scope": scope, "n": r0["n"], "n_attack": r0["n_attack"],
                        "removed": r0["removed"], "removed_attack": r0["removed_attack"], "removed_benign": r0["removed_benign"], "metric": m,
                        "full": ful, "removed_arm": rem, "random_mean": round(rnd.mean(), 6), "random_sd": round(rnd.std(ddof=1), 6),
                        "random_min": round(rnd.min(), 6), "random_max": round(rnd.max(), 6), "n_draws": len(rnd),
                        "draws_at_or_below_removed": int((rnd <= rem + 1e-12).sum()), "draws_at_or_above_removed": int((rnd >= rem - 1e-12).sum()),
                        "removed_minus_full": round(rem - ful, 6), "random_mean_minus_full": round(rnd.mean() - ful, 6)})
    with open("results/overlap_control_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
    print("\nF1 / accuracy: full | removed | random mean (sd, min to max)")
    for r in out:
        if r["metric"] in ("f1", "acc"):
            print("%-10s %-14s %.1f %-8s n=%-5d %-3s removed %3d  full %.4f | removed %.4f | random %.4f (%.4f, %.4f to %.4f)  random <= removed: %d of %d" % (
                r["model"], r["test_set"], r["threshold"], r["scope"], r["n"], r["metric"], r["removed"], r["full"], r["removed_arm"],
                r["random_mean"], r["random_sd"], r["random_min"], r["random_max"], r["draws_at_or_below_removed"], r["n_draws"]))


if __name__ == "__main__":
    main()
