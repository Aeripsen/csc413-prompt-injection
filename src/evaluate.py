"""One evaluation function for every model, so all our numbers are computed the same way.

How to use it from another script in src/:
    from evaluate import evaluate
    row = evaluate(val_labels, val_scores, test_labels, test_scores)

Labels are 0/1 (1 = injection). Scores are one number per row, higher = more likely an injection.
Use the log-odds (for DeBERTa: injection logit minus benign logit), not the probability. Probabilities can
round to exactly 1.0 for many rows, and then the low FPR threshold can't tell those rows apart.

Both thresholds are picked on the validation scores (SafeGuard val), never on the test scores:
  best F1    the threshold with the highest F1 on validation. Used for precision, recall, F1, FPR.
  low FPR    the threshold that flags at most 1% of the validation benign rows. Used for recall_low_fpr.
             test_fpr_low is the FPR we really get on the test set with it, which can be far from 1%.
"""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

SEED = 0
TARGET_FPR = 0.01      # the proposal says "low" without a number, we use 1%


def pick_thresholds(y_val, s_val, target_fpr=TARGET_FPR):
    """Validation labels and scores in, (best F1 threshold, low FPR threshold) out."""
    precision, recall, cuts = precision_recall_curve(y_val, s_val)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best_f1 = cuts[np.argmax(f1[:-1])]                    # the last point of the curve has no threshold

    benign = np.sort(s_val[y_val == 0])[::-1]             # benign scores, highest first
    allowed = int(target_fpr * len(benign))               # how many false positives we accept
    low_fpr = np.nextafter(benign[allowed], np.inf)       # just above the first one we don't accept
    return best_f1, low_fpr


def metrics(y, s, best_f1, low_fpr):
    """All metrics for one test set, with thresholds that are already fixed."""
    attack, benign = y == 1, y == 0
    flagged = s >= best_f1
    tp, fp, fn = (flagged & attack).sum(), (flagged & benign).sum(), (~flagged & attack).sum()
    return {
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "fpr": fp / max(benign.sum(), 1),
        "pr_auc": average_precision_score(y, s),
        "roc_auc": roc_auc_score(y, s),
        "recall_low_fpr": (s[attack] >= low_fpr).mean(),
        "test_fpr_low": (s[benign] >= low_fpr).mean(),
    }


def evaluate(y_val, s_val, y_test, s_test, target_fpr=TARGET_FPR, n_boot=0):
    """Validation and test labels + scores in, one dict of metrics out.
    n_boot > 0 adds 95% bootstrap intervals (_lo, _hi): redraw the test rows with replacement n_boot times,
    recompute, and take the middle 95%. The model and the thresholds stay fixed."""
    y_val, y = np.asarray(y_val), np.asarray(y_test)
    s_val, s = np.asarray(s_val, dtype=float), np.asarray(s_test, dtype=float)
    cuts = pick_thresholds(y_val, s_val, target_fpr)
    out = {"n": len(y), "injection_rate": y.mean(), **metrics(y, s, *cuts)}
    if n_boot:
        rng = np.random.default_rng(SEED)
        draws = []
        for _ in range(n_boot):
            i = rng.integers(0, len(y), len(y))
            draws.append(metrics(y[i], s[i], *cuts))
        for name in ("f1", "pr_auc", "recall_low_fpr"):
            out[name + "_lo"], out[name + "_hi"] = np.percentile([d[name] for d in draws], [2.5, 97.5])
    return {k: v if k == "n" else round(float(v), 6) for k, v in out.items()}
