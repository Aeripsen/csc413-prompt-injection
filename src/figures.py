"""Figures for the report. Every number is read from results/*.csv, nothing is typed in.

Run from the repo root:   python src/figures.py       (needs matplotlib, numpy; no scikit-learn)
Output: results/figures/*.pdf and *.png
  fig_baseline    (a) F1 and FPR per test set, both baselines (95% bootstrap intervals) and DeBERTa (mean over seeds,
                  with the lowest and highest seed as the interval; drawn only when results/deberta.csv exists)
  fig_overlap     (b) overlap control: training without the near-duplicate rows against random removal
Both are drawn to fit a 5.5 inch wide NeurIPS text block and read in black and white.
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join("results", "figures")
SETS = ["safeguard_test", "deepset", "slabs", "neuralchemy"]
LABELS = {"safeguard_test": "SafeGuard test", "deepset": "deepset", "slabs": "S-Labs", "neuralchemy": "neuralchemy"}
MODELS = {"tfidf_word": ("word", "o", "black"), "tfidf_char": ("char", "s", "white")}
plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, name + "." + ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def baseline_figure():
    rows = {(r["model"], r["test_set"]): r for r in read("results/baseline.csv")}
    models = dict(MODELS)
    seeds = read("results/deberta.csv") if os.path.exists("results/deberta.csv") else []
    if seeds:
        models["deberta"] = ("DeBERTa", "^", "0.6")
        mean = {r["test_set"]: r for r in read("results/deberta_mean.csv")}
        for s_ in SETS:
            per_seed = [r for r in seeds if r["test_set"] == s_]
            rows[("deberta", s_)] = {"f1": mean[s_]["f1"], "fpr": mean[s_]["fpr"],
                                     "f1_lo": min(float(r["f1"]) for r in per_seed),
                                     "f1_hi": max(float(r["f1"]) for r in per_seed)}
    fig, (ax_f1, ax_fpr) = plt.subplots(1, 2, figsize=(5.5, 2.3), gridspec_kw={"wspace": 0.28})
    x = np.arange(len(SETS))
    n = len(models)
    for k, (model, (label, marker, face)) in enumerate(models.items()):
        dx = (k - (n - 1) / 2) * 0.24
        f1 = np.array([float(rows[(model, s)]["f1"]) for s in SETS])
        lo = np.array([float(rows[(model, s)]["f1_lo"]) for s in SETS])
        hi = np.array([float(rows[(model, s)]["f1_hi"]) for s in SETS])
        ax_f1.errorbar(x + dx, f1, yerr=[f1 - lo, hi - f1], fmt=marker, mfc=face, mec="black", color="black", ms=4.5,
                       lw=0.8, capsize=2, label=label if model == "deberta" else "TF-IDF " + label)
        ax_fpr.plot(x + dx, [float(rows[(model, s)]["fpr"]) for s in SETS], marker, mfc=face, mec="black", ms=4.5, ls="none")
    p = np.array([float(rows[("tfidf_word", s)]["injection_rate"]) for s in SETS])    # same test rows for every model
    ax_f1.plot(x, 2 * p / (1 + p), "_", color="black", ms=16, mew=1.2, label="flag everything")
    ax_f1.set_ylim(0, 1.3)
    ax_f1.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_f1.legend(frameon=False, loc="upper center", ncol=2, fontsize=6.5, handletextpad=0.3, columnspacing=0.8,
                 borderaxespad=0.1)
    ax_fpr.set_ylim(-0.002, None)
    for ax in (ax_f1, ax_fpr):
        ax.set_xticks(x)
        ax.set_xticklabels([LABELS[s] for s in SETS], rotation=25, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, len(SETS) - 0.4)
    ax_f1.set_title("F1, with interval", loc="left", fontsize=7.5)
    ax_fpr.set_title("False positive rate", loc="left", fontsize=7.5)
    save(fig, "fig_baseline")


def overlap_figure():
    """Change in F1 against the full-train model, for the overlap-removed arm and every random draw."""
    rows = read("results/overlap_control.csv")
    pick = lambda **kw: [r for r in rows if r["scope"] == "all" and all(r[k] == str(v) for k, v in kw.items())]
    fig, axes = plt.subplots(2, 4, figsize=(5.5, 3.5), sharey="col", gridspec_kw={"wspace": 0.7, "hspace": 0.5, "left": 0.1, "right": 0.99, "top": 0.93, "bottom": 0.2})
    for i, model in enumerate(MODELS):
        for j, s in enumerate(SETS):
            ax = axes[i, j]
            ticks = []
            for k, thr in enumerate(("0.9", "0.8")):
                full = float(pick(model=model, test_set=s, threshold=thr, arm="full")[0]["f1"])
                rem = pick(model=model, test_set=s, threshold=thr, arm="removed")[0]
                draws = pick(model=model, test_set=s, threshold=thr, arm="random")
                dx = [(int(r["draw"]) / (len(draws) - 1) - 0.5) * 0.5 for r in draws]       # spread by draw number, no random jitter
                ax.plot([k + d for d in dx], [float(r["f1"]) - full for r in draws], "o", mfc="white", mec="0.45", ms=2.6, mew=0.5,
                        label="random removal (%d draws)" % len(draws))
                ax.plot([k], [float(rem["f1"]) - full], "D", color="black", ms=4.5, label="overlap rows removed")
                ticks.append("%s\n(%s)" % (thr, rem["removed"]))
            ax.axhline(0, color="black", lw=0.5, ls=(0, (3, 2)))
            ax.set_xticks([0, 1])
            ax.set_xticklabels(ticks, fontsize=6)
            ax.set_xlim(-0.55, 1.55)
            ax.tick_params(labelsize=5.5, length=2)
            if i == 0:
                ax.set_title(LABELS[s], fontsize=7)
            if j == 0:
                ax.set_ylabel("%s: change in F1" % MODELS[model][0], fontsize=6.5)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h[:2], l[:2], loc="lower center", ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.55, 0.075, "similarity threshold (number of training rows removed)", ha="center", fontsize=6.5)
    save(fig, "fig_overlap")


if __name__ == "__main__":
    baseline_figure()
    overlap_figure()
