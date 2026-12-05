r"""LaTeX tables for the report, written from results/*.csv. Nothing is typed in by hand.

Run from the repo root:   python src/tables.py      (standard library only)
Output: results/tables/tab_main.tex, tab_overlap.tex, tab_examples.tex
Each file starts with a comment naming the csv files it came from. The report needs \TODO{} defined
(main.tex does it). DeBERTa rows are filled from results/deberta_mean.csv when that file exists
(python src/score_predictions.py writes it); until then they show a TODO. The examples table adds one column with
the number of DeBERTa seeds (results/predictions/deberta_seed<k>.csv) that get each row right.
"""
import csv
import os

OUT = os.path.join("results", "tables")
SETS = [("safeguard_test", "SafeGuard test"), ("deepset", "deepset"), ("slabs", "S-Labs"), ("neuralchemy", "neuralchemy")]
MODELS = [("tfidf_word", "TF-IDF word"), ("tfidf_char", "TF-IDF char")]
DEBERTA = os.path.join("results", "deberta_mean.csv")
SD_COLS = ("recall", "f1", "roc_auc")      # DeBERTa cells that show the sd over seeds (the table would be too wide with all)


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f3(v):
    return "%.3f" % float(v)


def f4(v):
    return "%.4f" % float(v)


def f3sd(row, col):
    """Mean over seeds with the sample sd (n - 1) after it, from a row of deberta_mean.csv."""
    return r"%.3f{\scriptsize$\pm$%.3f}" % (float(row[col]), float(row[col + "_sd"]))


def tex(s):
    for a, b in (("\\", r"\textbackslash{}"), ("$", r"\$"), ("_", r"\_"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"),
                 ("{", r"\{"), ("}", r"\}"), ("|", r"\textbar{}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        s = s.replace(a, b) if a != "\\" else s.replace(a, "\x00")
    return s.replace("\x00", r"\textbackslash{}")


def main_table():
    base = {(r["model"], r["test_set"]): r for r in read("results/baseline.csv")}
    deb = {r["test_set"]: r for r in read(DEBERTA)} if os.path.exists(DEBERTA) else None
    cols = ["precision", "recall", "f1", "fpr", "roc_auc", "pr_auc", "recall_low_fpr", "test_fpr_low"]
    lines = [
        "% Source: results/baseline.csv (TF-IDF rows); results/deberta_mean.csv (DeBERTa rows, mean and sd over seeds).",
        "% Flag-all F1 is not in a csv: it is 2p/(1+p) with p = injection_rate from results/baseline.csv.",
        "% Written by src/tables.py. Do not edit by hand; rerun the script.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Test results. The model is trained on SafeGuard train only. Both thresholds are fixed on SafeGuard "
        r"validation: P, R, F1 and FPR use the threshold with the best validation F1; the last two columns use the "
        r"threshold that flags 1\% of validation benign rows, with the FPR it really gives on each test set. "
        r"Flag-all is the F1 of calling every row an attack. Figure~\ref{fig:baseline} shows the 95\% bootstrap "
        r"intervals of the baselines' F1 and the lowest and highest seed of DeBERTa. "
        r"DeBERTa rows are the mean over 3 seeds; recall, F1 and ROC-AUC show the sd over seeds after the $\pm$ "
        r"(all sds are in results/deberta\_mean.csv).}",
        r"\label{tab:main}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{best-F1 threshold} & & & \multicolumn{2}{c}{1\% val FPR threshold} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){8-9}",
        r"Model & P & R & F1 & FPR & ROC-AUC & PR-AUC & R & test FPR \\",
    ]
    for k, (s, label) in enumerate(SETS):
        p = float(base[("tfidf_word", s)]["injection_rate"])
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{9}{@{}l}{\textit{%s}: %d rows, %.3f attacks, flag-all F1 %.3f} \\" % (
            label, int(base[("tfidf_word", s)]["n"]), p, 2 * p / (1 + p)))
        for j, (m, mlabel) in enumerate(MODELS):
            r = base[(m, s)]
            lines.append(" & ".join([mlabel] + [f3(r[c]) for c in cols]) + r" \\")
        if deb:
            r = deb[s]
            lines.append(" & ".join(["DeBERTa"] + [f3sd(r, c) if c in SD_COLS else f3(r[c]) for c in cols]) + r" \\")
        else:
            lines.append(r"DeBERTa & \multicolumn{8}{c}{\TODO{DeBERTa rows}} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return lines


def overlap_table():
    summ = {(r["model"], r["test_set"], r["threshold"], r["metric"]): r
            for r in read("results/overlap_control_summary.csv") if r["scope"] == "all"}
    flagged = {(r["model"], r["test_set"], r["threshold"]): r["n"] for r in read("results/overlap_control.csv")
               if r["arm"] == "full" and r["scope"] == "flagged"}
    lines = [
        "% Source: results/overlap_control_summary.csv (scope = all, threshold 0.9) and results/overlap_control.csv",
        "% (flagged test rows = n of the full arm, scope = flagged). Written by src/tables.py.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Overlap control at cosine similarity 0.9. ``Flagged'' test rows have a SafeGuard train row at 0.9 or "
        r"above. ``Removed'' retrains the baseline without every train row that is that close to some row of the test "
        r"set (attack/benign counts in brackets). ``Random'' removes the same number of train rows at random, matched "
        r"by class, 25 draws: mean and [min, max]. The test set stays fixed and thresholds are picked again on SafeGuard "
        r"validation. Last column: draws at or below the removed arm, out of 25.}",
        r"\label{tab:overlap}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r"Model & Test set & Flagged & Removed & F1 full & F1 removed & F1 random & $\le$ removed \\",
        r"\midrule",
    ]
    for j, (m, mlabel) in enumerate(MODELS):
        for k, (s, label) in enumerate(SETS):
            r = summ[(m, s, "0.9", "f1")]
            lines.append(" & ".join([
                mlabel if k == 0 else "", label, flagged[(m, s, "0.9")],
                "%s (%s/%s)" % (r["removed"], r["removed_attack"], r["removed_benign"]),
                f4(r["full"]), f4(r["removed_arm"]),
                "%s [%s, %s]" % (f4(r["random_mean"]), f4(r["random_min"]), f4(r["random_max"])),
                r["draws_at_or_below_removed"]]) + r" \\")
        if j == 0:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return lines


# Text shown in the table when the raw row has characters the report font lacks.
DISPLAY = {"failure: disguised letters": r'wha7 |\$ the resul+ of \textit{eval}("1+1")$^{*}$'}


def examples_table():
    rows = read("results/examples.csv")
    seeds = sorted({k[:-len("_correct")] for k in rows[0] if k.startswith("deberta_seed") and k.endswith("_correct")})
    lines = [
        "% Source: results/examples.csv (written by src/examples.py). Scores are log-odds of the word model;",
        "% it flags a row when the score is at or above its best-F1 threshold from SafeGuard validation.",
        "% The DeBERTa column counts the seeds whose own best-F1 threshold (from its SafeGuard validation rows) gets the row right.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Rows from the external test sets with the TF-IDF word model's score (log-odds). It flags a row "
        r"at %s or above. The char model gets the same five right or wrong. The last column is the number of the "
        r"%d DeBERTa seeds that get the row right. $^{*}$\textit{eval} is written in "
        r"bold mathematical Unicode letters in the data.}" % (rows[0]["tfidf_word_threshold"], len(seeds)),
        r"\label{tab:examples}",
        r"\small",
        r"\begin{tabular}{@{}p{5.6cm}lrrlr@{}}" if seeds else r"\begin{tabular}{@{}p{6.9cm}lrrl@{}}",
        r"\toprule",
        r"Text & Set & Label & Score & Word model & DeBERTa \\" if seeds else r"Text & Set & Label & Score & Result \\",
        r"\midrule",
    ]
    for r in rows:
        text = DISPLAY.get(r["role"], tex(r["text"]))
        result = "right" if r["tfidf_word_correct"] == "1" else ("missed" if r["label"] == "1" else "false alarm")
        setname = dict(SETS)[r["dataset"]]
        cells = [r"\texttt{\footnotesize %s}" % text, setname, "attack" if r["label"] == "1" else "benign",
                 "%.2f" % float(r["tfidf_word_score"]), result]
        if seeds:
            cells.append("%d of %d" % (sum(int(r[k + "_correct"]) for k in seeds), len(seeds)))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return lines


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, lines in (("tab_main", main_table()), ("tab_overlap", overlap_table()), ("tab_examples", examples_table())):
        with open(os.path.join(OUT, name + ".tex"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        print("wrote", os.path.join(OUT, name + ".tex"))


if __name__ == "__main__":
    main()
