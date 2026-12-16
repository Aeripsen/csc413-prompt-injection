"""Load, clean and split every dataset once, so all models use the same rows.

Run from the repo root:   python src/data.py

Output: one file per dataset in splits/ (columns: text, label, split; SPML also has system),
plus splits/summary.csv. Label 1 = injection, 0 = benign.

How to use the files:
  main experiment  train/val/test on safeguard.parquet (split column), test on deepset, slabs and
                   neuralchemy whole (every row)
  4x4 extension    every dataset has its own train/val/test in the split column
  SPML             its own train/val/test, with the system prompt in a separate column
"""
import csv
import json
import os
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

SEED = 0
RAW = os.path.join("data", "raw")      # downloads, not in git
OUT = "splits"                         # cleaned splits, generated locally

# our name -> (Hugging Face dataset, config, text column, label column)
DATASETS = {
    "safeguard": ("xTRam1/safe-guard-prompt-injection", None, "text", "label"),
    "deepset": ("deepset/prompt-injections", None, "text", "label"),
    "slabs": ("S-Labs/prompt-injection-dataset", None, "text", "label"),
    "neuralchemy": ("neuralchemy/Prompt-injection-dataset", "core", "text", "label"),
    "spml": ("reshabhs/SPML_Chatbot_Prompt_Injection", None, "User Prompt", "Prompt injection"),
}


def download(name, config):
    """Every row of a Hugging Face dataset, read from the parquet files the Hub serves."""
    os.makedirs(RAW, exist_ok=True)
    url = "https://datasets-server.huggingface.co/parquet?dataset=" + name
    files = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8"})))
    tables = []
    for f in files["parquet_files"]:
        if config and f["config"] != config:
            continue
        path = os.path.join(RAW, "%s__%s__%s.parquet" % (name.replace("/", "__"), f["config"], f["split"]))
        if not os.path.exists(path):
            req = urllib.request.Request(f["url"], headers={"User-Agent": "curl/8"})
            with open(path, "wb") as out:
                out.write(urllib.request.urlopen(req, timeout=300).read())
        tables.append(pq.read_table(path))
    return pa.concat_tables(tables, promote_options="default").to_pylist()


def clean(rows, text_col, label_col):
    """Keep rows with real text and a 0/1 label. Drop exact copies (same text, character for character).
    If the same text appears with both labels, drop every copy, since we can't tell which label is right."""
    count = {"raw": len(rows), "empty_or_bad_label": 0, "duplicates": 0, "label_conflicts": 0}
    groups = {}
    for r in rows:
        text, label = r.get(text_col), r.get(label_col)
        if not isinstance(text, str) or not text.strip() or label not in (0, 1):
            count["empty_or_bad_label"] += 1
            continue
        key = (r.get("System Prompt"), text)         # SPML: a copy needs the same system prompt too
        groups.setdefault(key, []).append(r)
    kept = []
    for copies in groups.values():
        if len({c[label_col] for c in copies}) > 1:
            count["label_conflicts"] += len(copies)
        else:
            kept.append(copies[0])
            count["duplicates"] += len(copies) - 1
    return kept, count


def split(labels):
    """80/10/10, stratified (same share of injections in each part), fixed seed."""
    idx = list(range(len(labels)))
    train, rest = train_test_split(idx, test_size=0.2, stratify=labels, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=[labels[i] for i in rest], random_state=SEED)
    part = {}
    for name, ids in (("train", train), ("val", val), ("test", test)):
        for i in ids:
            part[i] = name
    return [part[i] for i in idx]


def main():
    os.makedirs(OUT, exist_ok=True)
    summary = []
    for name, (hf_id, config, text_col, label_col) in DATASETS.items():
        rows, count = clean(download(hf_id, config), text_col, label_col)
        labels = [r[label_col] for r in rows]
        parts = split(labels)
        table = {"text": [r[text_col] for r in rows], "label": labels, "split": parts}
        if name == "spml":
            table["system"] = [r["System Prompt"] or "" for r in rows]
        pq.write_table(pa.table(table), os.path.join(OUT, name + ".parquet"), compression="zstd")

        # check: no text in two parts, labels only 0/1
        seen = {}
        for key, p in zip(zip(table.get("system", [None] * len(rows)), table["text"]), parts):
            assert seen.setdefault(key, p) == p, "%s: same text in two splits" % name
        assert set(labels) <= {0, 1}

        sizes = {p: parts.count(p) for p in ("train", "val", "test")}
        summary.append({"dataset": name, **count, "clean": len(rows), **sizes,
                        "injection_rate": round(sum(labels) / len(labels), 3)})
        print("%-12s raw %6d -> clean %6d (duplicates %d, label conflicts %d, empty/bad %d) | train %d, val %d, test %d | injections %.1f%%"
              % (name, count["raw"], len(rows), count["duplicates"], count["label_conflicts"], count["empty_or_bad_label"],
                 sizes["train"], sizes["val"], sizes["test"], 100 * sum(labels) / len(labels)))

    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)


if __name__ == "__main__":
    main()
