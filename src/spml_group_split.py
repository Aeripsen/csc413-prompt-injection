"""SPML split by system prompt: every row of one chatbot goes to one split.

Run from the repo root:   python src/spml_group_split.py     (seconds, reads splits/spml.parquet, no download)
Output: splits/spml_by_system.parquet (columns: text, system, label, split) and one printed summary.

Why: in the row-level split from data.py every system prompt in SPML test also appears in train (731 of 731),
so a dual-stream model could learn each chatbot's rules from train. Here the test asks about chatbots the model
has never seen. Groups are shuffled with seed 0 and cut at 80/10/10 of the groups; the row shares come out
close to that but not exact, and the injection rate is not forced to match.
splits/spml.parquet is not changed.
"""
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SEED = 0


def main():
    rows = pq.read_table("splits/spml.parquet").to_pylist()
    systems = sorted({r["system"] for r in rows})
    order = np.random.default_rng(SEED).permutation(len(systems))
    n_train, n_val = int(0.8 * len(systems)), int(0.1 * len(systems))
    part = {}
    for k, j in enumerate(order):
        part[systems[j]] = "train" if k < n_train else "val" if k < n_train + n_val else "test"
    split = [part[r["system"]] for r in rows]
    pq.write_table(pa.table({"text": [r["text"] for r in rows], "system": [r["system"] for r in rows],
                             "label": [r["label"] for r in rows], "split": split}),
                   "splits/spml_by_system.parquet", compression="zstd")

    for p in ("train", "val", "test"):
        idx = [i for i, s in enumerate(split) if s == p]
        print("%-5s system prompts %4d | rows %5d | injections %.3f" % (
            p, sum(v == p for v in part.values()), len(idx), np.mean([rows[i]["label"] for i in idx])))
    seen = {(r["system"]) for r, s in zip(rows, split) if s == "train"}
    assert not any(r["system"] in seen for r, s in zip(rows, split) if s == "test"), "a test chatbot is in train"
    train_users = {r["text"] for r, s in zip(rows, split) if s == "train"}
    shared = sum(r["text"] in train_users for r, s in zip(rows, split) if s == "test")
    print("system prompts shared between train and test: 0 | test user texts also in train: %d" % shared)


if __name__ == "__main__":
    main()
