# CSC413 project: prompt injection detection
A

## Setup

```
python -m venv .venv
.venv\Scripts\activate          (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
python src/data.py              (downloads the 5 datasets, cleans them, writes splits/, checks them)
```

The files in `splits/` are committed, so you can just load them:

```
import pandas as pd
sg = pd.read_parquet("splits/safeguard.parquet")       # columns: text, label (1 = injection), split
train = sg[sg.split == "train"]
deepset = pd.read_parquet("splits/deepset.parquet")    # external test set: use every row
```

Main experiment: train/val/test on SafeGuard; deepset, S-Labs and neuralchemy are test sets used whole.
4x4 extension: every dataset has its own train/val/test in the `split` column. SPML also has a `system` column.
`splits/summary.csv` has the row counts, what was removed and the injection rate for each dataset.

## Model

## Data

## Training

## Results

## Ethical considerations

## Authors
