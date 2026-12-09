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

### Model, Training Curve, and Tuning (DeBERTa-v3-base)

#### Pipeline Diagram

```text
+-------------------------------------------------------+
| Raw User Prompt (X)                                   |
| User message without system instructions              |
+-------------------------------------------------------+
                            |
                            v
+-------------------------------------------------------+
| SentencePiece Tokenizer                               |
| max_length = 256, case preserved, [CLS] prefix        |
+-------------------------------------------------------+
                            |
                            v
+-------------------------------------------------------+
| DeBERTa-v3-base Encoder                               |
| 12 layers, hidden size = 768, disentangled attention  |
+-------------------------------------------------------+
                            |
                            v
+-------------------------------------------------------+
| [CLS] Representation -> Classification Head           |
| 2 logits: benign (0), injection (1)                   |
+-------------------------------------------------------+
                            |
                            v
+-------------------------------------------------------+
| Logit Margin Score                                    |
| s(X) = logit_injection - logit_benign                 |
+-------------------------------------------------------+
                            |
                            v
+-------------------------------------------------------+
| SafeGuard Validation Threshold                        |
| Best-F1 threshold or 1% benign val FPR threshold      |
+-------------------------------------------------------+
                            |
                            v
+-------------------------------------------------------+
| Predicted Label (0 = benign, 1 = injection)           |
+-------------------------------------------------------+
```

Training curve (training loss by step and validation loss by epoch, seeds 0, 1 and 2), from Vijay: [results/figures/training_curve_deberta.pdf](results/figures/training_curve_deberta.pdf)

## Data

## Training

## Results

## Ethical considerations

## Authors
