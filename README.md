# CSC413 project: prompt injection detection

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

### Source
We use five public prompt injection datasets from Hugging Face. They are not included in this repository; `python src/data.py` downloads and cleans them.

| Dataset | Hugging Face ID | Used for |
|---|---|---|
| SafeGuard | [xTRam1/safe-guard-prompt-injection](https://huggingface.co/datasets/xTRam1/safe-guard-prompt-injection) | training, validation, in-distribution test |
| deepset | [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections) | external test (all rows) |
| S-Labs | [S-Labs/prompt-injection-dataset](https://huggingface.co/datasets/S-Labs/prompt-injection-dataset) | external test (all rows) |
| neuralchemy | [neuralchemy/Prompt-injection-dataset](https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset) (`core` config) | external test (all rows) |
| SPML | [SPML chatbot prompt injection](https://arxiv.org/abs/2402.11755) | not used in the final experiments |

Each row is one user prompt with a binary label (1 = injection, 0 = benign). SPML also has the chatbot's system prompt.

### Summary statistics

| Dataset | Raw rows | Duplicates removed | Conflicting labels removed | Clean rows | Injection rate | Median length (words) | Mean length (words) |
|---|---|---|---|---|---|---|---|
| SafeGuard | 10,296 | 156 | 5 | 10,135 | 30.3% | 24 | 66 |
| deepset | 662 | 0 | 0 | 662 | 39.7% | 11 | 20 |
| S-Labs | 15,291 | 157 | 2 | 15,132 | 44.8% | 8 | 9 |
| neuralchemy | 6,274 | 0 | 0 | 6,274 | 59.5% | 8 | 20 |
| SPML | 16,012 | 0 | 0 | 16,011 | 78.3% | 55 | 92 |

The external datasets differ from SafeGuard in attack style, label balance and prompt length (SafeGuard prompts are about 3 times longer). Only 5 deepset prompts and 2 S-Labs prompts appear word for word in SafeGuard train, and none from neuralchemy. At cosine similarity 0.9 or above (character 3-5 gram TF-IDF), 69 of the 1,014 SafeGuard test rows have a near-duplicate in SafeGuard train, against 10 deepset, 3 S-Labs and 1 neuralchemy rows.

### Transformations
- Removed rows with empty text or a label other than 0/1 (1 SPML row).
- Removed exact duplicates (same text, character for character), and removed every copy of a text that appeared with both labels.
- Kept punctuation, symbols and letter case unchanged, since these can be part of an attack.
- No data augmentation.
- DeBERTa input: the DeBERTa-v3-base SentencePiece tokenizer, truncated to 256 tokens.
- Baseline input: TF-IDF features, either single words and word pairs (60,843 features) or character 3-5 grams inside words (91,256 features), fitted on SafeGuard train only.

### Splits
- **SafeGuard** is split 80/10/10, stratified by label, with seed 0: train 8,108, validation 1,013, test 1,014. Validation is used only to choose the baseline's `C` and the decision thresholds.
- **deepset, S-Labs and neuralchemy** are used whole as external test sets (662, 15,132 and 6,274 rows), with no training or tuning on them. `src/data.py` also writes 80/10/10 splits for them for a possible every-dataset-as-source extension, but those splits are not used.
- **SPML** has an extra split by system prompt (672/84/84 chatbots in `src/spml_group_split.py`) so that no chatbot appears in more than one part. It was prepared for the dual-stream comparison, which we did not run.

## Training

## Results

## Ethical considerations

## Authors
