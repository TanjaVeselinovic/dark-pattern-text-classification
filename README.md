# dark-pattern-text-classification

Binary classification of short user-interface texts as deceptive ("dark pattern") or neutral, comparing a classical TF-IDF + linear SVM baseline with a fine-tuned multilingual transformer (XLM-RoBERTa-base). The models are trained on an English e-commerce corpus and additionally evaluated on a small manually annotated pilot sample of Serbian websites.

This repository contains the full experimental code for the MSc thesis *Automatska detekcija manipulativnih obrazaca korisničkog interfejsa primjenom mašinskog učenja* (Automatic detection of manipulative user-interface patterns using machine learning).

## Research questions

- **H1**: a text-only classifier reaches macro-F1 ≥ 0.85 on a held-out test set with no page overlap with training data.
- **H2**: the fine-tuned XLM-RoBERTa model outperforms the TF-IDF + SVM baseline, measured with a paired bootstrap and a 95 % confidence interval.
- **Pilot**: how well do models trained on English transfer to short Serbian UI texts collected from domestic e-commerce sites?

## Dataset

The primary corpus is the dataset published by Yada et al. (2022), *Dark patterns in e-commerce: a dataset and its baseline evaluations*, IEEE Big Data, available at [yamanalab/ec-darkpattern](https://github.com/yamanalab/ec-darkpattern) under the Apache-2.0 license. It contains 2 356 texts from 1 248 e-commerce pages, labelled as dark pattern (1) or not (0), with the pattern category according to the taxonomy of Mathur et al. (2019).

The raw file is not committed. Download it into `data/raw/` with:

```bash
curl -L -o data/raw/dataset.tsv https://raw.githubusercontent.com/yamanalab/ec-darkpattern/master/dataset/dataset.tsv
```

The exact commit, download date and SHA-256 hash of the file used in the thesis are recorded in `results/dataset-provenance.txt`.

The Serbian pilot sample is collected manually from publicly accessible pages and annotated by two annotators; it is added to `data/raw/` once collection is complete.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.11 and all dependencies are installed automatically from the lock file:

```bash
uv sync
```

Training of the transformer model targets Apple Silicon (PyTorch MPS backend); it also runs on CPU or CUDA without code changes.

## Pipeline

Scripts run in order and communicate only through files. All hyperparameters live in `config.yaml`; no numeric values are hard-coded in the scripts. Every run writes a timestamped JSON report to `results/`.

| Step | Script | Reads | Writes | Status |
|---|---|---|---|---|
| 1 | `scripts/01_prepare_data.py` | `data/raw/dataset.tsv` | `data/processed/{train,val,test}.tsv`, class and category statistics | done |
| 2 | `scripts/02_train_baseline.py` | processed splits | naive baseline predictions | planned |
| 3 | `scripts/03_train_svm.py` | processed splits | TF-IDF + SVM model, grid-search log, predictions | planned |
| 4 | `scripts/04_train_xlmr.py` | processed splits | fine-tuned XLM-RoBERTa, training curves, predictions | planned |
| 5 | `scripts/05_evaluate.py` | `predictions/` | metrics, confusion matrices, paired bootstrap, error tables | planned |
| 6 | `scripts/06_pilot.py` | saved models, pilot sample | pilot metrics | planned |

Run a step with:

```bash
uv run scripts/01_prepare_data.py
```

### Data preparation

`01_prepare_data.py` normalises text (Unicode NFC, whitespace collapsed, no case folding), removes exact duplicates, and splits the corpus 70 : 15 : 15 **by page** using `GroupShuffleSplit`, so that no page appears in more than one subset. The class balance of each subset is checked against a configurable tolerance; if it is exceeded, the next seed is tried and every attempt is logged.

## Repository layout

```
config.yaml          all hyperparameters and paths
scripts/             numbered pipeline steps
data/raw/            immutable source data (not committed)
data/processed/      train / val / test splits (not committed)
models/              saved models (not committed)
predictions/         per-model predictions and scores for val and test
results/             timestamped reports, tables and provenance records
```

## Reproducibility

- Fixed random seed in Python, NumPy and PyTorch, recorded in every report.
- Locked dependency versions in `uv.lock`.
- Immutable raw data with recorded SHA-256 hash.
- Automatic timestamped record of configuration and results for every run.

A fixed seed reproduces a single run; it does not make that run representative. Seed sensitivity of the transformer model is discussed in the thesis as a threat to validity.

## Author

Tanja Veselinović. The dataset remains under the license of its original authors.
