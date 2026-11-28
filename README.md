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

The pilot sample consists of 300 short interface texts from 44 websites operating on the Serbian market, collected on 19 and 28 November 2026 from home, listing and product pages. Each item was labelled in two independent passes according to written guidelines: a reference proposal prepared with the help of a language model, and a blind annotation by the author. Disagreements were resolved by the rule in the guidelines that applies to the item. No second human annotator took part. A separate subsample of 125 texts from 35 websites with the Bosnia and Herzegovina domain was collected on 28 November 2026 and annotated in the same way. The files are expected at `data/pilot/pilot.tsv` and `data/pilot/pilot-bih.tsv` (see `pilot.samples` in `config.yaml`), each with the columns `site`, `page_type`, `text`, `label` (final), `pattern_type`, `label_reference` and `label_author`. It is used for evaluation only; no model is trained or tuned on it. The sample itself is not committed, because it names the websites; the committed pilot predictions and error tables contain the texts without the site names.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.11 and all dependencies are installed automatically from the lock file:

```bash
uv sync
```

The transformer model was trained on Apple Silicon (PyTorch MPS backend). The scripts pick CUDA, MPS or CPU automatically, in that order.

## Pipeline

Scripts run in order and communicate only through files. All hyperparameters live in `config.yaml`; no numeric values are hard-coded in the scripts. Every run writes a timestamped JSON report to `results/`.

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1 | `scripts/01_prepare_data.py` | `data/raw/dataset.tsv` | `data/processed/{train,val,test}.tsv`, class and category statistics |
| 2 | `scripts/02_train_baseline.py` | processed splits | naive baseline predictions |
| 3 | `scripts/03_train_svm.py` | processed splits | TF-IDF + SVM model, grid-search log, top features, predictions |
| 4 | `scripts/04_train_xlmr.py` | processed splits | fine-tuned XLM-RoBERTa, training history, predictions |
| 5 | `scripts/05_evaluate.py` | `predictions/`, processed splits | metrics, bootstrap intervals, hypothesis checks, recall by category, repeated formulations, error table |
| 6 | `scripts/06_figures.py` | processed splits, training report | figures for the thesis |
| 7 | `scripts/07_pilot.py` | saved models, pilot samples listed under `pilot.samples` | per-sample predictions, metrics, errors, agreement between the two annotation passes |
| 8 | `scripts/08_seed_stability.py` | processed splits, predictions of the primary run | predictions and metrics of additional XLM-RoBERTa runs with other seeds |

Shared helpers are in `scripts/common.py`.

Run a step with:

```bash
uv run scripts/01_prepare_data.py
```

### Data preparation

`01_prepare_data.py` normalises text (Unicode NFC, whitespace collapsed, no case folding), removes exact duplicates, and splits the corpus 70 : 15 : 15 **by page** using `GroupShuffleSplit`, so that no page appears in more than one subset. The class balance of each subset is checked against a configurable tolerance; if it is exceeded, the next seed is tried and every attempt is logged.

### Evaluation

`05_evaluate.py` works only on stored predictions, so it can be repeated without retraining. It reports:

- macro-F1 with a 95 % percentile bootstrap interval (10 000 resamples of test items), and the same intervals obtained by resampling whole pages, since the split is page-based and items from one page are not independent;
- H1 per model (lower bound of the interval against the threshold) and H2 as a paired bootstrap of the macro-F1 difference, with the exact McNemar test as a supplementary check;
- the number of positive test items found by each model, by pattern category;
- the number of test items that become identical to a training item after lowercasing and replacing every run of digits with one placeholder, and the metrics on the remaining items.

`08_seed_stability.py` trains the transformer again with the seeds listed under `stability.seeds` and compares every run with the TF-IDF + SVM model. The primary run from step 4 is kept as it is and included in the summary.

## Results on the English test set

360 test items from 188 pages, none of which appear in training or validation.

| Model | Macro-F1 | 95 % interval | Precision (positive) | Recall (positive) |
|---|---|---|---|---|
| Naive (majority class) | 0.337 | 0.313 – 0.358 | 0.000 | 0.000 |
| TF-IDF + linear SVM | 0.956 | 0.933 – 0.975 | 0.965 | 0.944 |
| XLM-RoBERTa-base (primary run, seed 42) | 0.961 | 0.939 – 0.981 | 0.950 | 0.972 |

- **H1** holds for both trained models: the lower bound of the interval is above 0.85.
- **H2** is not confirmed: the difference is +0.006 with a 95 % interval from −0.017 to +0.030 (exact McNemar p = 0.81). Resampling pages instead of items gives practically the same intervals.
- **Seeds.** Over five runs the transformer reaches a macro-F1 of 0.969 ± 0.005 (0.961 – 0.975). Every run is above the SVM, but the interval of the difference excludes zero in one run only, and the interval for the mean over runs (+0.013, −0.006 to +0.035) still contains zero.
- **Categories.** The models differ mainly on Misdirection: the SVM finds 25 of 30 positive items, the transformer all 30.
- **Repeated formulations.** 44 of the 177 positive test items equal a training item once numbers are masked; both models classify all of them correctly. On the remaining 316 items macro-F1 is 0.948 (SVM) and 0.955 (XLM-RoBERTa).
- **Digits.** In the source corpus no negative text contains a digit, while about two thirds of the positive texts do. The rule "the text contains a digit" alone reaches a macro-F1 of 0.834 on the test set. On the 241 test items without digits macro-F1 is 0.926 (SVM) and 0.922 (XLM-RoBERTa). Scores on this corpus therefore overstate what the models would achieve on text where prices, dates and quantities also appear in neutral elements.

Exact values are in the latest `05_evaluate_*.json` and `08_seed_stability_*.json` reports in `results/`.

## Results on the Serbian pilot sample

300 items, 48 of them labelled as a pattern. The models are applied exactly as saved after training on English.

| Model | Macro-F1 | 95 % interval | Precision (positive) | Recall (positive) | False alarms |
|---|---|---|---|---|---|
| Naive (majority class) | 0.457 | 0.443 – 0.468 | 0.000 | 0.000 | 0 |
| TF-IDF + linear SVM | 0.502 | 0.446 – 0.558 | 0.167 | 0.229 | 55 |
| XLM-RoBERTa-base | 0.519 | 0.462 – 0.576 | 0.224 | 0.625 | 104 |

- Neither trained model is substantially better than the naive one. The transformer finds 30 of the 48 patterns but also flags 104 of the 252 neutral items.
- It flags 57 of the 60 neutral items that contain a digit (prices, instalments, delivery times, validity dates), which confirms the digit shortcut on an independent sample.
- Among the 37 patterns without a digit the transformer finds 19 and the SVM 4, so part of what was learned does transfer to Serbian.
- The two annotation passes agree on 71 % of the items (Cohen's kappa 0.30). Most disagreements are promotional texts that the author labelled as patterns and the reference proposal did not, so the results depend on where that boundary is drawn.


On the subsample from Bosnia and Herzegovina (125 items, 16 labelled as a pattern) the picture is the same: macro-F1 is 0.466 for the naive model, 0.485 for the SVM and 0.511 for XLM-RoBERTa. The transformer finds 9 of the 16 patterns, raises 40 false alarms, and flags all 17 neutral items that contain a digit.

Exact values are in the latest `07_pilot_*.json` report in `results/`.

Intended use and limitations of the transformer model are described in [MODEL_CARD.md](MODEL_CARD.md).

## Repository layout

```
config.yaml          all hyperparameters and paths
scripts/             numbered pipeline steps and shared helpers
data/raw/            immutable source data (not committed)
data/processed/      train / val / test splits (not committed)
data/pilot/          Serbian pilot sample (not committed)
models/              saved models (not committed)
predictions/         per-model predictions and scores
results/             timestamped reports, error tables, figures and provenance records
```

## Reproducibility

- Fixed random seed in Python, NumPy and PyTorch, recorded in every report.
- Locked dependency versions in `uv.lock`.
- Immutable raw data with recorded SHA-256 hash.
- Automatic timestamped record of configuration and results for every run.

A fixed seed reproduces a single run; it does not make that run representative, and training on the MPS backend is not bit-for-bit deterministic. For that reason the transformer is trained with several seeds in step 8 and the spread of the results is reported next to the primary run.

## Author

Tanja Veselinović. The code is released under the MIT License (see `LICENSE`). The dataset remains under the license of its original authors.
