# Model card: dark-pattern text classifier (XLM-RoBERTa-base, fine-tuned)

The card follows the structure proposed by Mitchell et al. (2019), *Model Cards for Model Reporting*. It describes the transformer model produced by `scripts/04_train_xlmr.py`. The TF-IDF + linear SVM model from `scripts/03_train_svm.py` is trained and evaluated on the same data and is reported next to it for comparison.

## Model details

- **Developed by:** Tanja Veselinović, as part of an MSc thesis at the Faculty of Electrical Engineering, University of East Sarajevo.
- **Model type:** `xlm-roberta-base` with a sequence-classification head, fine-tuned for binary classification.
- **Input:** one short text element of a user interface (label, button, notice, badge), at most 72 sub-word tokens; longer inputs are truncated.
- **Output:** class 1 (the text has the form of a deceptive design pattern) or class 0, with the probability of class 1.
- **Training setup:** AdamW, learning rate 2e-5, weight decay 0.01, batch size 32, linear warm-up over 10 % of the steps, at most 10 epochs, early stopping on validation macro-F1 with patience 3. All values are in `config.yaml`.
- **Primary run:** seed 42, best epoch 7. Four more runs with seeds 43–46 are used only to report the spread.

## Intended use

- **Intended:** a screening aid that points a human reviewer to interface texts worth a closer look, for example in a design review, a site audit or market monitoring; research on automated detection of deceptive design.
- **Not intended:** any legal assessment. The label describes the wording of a text. Whether a practice is unfair or unlawful depends on facts the model cannot see, such as whether a stock or deadline claim is true.
- **Not intended:** fully automatic decisions, or evidence that an interface is free of deceptive patterns. Patterns expressed through layout, visual emphasis or the flow of interaction are outside the scope of a text-only model.

## Training data

The model is trained on the dataset of Yada et al. (2022), *Dark patterns in e-commerce: a dataset and its baseline evaluations*, available under Apache-2.0. After removing exact duplicates it contains 2 349 English texts from 1 248 e-commerce pages (1 178 positive, 1 171 negative). The data are split 70 : 15 : 15 by page, so that no page appears in more than one subset: 1 649 training, 340 validation and 360 test items.

Positive texts come from the crawl of Mathur et al. (2019); negative texts were collected later from the same sites with a different procedure. Scarcity, social proof and urgency make up about 80 % of the positive class, while obstruction, sneaking and forced action together have 43 items.

## Evaluation

Metrics are computed on the held-out test set of 360 items from 188 pages. The main metric is macro-F1 with a 95 % percentile bootstrap interval (10 000 resamples).

| Model | Macro-F1 | 95 % interval | Precision (positive) | Recall (positive) |
|---|---|---|---|---|
| Naive (majority class) | 0.337 | 0.313 – 0.358 | 0.000 | 0.000 |
| TF-IDF + linear SVM | 0.956 | 0.933 – 0.975 | 0.965 | 0.944 |
| XLM-RoBERTa-base (this model) | 0.961 | 0.939 – 0.981 | 0.950 | 0.972 |

- The difference between the two trained models is +0.006 with a 95 % interval from −0.017 to +0.030, so it is not statistically significant.
- Over five seeds the transformer reaches 0.969 ± 0.005 (0.961 – 0.975). It is ahead of the SVM in every run, but the interval of the difference excludes zero in one run only.
- By pattern category the models differ mainly on misdirection: the SVM finds 25 of 30 positive test items, this model all 30.

## Limitations

- **Digits act as a shortcut.** In the training corpus no negative text contains a digit, while about two thirds of the positive texts do. A rule that flags every text containing a digit reaches a macro-F1 of 0.834 on the test set without any learning. On the 241 test items without digits this model scores 0.922 (the SVM 0.926). On real interfaces, neutral texts with prices, dates, delivery times or instalments are therefore likely to be flagged.
- **Repeated formulations.** 44 of the 177 positive test items equal a training item once numbers are masked. The score on the remaining 316 items is 0.955.
- **Probabilities are not calibrated.** The model assigns probabilities above 0.95 to short fragments with no manipulative content (a heading, a currency label, a template placeholder). The probability should not be read as a degree of certainty.
- **Language and domain.** The model is trained on English e-commerce texts from 2019. Transfer to other languages relies on the multilingual pre-training of XLM-RoBERTa and has been examined only on a small pilot sample of 300 texts from websites operating on the Serbian market. There the model reaches a macro-F1 of 0.519 (the naive baseline 0.457): it finds 30 of 48 patterns but flags 104 of 252 neutral texts, including 57 of the 60 that contain a digit. It should not be used on Serbian interfaces without adaptation.
- **Labels.** The labels come from the authors of the source dataset and contain inconsistencies, which the model learns to repeat.

## Ethical considerations

A classifier of this kind can also be used to rephrase a text until it is no longer detected. A negative prediction must not be presented as proof that a text or an interface is not deceptive. The websites in the pilot sample are not named in the thesis, because the label is technical and does not state that a site has broken any rule.

## How to reproduce

```bash
uv sync
uv run scripts/01_prepare_data.py
uv run scripts/04_train_xlmr.py
uv run scripts/05_evaluate.py
```

The saved model is written to `models/xlmr/` and is not committed to the repository. Training on the MPS backend is not bit-for-bit deterministic, so a repeated run with the same seed can differ slightly from the reported one.
