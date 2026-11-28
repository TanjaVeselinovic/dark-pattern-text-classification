import re
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    bootstrap_indices,
    compute_metrics,
    confidence_interval,
    load_config,
    load_splits,
    macro_f1,
    paired_bootstrap,
    save_report,
)


def load_predictions(cfg, model_name, split_name):
    path = Path(cfg["paths"]["predictions"]) / f"{model_name}_{split_name}.tsv"
    return pd.read_csv(path, sep="\t")


def bootstrap_macro_f1(y_true, y_pred, indices, confidence):
    values = np.array([macro_f1(y_true[idx], y_pred[idx]) for idx in indices])
    return {"macro_f1": float(macro_f1(y_true, y_pred)), "ci95": confidence_interval(values, confidence)}


def page_bootstrap_indices(page_ids, samples, seed):
    pages = np.unique(page_ids)
    rows = {page: np.flatnonzero(page_ids == page) for page in pages}
    rng = np.random.default_rng(seed)
    return [np.concatenate([rows[page] for page in rng.choice(pages, size=len(pages))]) for _ in range(samples)]


def agreement(y_true, pred_a, pred_b):
    right_a, right_b = pred_a == y_true, pred_b == y_true
    return {
        "both_right": int((right_a & right_b).sum()),
        "only_a_right": int((right_a & ~right_b).sum()),
        "only_b_right": int((~right_a & right_b).sum()),
        "both_wrong": int((~right_a & ~right_b).sum()),
    }


def mcnemar_exact(only_a_right, only_b_right):
    n = only_a_right + only_b_right
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(only_a_right, only_b_right) + 1)) / 2**n
    return float(min(1.0, 2 * tail))


def recall_by_category(test, preds):
    positives = test[test["label"] == 1]
    return {
        category: {"items": len(group), **{name: int(pred[group.index].sum()) for name, pred in preds.items()}}
        for category, group in positives.groupby("category")
    }


def template(text):
    return re.sub(r"\s+", " ", re.sub(r"\d+", "0", text.lower())).strip()


def repeated_formulations(train, test, y_true, preds, models, comparison):
    seen = set(train["text"].map(template))
    repeated = test["text"].map(template).isin(seen).to_numpy()
    rest = ~repeated
    a, b = comparison
    return {
        "rule": "lowercase, every run of digits replaced by 0, whitespace collapsed; compared with the training set",
        "repeated": int(repeated.sum()),
        "repeated_positive": int((repeated & (y_true == 1)).sum()),
        "repeated_negative": int((repeated & (y_true == 0)).sum()),
        "correct_on_repeated": {name: int((preds[name][repeated] == y_true[repeated]).sum()) for name in models},
        "rest": int(rest.sum()),
        "macro_f1_on_rest": {name: float(macro_f1(y_true[rest], preds[name][rest])) for name in models},
        "difference_on_rest": float(macro_f1(y_true[rest], preds[b][rest]) - macro_f1(y_true[rest], preds[a][rest])),
    }


def has_digit(texts):
    return texts.str.contains(r"\d").to_numpy()


def digit_shortcut(splits, y_true, preds, models):
    counts = {}
    for name, df in splits.items():
        digit = has_digit(df["text"])
        labels = df["label"].to_numpy()
        counts[name] = {
            "positive_with_digit": int((digit & (labels == 1)).sum()),
            "positive_without_digit": int((~digit & (labels == 1)).sum()),
            "negative_with_digit": int((digit & (labels == 0)).sum()),
            "negative_without_digit": int((~digit & (labels == 0)).sum()),
        }
    digit = has_digit(splits["test"]["text"])
    rest = ~digit
    return {
        "counts": counts,
        "rule_text_contains_digit": compute_metrics(y_true, digit.astype(int)),
        "test_items_with_digit": int(digit.sum()),
        "correct_with_digit": {name: int((preds[name][digit] == y_true[digit]).sum()) for name in models},
        "test_items_without_digit": int(rest.sum()),
        "metrics_without_digit": {name: compute_metrics(y_true[rest], preds[name][rest]) for name in models},
    }


def write_errors(cfg, test, frames):
    base = test[["page_id", "text", "label", "category"]].copy()
    for name, df in frames.items():
        base[f"pred_{name}"] = df["pred"]
        base[f"score_{name}"] = df["score"].round(4)
    pred_cols = [f"pred_{name}" for name in cfg["evaluation"]["comparison"]]
    wrong = base[base[pred_cols].ne(base["label"], axis=0).any(axis=1)]
    path = Path(cfg["paths"]["results"]) / "05_errors_test.tsv"
    wrong.to_csv(path, sep="\t", index=False)
    return str(path), len(wrong)


def main():
    cfg = load_config()
    ecfg = cfg["evaluation"]
    models = ecfg["models"]
    a, b = ecfg["comparison"]
    confidence = ecfg["confidence"]

    report = {"metrics": {}, "bootstrap": {}, "bootstrap_by_page": {}, "h1": {}, "h2": {}}
    for split in ("val", "test"):
        frames = {name: load_predictions(cfg, name, split) for name in models}
        report["metrics"][split] = {name: compute_metrics(df["label"], df["pred"]) for name, df in frames.items()}

    splits = load_splits(cfg)
    test_split = splits["test"].reset_index(drop=True)
    test = {name: load_predictions(cfg, name, "test") for name in models}
    for name, df in test.items():
        if not df["text"].equals(test_split["text"]):
            raise SystemExit(f"Predictions of {name} do not match the test split.")
    y_true = test_split["label"].to_numpy()
    preds = {name: df["pred"].to_numpy() for name, df in test.items()}

    indices = bootstrap_indices(len(y_true), ecfg["bootstrap_samples"], cfg["seed"])
    for name in models:
        report["bootstrap"][name] = bootstrap_macro_f1(y_true, preds[name], indices, confidence)
        report["h1"][name] = {
            "threshold": ecfg["min_macro_f1"],
            "supported": bool(report["bootstrap"][name]["ci95"][0] >= ecfg["min_macro_f1"]),
        }

    pairs = agreement(y_true, preds[a], preds[b])
    report["h2"] = {
        "models": [a, b],
        **paired_bootstrap(y_true, preds[a], preds[b], indices, confidence),
        "agreement": pairs,
        "mcnemar_exact_p": mcnemar_exact(pairs["only_a_right"], pairs["only_b_right"]),
    }
    report["h2"]["supported"] = bool(report["h2"]["ci95"][0] > 0)

    page_ids = test_split["page_id"].to_numpy()
    page_indices = page_bootstrap_indices(page_ids, ecfg["bootstrap_samples"], cfg["seed"])
    report["bootstrap_by_page"] = {
        "pages": int(len(np.unique(page_ids))),
        "max_items_per_page": int(test_split["page_id"].value_counts().max()),
        **{name: bootstrap_macro_f1(y_true, preds[name], page_indices, confidence) for name in models},
        "difference": paired_bootstrap(y_true, preds[a], preds[b], page_indices, confidence),
    }

    report["recall_by_category"] = recall_by_category(test_split, {name: preds[name] for name in ecfg["comparison"]})
    report["repeated_formulations"] = repeated_formulations(splits["train"], test_split, y_true, preds, models, (a, b))

    report["digit_shortcut"] = digit_shortcut({**splits, "test": test_split}, y_true, preds, models)

    errors_path, n_errors = write_errors(cfg, test_split, test)
    report["errors"] = {"path": errors_path, "count": n_errors}

    save_report(cfg, "05_evaluate", report)


if __name__ == "__main__":
    main()
