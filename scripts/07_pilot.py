import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import (
    bootstrap_indices,
    compute_metrics,
    confidence_interval,
    load_config,
    load_splits,
    macro_f1,
    save_report,
)


def load_pilot(cfg, path):
    pilot = cfg["pilot"]
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    missing = [column for column in pilot["columns"] if column not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns in {path}: {missing}")
    return df[pilot["columns"]].apply(lambda column: column.str.strip())


def find_problems(df):
    checks = {
        "empty text": df["text"].eq(""),
        "empty site": df["site"].eq(""),
        "label is not 0 or 1": ~df["label"].isin(["0", "1"]),
        "label_reference is not empty, 0 or 1": ~df["label_reference"].isin(["", "0", "1"]),
        "label_author is not empty, 0 or 1": ~df["label_author"].isin(["", "0", "1"]),
        "positive without pattern_type": df["label"].eq("1") & df["pattern_type"].eq(""),
        "negative with pattern_type": df["label"].eq("0") & df["pattern_type"].ne(""),
        "repeated text on the same site": df.duplicated(subset=["site", "text"], keep="first"),
    }
    # Row 1 of the file is the header, so the first item is on line 2.
    return {name: (df.index[mask] + 2).tolist() for name, mask in checks.items() if mask.any()}


def describe(df, cfg):
    pilot = cfg["pilot"]
    labels = df["label"].astype(int)
    summary = {
        "items": len(df),
        "sites": int(df["site"].nunique()),
        "positive": int(labels.sum()),
        "negative": int((labels == 0).sum()),
        "positive_rate": round(float(labels.mean()), 3),
        "double_annotated": int((df["label_reference"].ne("") & df["label_author"].ne("")).sum()),
        "items_per_site_max": int(df["site"].value_counts().max()),
        "page_types": df["page_type"].value_counts().to_dict(),
        "pattern_types": df.loc[labels == 1, "pattern_type"].value_counts().to_dict(),
    }
    targets = {
        "items": pilot["min_items"],
        "sites": pilot["min_sites"],
        "double_annotated": pilot["min_double_annotated"],
    }
    summary["below_target"] = {
        name: {"have": summary[name], "need": need} for name, need in targets.items() if summary[name] < need
    }
    return summary


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def predict_baseline(cfg, texts):
    majority = int(load_splits(cfg)["train"]["label"].mode()[0])
    return np.full(len(texts), majority), np.full(len(texts), float(majority))


def predict_svm(cfg, texts):
    model = joblib.load(Path(cfg["paths"]["models"]) / "svm.joblib")
    return model.predict(texts), model.decision_function(texts)


def trained_max_length(cfg):
    reports = sorted(Path(cfg["paths"]["results"]).glob("04_train_xlmr_*.json"))
    with open(reports[-1], encoding="utf-8") as f:
        return json.load(f)["max_length"]


@torch.no_grad()
def predict_xlmr(cfg, texts):
    model_dir = Path(cfg["paths"]["models"]) / "xlmr"
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    max_length = trained_max_length(cfg)
    batch_size = cfg["xlmr"]["batch_size"]
    preds, scores = [], []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            texts[start : start + batch_size],
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        logits = model(
            input_ids=encoded["input_ids"].to(device),
            attention_mask=encoded["attention_mask"].to(device),
        ).logits
        scores.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
    return np.array(preds), np.array(scores)


def write_pilot_predictions(cfg, model_name, df, pred, score, suffix):
    out = df[["page_type", "text", "label", "pattern_type"]].copy()
    out["pred"] = pred
    out["score"] = score
    path = Path(cfg["paths"]["predictions"]) / f"{model_name}_pilot{suffix}.tsv"
    out.to_csv(path, sep="\t", index=False)
    return str(path)


def evaluate(labels, pred, indices, confidence):
    values = np.array([macro_f1(labels[idx], pred[idx]) for idx in indices])
    return {
        **compute_metrics(labels, pred),
        "macro_f1_ci95": confidence_interval(values, confidence),
        "confusion": {
            "true_positive": int(((labels == 1) & (pred == 1)).sum()),
            "false_positive": int(((labels == 0) & (pred == 1)).sum()),
            "false_negative": int(((labels == 1) & (pred == 0)).sum()),
            "true_negative": int(((labels == 0) & (pred == 0)).sum()),
        },
    }


def paired_difference(labels, pred_a, pred_b, indices, confidence):
    # Descriptive only: the pilot is small and not a random sample of sites.
    diffs = np.array([macro_f1(labels[idx], pred_b[idx]) - macro_f1(labels[idx], pred_a[idx]) for idx in indices])
    right_a, right_b = pred_a == labels, pred_b == labels
    return {
        "difference": float(macro_f1(labels, pred_b) - macro_f1(labels, pred_a)),
        "ci95": confidence_interval(diffs, confidence),
        "both_right": int((right_a & right_b).sum()),
        "only_a_right": int((right_a & ~right_b).sum()),
        "only_b_right": int((~right_a & right_b).sum()),
        "both_wrong": int((~right_a & ~right_b).sum()),
    }


def found_by_pattern(df, labels, preds):
    positives = df[labels == 1]
    return {
        pattern: {"items": len(group), **{name: int(pred[group.index].sum()) for name, pred in preds.items()}}
        for pattern, group in positives.groupby("pattern_type")
    }


def flagged_by_digits(df, labels, preds):
    digit = df["text"].str.contains(r"\d").to_numpy()
    groups = {
        "negative_with_digit": (labels == 0) & digit,
        "negative_without_digit": (labels == 0) & ~digit,
        "positive_with_digit": (labels == 1) & digit,
        "positive_without_digit": (labels == 1) & ~digit,
    }
    return {
        group: {"items": int(mask.sum()), **{name: int(pred[mask].sum()) for name, pred in preds.items()}}
        for group, mask in groups.items()
    }


def annotator_agreement(cfg, df, suffix):
    first_column, second_column = cfg["pilot"]["agreement"]
    both = df[df[first_column].ne("") & df[second_column].ne("")]
    if both.empty:
        return {"items": 0}
    first, second = both[first_column].astype(int), both[second_column].astype(int)
    columns = ["page_type", "text", first_column, second_column, "label", "pattern_type"]
    path = Path(cfg["paths"]["results"]) / f"07_pilot_disagreements{suffix}.tsv"
    both[first != second][columns].to_csv(path, sep="\t", index=False)
    final = both["label"].astype(int)
    return {
        "columns": [first_column, second_column],
        "items": len(both),
        "positive": {first_column: int(first.sum()), second_column: int(second.sum())},
        "agreed": int((first == second).sum()),
        "both_positive": int(((first == 1) & (second == 1)).sum()),
        "both_negative": int(((first == 0) & (second == 0)).sum()),
        "only_first_positive": int(((first == 1) & (second == 0)).sum()),
        "only_second_positive": int(((first == 0) & (second == 1)).sum()),
        "raw_agreement": round(float((first == second).mean()), 4),
        "cohen_kappa": round(float(cohen_kappa_score(first, second, labels=[0, 1])), 4),
        "final_follows": {
            first_column: int(((first != second) & (final == first)).sum()),
            second_column: int(((first != second) & (final == second)).sum()),
        },
        "disagreements": str(path),
    }


def metrics_by_pass(cfg, df, preds):
    result = {}
    for column in cfg["pilot"]["agreement"]:
        filled = df[column].ne("").to_numpy()
        labels = df.loc[filled, column].astype(int).to_numpy()
        result[column] = {
            "items": int(filled.sum()),
            "positive": int(labels.sum()),
            **{name: compute_metrics(labels, preds[name][filled]) for name in cfg["evaluation"]["comparison"]},
        }
    return result


def write_pilot_errors(cfg, df, labels, preds, scores, suffix):
    out = df[["page_type", "text", "label", "pattern_type"]].copy()
    for name in cfg["evaluation"]["models"]:
        out[f"pred_{name}"] = preds[name]
        out[f"score_{name}"] = np.round(scores[name], 4)
    wrong = np.zeros(len(df), dtype=bool)
    for name in cfg["evaluation"]["comparison"]:
        wrong |= preds[name] != labels
    path = Path(cfg["paths"]["results"]) / f"07_pilot_errors{suffix}.tsv"
    out[wrong].to_csv(path, sep="\t", index=False)
    return {"items": int(wrong.sum()), "path": str(path)}


def evaluate_sample(cfg, path, suffix):
    ecfg = cfg["evaluation"]
    df = load_pilot(cfg, path)
    problems = find_problems(df)
    if problems:
        for name, lines in problems.items():
            print(f"{path}: {name}: lines {lines}")
        raise SystemExit("Fix the pilot file and run again.")

    texts = list(df["text"])
    labels = df["label"].astype(int).to_numpy()
    indices = bootstrap_indices(len(df), ecfg["bootstrap_samples"], cfg["seed"])
    predictors = {"baseline": predict_baseline, "svm": predict_svm, "xlmr": predict_xlmr}

    report = {
        "path": path,
        "sample": describe(df, cfg),
        "xlmr_max_length": trained_max_length(cfg),
        "metrics": {},
        "predictions": {},
    }
    preds, scores = {}, {}
    for name in ecfg["models"]:
        preds[name], scores[name] = predictors[name](cfg, texts)
        report["metrics"][name] = evaluate(labels, preds[name], indices, ecfg["confidence"])
        report["predictions"][name] = write_pilot_predictions(cfg, name, df, preds[name], scores[name], suffix)

    first, second = ecfg["comparison"]
    report["comparison"] = {
        "a": first,
        "b": second,
        **paired_difference(labels, preds[first], preds[second], indices, ecfg["confidence"]),
    }
    report["found_by_pattern"] = found_by_pattern(df, labels, preds)
    report["flagged_by_digits"] = flagged_by_digits(df, labels, preds)
    report["errors"] = write_pilot_errors(cfg, df, labels, preds, scores, suffix)
    report["annotator_agreement"] = annotator_agreement(cfg, df, suffix)
    report["metrics_by_annotation_pass"] = metrics_by_pass(cfg, df, preds)
    return report


def main():
    cfg = load_config()
    samples = cfg["pilot"]["samples"]
    report = {}
    for position, (name, path) in enumerate(samples.items()):
        report[name] = evaluate_sample(cfg, path, "" if position == 0 else f"_{name}")
    save_report(cfg, "07_pilot", report)


if __name__ == "__main__":
    main()
