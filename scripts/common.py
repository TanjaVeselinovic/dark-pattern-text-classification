import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def load_config(path="config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_splits(cfg):
    processed = Path(cfg["paths"]["processed"])
    return {name: pd.read_csv(processed / f"{name}.tsv", sep="\t") for name in ("train", "val", "test")}


def compute_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "f1_positive": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_negative": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "precision_positive": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_positive": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def bootstrap_indices(n, samples, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(samples, n))


def confidence_interval(values, confidence):
    lower = (1 - confidence) / 2 * 100
    return [float(np.percentile(values, lower)), float(np.percentile(values, 100 - lower))]


def paired_bootstrap(y_true, pred_a, pred_b, indices, confidence):
    diffs = np.array([macro_f1(y_true[idx], pred_b[idx]) - macro_f1(y_true[idx], pred_a[idx]) for idx in indices])
    return {
        "difference": float(macro_f1(y_true, pred_b) - macro_f1(y_true, pred_a)),
        "ci95": confidence_interval(diffs, confidence),
        "share_b_not_better": float(np.mean(diffs <= 0)),
    }


def write_predictions(cfg, model_name, split_name, df, y_pred, scores):
    out = df[["page_id", "text", "label"]].copy()
    out["pred"] = y_pred
    out["score"] = scores
    path = Path(cfg["paths"]["predictions"]) / f"{model_name}_{split_name}.tsv"
    out.to_csv(path, sep="\t", index=False)
    return str(path)


def save_report(cfg, script_name, report):
    report = {"timestamp": datetime.now().isoformat(timespec="seconds"), "config": cfg, **report}
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = Path(cfg["paths"]["results"]) / f"{script_name}_{stamp}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    summary = {k: v for k, v in report.items() if k != "config"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return str(path)