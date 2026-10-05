import json
from datetime import datetime
from pathlib import Path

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