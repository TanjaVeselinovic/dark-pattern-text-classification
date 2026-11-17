from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import compute_metrics, load_config, save_report


def load_predictions(cfg, model_name, split_name):
    path = Path(cfg["paths"]["predictions"]) / f"{model_name}_{split_name}.tsv"
    return pd.read_csv(path, sep="\t")


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro")


def bootstrap_indices(n, samples, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(samples, n))


def confidence_interval(values, confidence):
    lower = (1 - confidence) / 2 * 100
    return [float(np.percentile(values, lower)), float(np.percentile(values, 100 - lower))]


def bootstrap_macro_f1(y_true, y_pred, indices, confidence):
    values = np.array([macro_f1(y_true[idx], y_pred[idx]) for idx in indices])
    return {"macro_f1": float(macro_f1(y_true, y_pred)), "ci95": confidence_interval(values, confidence)}


def paired_bootstrap(y_true, pred_a, pred_b, indices, confidence):
    diffs = np.array([macro_f1(y_true[idx], pred_b[idx]) - macro_f1(y_true[idx], pred_a[idx]) for idx in indices])
    return {
        "difference": float(macro_f1(y_true, pred_b) - macro_f1(y_true, pred_a)),
        "ci95": confidence_interval(diffs, confidence),
        "share_b_not_better": float(np.mean(diffs <= 0)),
    }


def agreement(y_true, pred_a, pred_b):
    right_a, right_b = pred_a == y_true, pred_b == y_true
    return {
        "both_right": int((right_a & right_b).sum()),
        "only_a_right": int((right_a & ~right_b).sum()),
        "only_b_right": int((~right_a & right_b).sum()),
        "both_wrong": int((~right_a & ~right_b).sum()),
    }


def write_errors(cfg, frames):
    base = frames[0][["page_id", "text", "label"]].copy()
    for name, df in zip(cfg["evaluation"]["models"], frames):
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

    report = {"metrics": {}, "bootstrap": {}, "h1": {}, "h2": {}}
    for split in ("val", "test"):
        frames = {name: load_predictions(cfg, name, split) for name in models}
        report["metrics"][split] = {name: compute_metrics(df["label"], df["pred"]) for name, df in frames.items()}

    test = {name: load_predictions(cfg, name, "test") for name in models}
    y_true = test[models[0]]["label"].to_numpy()
    preds = {name: df["pred"].to_numpy() for name, df in test.items()}
    indices = bootstrap_indices(len(y_true), ecfg["bootstrap_samples"], cfg["seed"])

    for name in models:
        report["bootstrap"][name] = bootstrap_macro_f1(y_true, preds[name], indices, ecfg["confidence"])
        report["h1"][name] = {
            "threshold": ecfg["min_macro_f1"],
            "supported": bool(report["bootstrap"][name]["ci95"][0] >= ecfg["min_macro_f1"]),
        }

    a, b = ecfg["comparison"]
    report["h2"] = {
        "models": [a, b],
        **paired_bootstrap(y_true, preds[a], preds[b], indices, ecfg["confidence"]),
        "agreement": agreement(y_true, preds[a], preds[b]),
    }
    report["h2"]["supported"] = bool(report["h2"]["ci95"][0] > 0)

    errors_path, n_errors = write_errors(cfg, [test[name] for name in models])
    report["errors"] = {"path": errors_path, "count": n_errors}

    save_report(cfg, "05_evaluate", report)


if __name__ == "__main__":
    main()
