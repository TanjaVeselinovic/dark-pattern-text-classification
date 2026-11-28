import importlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from common import (
    bootstrap_indices,
    compute_metrics,
    confidence_interval,
    load_config,
    load_splits,
    macro_f1,
    paired_bootstrap,
    save_report,
    write_predictions,
)

trainer = importlib.import_module("04_train_xlmr")


def load_test_predictions(cfg, model_name):
    path = Path(cfg["paths"]["predictions"]) / f"{model_name}_test.tsv"
    return pd.read_csv(path, sep="\t")["pred"].to_numpy()


def primary_run(cfg):
    reports = sorted(Path(cfg["paths"]["results"]).glob("04_train_xlmr_*.json"))
    with open(reports[-1], encoding="utf-8") as f:
        report = json.load(f)
    return {
        "seed": report["config"]["seed"],
        "primary": True,
        "best_epoch": report["best_epoch"],
        "epochs_run": report["epochs_run"],
        "val_macro_f1": report["metrics"]["val"]["macro_f1"],
        "test": report["metrics"]["test"],
    }, load_test_predictions(cfg, "xlmr")


def recorded_runs(cfg):
    reports = sorted(Path(cfg["paths"]["results"]).glob("08_seed_stability_*.json"))
    if not reports:
        return {}
    with open(reports[-1], encoding="utf-8") as f:
        return {run["seed"]: run for run in json.load(f)["runs"] if not run["primary"]}


def reuse_run(cfg, seed, recorded):
    path = Path(cfg["paths"]["predictions"]) / f"xlmr_seed{seed}_test.tsv"
    if seed not in recorded or not path.exists():
        return None
    run = {key: value for key, value in recorded[seed].items() if key != "versus_reference"}
    return run, load_test_predictions(cfg, f"xlmr_seed{seed}")


def train_with_seed(cfg, seed, splits, tokenizer, max_length, device):
    xcfg = cfg["xlmr"]
    trainer.set_seed(seed)
    loaders = {
        name: trainer.make_loader(tokenizer, df, max_length, xcfg["batch_size"], name == "train", seed)
        for name, df in splits.items()
    }
    model, optimizer, scheduler = trainer.build_model(xcfg, device, len(loaders["train"]))
    started = time.time()
    history, best_epoch = trainer.fit(model, loaders, splits["val"]["label"], optimizer, scheduler, device, xcfg)
    run = {
        "seed": seed,
        "primary": False,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "seconds": round(time.time() - started, 1),
    }
    preds = {}
    for name in ("val", "test"):
        preds[name], scores = trainer.predict(model, loaders[name], device)
        write_predictions(cfg, f"xlmr_seed{seed}", name, splits[name], preds[name], scores)
    run["val_macro_f1"] = compute_metrics(splits["val"]["label"], preds["val"])["macro_f1"]
    run["test"] = compute_metrics(splits["test"]["label"], preds["test"])
    del model, optimizer, scheduler
    if device.type == "mps":
        torch.mps.empty_cache()
    return run, preds["test"]


def spread(values):
    values = np.array(values)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def mean_over_runs(y_true, reference, test_preds, indices, confidence):
    diffs = np.array([
        np.mean([macro_f1(y_true[idx], pred[idx]) for pred in test_preds]) - macro_f1(y_true[idx], reference[idx])
        for idx in indices
    ])
    point = np.mean([macro_f1(y_true, pred) for pred in test_preds]) - macro_f1(y_true, reference)
    return {
        "difference": float(point),
        "ci95": confidence_interval(diffs, confidence),
        "share_not_better": float(np.mean(diffs <= 0)),
    }


def main():
    cfg = load_config()
    ecfg = cfg["evaluation"]
    xcfg = cfg["xlmr"]
    device = trainer.pick_device()
    splits = load_splits(cfg)
    y_true = splits["test"]["label"].to_numpy()
    reference_name = ecfg["comparison"][0]
    reference = load_test_predictions(cfg, reference_name)

    tokenizer = AutoTokenizer.from_pretrained(xcfg["model_name"])
    lengths = trainer.token_lengths(tokenizer, splits["train"]["text"])
    max_length = trainer.choose_max_length(lengths, xcfg["length_coverage"], xcfg["length_multiple"])

    first, first_pred = primary_run(cfg)
    runs, test_preds = [first], [first_pred]
    recorded = recorded_runs(cfg)
    for seed in cfg["stability"]["seeds"]:
        run, pred = reuse_run(cfg, seed, recorded) or train_with_seed(cfg, seed, splits, tokenizer, max_length, device)
        runs.append(run)
        test_preds.append(pred)

    indices = bootstrap_indices(len(y_true), ecfg["bootstrap_samples"], cfg["seed"])
    for run, pred in zip(runs, test_preds):
        run["versus_reference"] = paired_bootstrap(y_true, reference, pred, indices, ecfg["confidence"])
        run["versus_reference"]["h2_supported"] = bool(run["versus_reference"]["ci95"][0] > 0)

    differences = [run["versus_reference"]["difference"] for run in runs]
    report = {
        "device": str(device),
        "max_length": max_length,
        "reference": {
            "model": reference_name,
            "test_macro_f1": compute_metrics(y_true, reference)["macro_f1"],
        },
        "runs": runs,
        "summary": {
            "runs": len(runs),
            "test_macro_f1": spread([run["test"]["macro_f1"] for run in runs]),
            "val_macro_f1": spread([run["val_macro_f1"] for run in runs]),
            "difference_to_reference": spread(differences),
            "runs_better_than_reference": int(sum(d > 0 for d in differences)),
            "runs_h2_supported": int(sum(run["versus_reference"]["h2_supported"] for run in runs)),
            "mean_over_runs_versus_reference": mean_over_runs(y_true, reference, test_preds, indices, ecfg["confidence"]),
        },
    }
    save_report(cfg, "08_seed_stability", report)


if __name__ == "__main__":
    main()
