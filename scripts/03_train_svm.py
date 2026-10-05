import time
from itertools import product
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from common import compute_metrics, load_config, load_splits, save_report, write_predictions


def build_pipeline(ngram_range, min_df, C, seed):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=tuple(ngram_range),
            min_df=min_df,
            sublinear_tf=True,
            norm="l2",
        )),
        ("svm", LinearSVC(C=C, loss="squared_hinge", penalty="l2", random_state=seed)),
    ])


def preference(entry):
    low, high = entry["ngram_range"]
    return (round(entry["val_macro_f1"], 4), -(high - low), -entry["C"], entry["min_df"])


def top_features(pipeline, n):
    names = pipeline.named_steps["tfidf"].get_feature_names_out()
    weights = pipeline.named_steps["svm"].coef_[0]
    order = np.argsort(weights)
    positive = [{"feature": names[i], "weight": float(weights[i])} for i in order[::-1][:n]]
    negative = [{"feature": names[i], "weight": float(weights[i])} for i in order[:n]]
    return {"positive": positive, "negative": negative}


def main():
    cfg = load_config()
    svm_cfg = cfg["svm"]
    splits = load_splits(cfg)
    train, val = splits["train"], splits["val"]

    grid = []
    start = time.time()
    for ngram_range, min_df, C in product(svm_cfg["ngram_ranges"], svm_cfg["min_df"], svm_cfg["C"]):
        pipeline = build_pipeline(ngram_range, min_df, C, cfg["seed"])
        pipeline.fit(train["text"], train["label"])
        val_f1 = float(f1_score(val["label"], pipeline.predict(val["text"]), average="macro"))
        entry = {"ngram_range": ngram_range, "min_df": min_df, "C": C, "val_macro_f1": val_f1,
                 "n_features": int(len(pipeline.named_steps["tfidf"].vocabulary_))}
        grid.append(entry)
    grid_seconds = time.time() - start
    best = max(grid, key=preference)

    model = build_pipeline(best["ngram_range"], best["min_df"], best["C"], cfg["seed"])
    model.fit(train["text"], train["label"])
    model_path = Path(cfg["paths"]["models"]) / "svm.joblib"
    joblib.dump(model, model_path)

    report = {
        "model": "svm",
        "best_params": {k: best[k] for k in ("ngram_range", "min_df", "C")},
        "best_val_macro_f1": best["val_macro_f1"],
        "n_features": best["n_features"],
        "grid_size": len(grid),
        "grid_seconds": round(grid_seconds, 2),
        "metrics": {},
        "predictions": {},
        "model_path": str(model_path),
        "top_features": top_features(model, svm_cfg["top_features"]),
        "grid": grid,
    }
    for name in ("val", "test"):
        df = splits[name]
        y_pred = model.predict(df["text"])
        scores = model.decision_function(df["text"])
        report["metrics"][name] = compute_metrics(df["label"], y_pred)
        report["predictions"][name] = write_predictions(cfg, "svm", name, df, y_pred, scores)

    save_report(cfg, "03_train_svm", report)


if __name__ == "__main__":
    main()
