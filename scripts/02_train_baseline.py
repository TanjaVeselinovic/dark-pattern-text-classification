import numpy as np
from sklearn.dummy import DummyClassifier

from common import compute_metrics, load_config, load_splits, save_report, write_predictions


def main():
    cfg = load_config()
    splits = load_splits(cfg)
    train = splits["train"]

    model = DummyClassifier(strategy=cfg["baseline"]["strategy"], random_state=cfg["seed"])
    model.fit(train["text"], train["label"])
    majority_class = int(model.classes_[np.argmax(model.class_prior_)])

    report = {
        "model": "baseline",
        "majority_class": majority_class,
        "train_class_counts": train["label"].value_counts().sort_index().to_dict(),
        "metrics": {},
        "predictions": {},
    }
    for name in ("val", "test"):
        df = splits[name]
        y_pred = model.predict(df["text"])
        scores = model.predict_proba(df["text"])[:, 1]
        report["metrics"][name] = compute_metrics(df["label"], y_pred)
        report["predictions"][name] = write_predictions(cfg, "baseline", name, df, y_pred, scores)

    save_report(cfg, "02_train_baseline", report)


if __name__ == "__main__":
    main()
