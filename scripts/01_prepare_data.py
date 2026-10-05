import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import GroupShuffleSplit


def load_config(path="config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def normalize_text(text):
    text = unicodedata.normalize("NFC", str(text))
    return re.sub(r"\s+", " ", text).strip()


def positive_rate(df):
    return float(df["label"].mean())


def split_by_page(df, test_size, val_size, seed):
    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    rest_idx, test_idx = next(outer.split(df, groups=df["page_id"]))
    rest = df.iloc[rest_idx]
    inner = GroupShuffleSplit(n_splits=1, test_size=val_size / (1 - test_size), random_state=seed)
    train_idx, val_idx = next(inner.split(rest, groups=rest["page_id"]))
    return rest.iloc[train_idx], rest.iloc[val_idx], df.iloc[test_idx]


def main():
    cfg = load_config()
    paths = cfg["paths"]
    split_cfg = cfg["split"]

    df = pd.read_csv(paths["raw"], sep="\t")
    df = df.rename(columns={"Pattern Category": "category"})
    n_raw = len(df)

    df["text"] = df["text"].map(normalize_text)
    df = df.drop_duplicates(subset="text", keep="first").reset_index(drop=True)
    n_duplicates = n_raw - len(df)

    overall_rate = positive_rate(df)
    seed = cfg["seed"]
    attempts = []
    while True:
        train, val, test = split_by_page(df, split_cfg["test_size"], split_cfg["val_size"], seed)
        rates = {"train": positive_rate(train), "val": positive_rate(val), "test": positive_rate(test)}
        deviation = max(abs(r - overall_rate) for r in rates.values())
        attempts.append({"seed": seed, "rates": rates, "max_deviation": deviation})
        if deviation <= split_cfg["max_positive_rate_deviation"]:
            break
        seed += 1

    parts = {"train": train, "val": val, "test": test}
    processed = Path(paths["processed"])
    for name, part in parts.items():
        part.to_csv(processed / f"{name}.tsv", sep="\t", index=False)

    word_lengths = df["text"].str.split().str.len()
    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config": cfg,
        "n_raw": n_raw,
        "n_duplicates_removed": n_duplicates,
        "n_after_dedup": len(df),
        "n_pages": int(df["page_id"].nunique()),
        "table_3_1_classes": df["label"].value_counts().sort_index().to_dict(),
        "table_3_2_categories": df.loc[df["label"] == 1, "category"].value_counts().to_dict(),
        "table_3_3_splits": {
            name: {
                "n": len(part),
                "n_pages": int(part["page_id"].nunique()),
                "positive_rate": positive_rate(part),
            }
            for name, part in parts.items()
        },
        "word_length": {
            "median": float(word_lengths.median()),
            "mean": float(word_lengths.mean()),
            "p95": float(word_lengths.quantile(0.95)),
            "max": int(word_lengths.max()),
        },
        "seed_used": seed,
        "split_attempts": attempts,
    }


    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    with open(Path(paths["results"]) / f"01_prepare_data_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    summary = {k: v for k, v in report.items() if k not in ("config", "split_attempts")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()