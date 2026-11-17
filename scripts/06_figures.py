import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from common import load_config, load_splits, save_report

matplotlib.use("Agg")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
})
COLORS = {"words": "#1d4ed8", "tokens": "#b45309", "loss": "#b45309", "f1": "#1d4ed8"}
WIDTH_IN = 7.6
DPI = 200
COMMA = FuncFormatter(lambda value, _: f"{value:.2f}".replace(".", ","))


def latest_report(cfg, prefix):
    path = sorted(Path(cfg["paths"]["results"]).glob(f"{prefix}_*.json"))[-1]
    with open(path, encoding="utf-8") as f:
        return json.load(f), str(path)


def describe(values):
    return {
        "median": float(np.median(values)),
        "mean": round(float(np.mean(values)), 2),
        "p95": round(float(np.percentile(values, 95)), 1),
        "max": int(np.max(values)),
    }


def figure_lengths(cfg, texts, out_dir):
    tokenizer = AutoTokenizer.from_pretrained(cfg["xlmr"]["model_name"])
    words = np.array([len(t.split()) for t in texts])
    tokens = np.array([len(ids) for ids in tokenizer(list(texts))["input_ids"]])
    max_length = cfg["figures"]["length_axis_max"]

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 2.9), sharey=True)
    for ax, values, key, label in (
        (axes[0], words, "words", "Riječi"),
        (axes[1], tokens, "tokens", "XLM-R tokeni"),
    ):
        clipped = np.minimum(values, max_length)
        ax.hist(clipped, bins=np.arange(0, max_length + 2, 2), color=COLORS[key], edgecolor="white", linewidth=0.4)
        ax.axvline(np.median(values), color="#333333", linewidth=1, linestyle="--")
        ax.text(np.median(values) + 1, ax.get_ylim()[1] * 0.95, f"medijana {np.median(values):.0f}", va="top")
        ax.set_xlabel(label)
        ax.set_xlim(0, max_length + 2)
    axes[0].set_ylabel("Broj elemenata")
    fig.tight_layout()
    fig.text(0.99, 0.01, f"dužine ≥ {max_length} sabrane u posljednji stubac", ha="right", va="bottom", fontsize=7, color="#666666")
    path = out_dir / "slika-3-1.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return str(path), {"words": describe(words), "tokens": describe(tokens), "n": int(len(texts))}


def figure_training(cfg, history, best_epoch, out_dir):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH_IN, 4.2), sharex=True)
    axes[0].plot(epochs, [h["train_loss"] for h in history], color=COLORS["loss"], marker="o", markersize=4, linewidth=1.6)
    axes[0].set_ylabel("Gubitak na treningu")
    axes[1].plot(epochs, [h["val_macro_f1"] for h in history], color=COLORS["f1"], marker="o", markersize=4, linewidth=1.6)
    axes[1].set_ylabel("Makro-F1 (validacija)")
    axes[1].yaxis.set_major_formatter(COMMA)
    axes[0].yaxis.set_major_formatter(COMMA)
    axes[1].set_xlabel("Epoha")
    axes[1].set_xticks(epochs)
    for ax in axes:
        ax.axvline(best_epoch, color="#333333", linewidth=1, linestyle="--")
    best = next(h for h in history if h["epoch"] == best_epoch)
    axes[1].text(
        best_epoch + 0.15,
        min(h["val_macro_f1"] for h in history),
        f"najbolja epoha {best_epoch}: {best['val_macro_f1']:.3f}".replace(".", ","),
        ha="left",
        va="bottom",
    )
    fig.tight_layout()
    path = out_dir / "slika-4-1.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return str(path)


def main():
    cfg = load_config()
    out_dir = Path(cfg["paths"]["figures"])
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = load_splits(cfg)
    texts = pd.concat(splits.values())["text"]

    lengths_path, lengths = figure_lengths(cfg, texts, out_dir)
    xlmr_report, xlmr_path = latest_report(cfg, "04_train_xlmr")
    training_path = figure_training(cfg, xlmr_report["history"], xlmr_report["best_epoch"], out_dir)

    save_report(cfg, "06_figures", {
        "source_report": xlmr_path,
        "figures": {"slika_3_1": lengths_path, "slika_4_1": training_path},
        "lengths_all_examples": lengths,
    })


if __name__ == "__main__":
    main()
