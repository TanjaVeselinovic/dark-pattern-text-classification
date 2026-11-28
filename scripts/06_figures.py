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
COLORS = {"words": "#1d4ed8", "tokens": "#b45309", "loss": "#b45309", "f1": "#1d4ed8", "svm": "#b45309", "xlmr": "#1d4ed8",
          "rule": "#6b7280", "muted": "#9ca3af"}
NAMES = {"baseline": "naivni", "svm": "TF-IDF + SVM", "xlmr": "XLM-RoBERTa"}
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


def comma(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


def figure_digits(cfg, evaluation, out_dir):
    shortcut = evaluation["digit_shortcut"]
    totals = {key: sum(part[key] for part in shortcut["counts"].values()) for key in next(iter(shortcut["counts"].values()))}
    compared = cfg["evaluation"]["comparison"]

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 3.1), gridspec_kw={"width_ratios": [1, 1.35]})
    classes = ["sa obrascem (1)", "bez obrasca (0)"]
    with_digit = [totals["positive_with_digit"], totals["negative_with_digit"]]
    without_digit = [totals["positive_without_digit"], totals["negative_without_digit"]]
    axes[0].bar(classes, with_digit, color=COLORS["xlmr"], label="sadrži cifru", width=0.55)
    axes[0].bar(classes, without_digit, bottom=with_digit, color=COLORS["muted"], label="ne sadrži cifru", width=0.55)
    for x, (a, b) in enumerate(zip(with_digit, without_digit)):
        axes[0].text(x, a / 2 if a else 25, str(a), ha="center", va="center" if a else "bottom", color="white" if a else "#333333")
        axes[0].text(x, a + b / 2, str(b), ha="center", va="center", color="white")
    axes[0].set_ylabel("Broj primjera")
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, fontsize=8)

    labels = ["pravilo\n„sadrži cifru”"] + [NAMES[name].replace(" + ", "\n+ ") for name in compared]
    whole = [shortcut["rule_text_contains_digit"]["macro_f1"]] + [evaluation["metrics"]["test"][name]["macro_f1"] for name in compared]
    rest = [None] + [shortcut["metrics_without_digit"][name]["macro_f1"] for name in compared]
    positions = np.arange(len(labels))
    axes[1].bar(positions[:1], whole[:1], width=0.36, color=COLORS["rule"])
    axes[1].bar(positions[1:] - 0.19, whole[1:], width=0.36, color=COLORS["xlmr"], label="cio testni skup")
    axes[1].bar(positions[1:] + 0.19, rest[1:], width=0.36, color=COLORS["muted"], label="primjeri bez cifre")
    axes[1].text(0, whole[0] + 0.004, comma(whole[0]), ha="center", va="bottom")
    for x, a, b in zip(positions[1:], whole[1:], rest[1:]):
        axes[1].text(x - 0.19, a + 0.004, comma(a), ha="center", va="bottom")
        axes[1].text(x + 0.19, b + 0.004, comma(b), ha="center", va="bottom")
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(0.75, 1.0)
    axes[1].set_ylabel("Makro-F1 na testnom skupu")
    axes[1].yaxis.set_major_formatter(COMMA)
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=2, fontsize=8)
    fig.tight_layout()
    path = out_dir / "slika-5-1.png"
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return str(path)


def figure_intervals(cfg, evaluation, stability, out_dir):
    reference, model = cfg["evaluation"]["comparison"]
    runs = stability["runs"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 3.3), gridspec_kw={"width_ratios": [1, 1.25]})

    for y, name in ((1, reference), (0, model)):
        entry = evaluation["bootstrap"][name]
        low, high = entry["ci95"]
        axes[0].plot([low, high], [y, y], color=COLORS[name], linewidth=2.2, solid_capstyle="butt")
        axes[0].plot(entry["macro_f1"], y, "o", color=COLORS[name], markersize=7)
        axes[0].text(entry["macro_f1"], y + 0.16, comma(entry["macro_f1"]), ha="center", va="bottom")
    others = [run["test"]["macro_f1"] for run in runs if not run["primary"]]
    axes[0].plot(others, [-0.28] * len(others), "o", color=COLORS[model], markersize=5, markerfacecolor="white")
    axes[0].text(min(others) - 0.004, -0.28, "ostala sjemena", ha="right", va="center", fontsize=7.5, color="#444444")
    axes[0].text(cfg["evaluation"]["min_macro_f1"] + 0.003, 1.5, "prag za H1", ha="left", va="center", fontsize=7.5, color="#444444")
    axes[0].axvline(cfg["evaluation"]["min_macro_f1"], color="#333333", linewidth=1, linestyle="--")
    axes[0].set_yticks([1, 0])
    axes[0].set_yticklabels([NAMES[reference].replace(" + ", "\n+ "), NAMES[model] + "\n(sjeme " + str(cfg["seed"]) + ")"])
    axes[0].set_ylim(-0.7, 1.6)
    axes[0].set_xlim(0.84, 1.0)
    axes[0].set_xlabel("Makro-F1 i 95 % interval")
    axes[0].xaxis.set_major_formatter(COMMA)

    rows = [(f"sjeme {run['seed']}" + (" (glavno)" if run["primary"] else ""), run["versus_reference"]) for run in runs]
    rows.append(("prosjek pet pokretanja", stability["summary"]["mean_over_runs_versus_reference"]))
    for index, (label, entry) in enumerate(rows):
        y = len(rows) - 1 - index
        last = index == len(rows) - 1
        color = "#111111" if last else COLORS[model]
        low, high = entry["ci95"]
        axes[1].plot([low, high], [y, y], color=color, linewidth=2.2 if last else 1.8, solid_capstyle="butt")
        axes[1].plot(entry["difference"], y, "D" if last else "o", color=color, markersize=6)
    axes[1].axvline(0, color="#333333", linewidth=1, linestyle="--")
    axes[1].set_yticks(range(len(rows) - 1, -1, -1))
    axes[1].set_yticklabels([label for label, _ in rows])
    axes[1].set_ylim(-0.6, len(rows) - 0.4)
    axes[1].set_xlabel(f"Razlika makro-F1 prema {NAMES[reference]}")
    axes[1].xaxis.set_major_formatter(COMMA)
    fig.tight_layout()
    path = out_dir / "slika-5-2.png"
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

    evaluation, evaluation_path = latest_report(cfg, "05_evaluate")
    stability, stability_path = latest_report(cfg, "08_seed_stability")
    digits_path = figure_digits(cfg, evaluation, out_dir)
    intervals_path = figure_intervals(cfg, evaluation, stability, out_dir)

    save_report(cfg, "06_figures", {
        "source_report": xlmr_path,
        "source_reports": {"evaluation": evaluation_path, "stability": stability_path},
        "figures": {
            "slika_3_1": lengths_path,
            "slika_4_1": training_path,
            "slika_5_1": digits_path,
            "slika_5_2": intervals_path,
        },
        "lengths_all_examples": lengths,
    })


if __name__ == "__main__":
    main()
