import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import compute_metrics, load_config, load_splits, save_report, write_predictions


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def token_lengths(tokenizer, texts):
    return np.array([len(ids) for ids in tokenizer(list(texts))["input_ids"]])


def choose_max_length(lengths, coverage, multiple):
    covering = np.percentile(lengths, coverage * 100)
    return int(math.ceil(covering / multiple) * multiple)


def describe_lengths(lengths, max_length):
    return {
        "median": float(np.median(lengths)),
        "mean": round(float(lengths.mean()), 2),
        "p95": float(np.percentile(lengths, 95)),
        "p99": float(np.percentile(lengths, 99)),
        "max": int(lengths.max()),
        "truncated": int((lengths > max_length).sum()),
        "truncated_share": round(float((lengths > max_length).mean()), 4),
    }


def make_loader(tokenizer, df, max_length, batch_size, shuffle, seed):
    encoded = tokenizer(
        list(df["text"]),
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    labels = torch.tensor(df["label"].values)
    dataset = TensorDataset(encoded["input_ids"], encoded["attention_mask"], labels)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def build_model(xcfg, device, steps_per_epoch):
    model = AutoModelForSequenceClassification.from_pretrained(xcfg["model_name"], num_labels=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=xcfg["learning_rate"], weight_decay=xcfg["weight_decay"])
    total_steps = steps_per_epoch * xcfg["max_epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(xcfg["warmup_ratio"] * total_steps), total_steps)
    return model, optimizer, scheduler


def train_one_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    losses = []
    for input_ids, attention_mask, labels in loader:
        output = model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            labels=labels.to(device),
        )
        output.loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        losses.append(output.loss.item())
    return float(np.mean(losses))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, scores = [], []
    for input_ids, attention_mask, _ in loader:
        logits = model(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)).logits
        scores.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
    return np.array(preds), np.array(scores)


def fit(model, loaders, val_labels, optimizer, scheduler, device, xcfg):
    history = []
    best_f1, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, xcfg["max_epochs"] + 1):
        started = time.time()
        train_loss = train_one_epoch(model, loaders["train"], optimizer, scheduler, device)
        val_pred, _ = predict(model, loaders["val"], device)
        val_f1 = compute_metrics(val_labels, val_pred)["macro_f1"]
        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_macro_f1": round(val_f1, 4),
            "seconds": round(time.time() - started, 1),
        })
        print(history[-1])
        if val_f1 > best_f1:
            best_f1, best_epoch = val_f1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= xcfg["patience"]:
            break
    model.load_state_dict(best_state)
    return history, best_epoch


def main():
    cfg = load_config()
    set_seed(cfg["seed"])
    device = pick_device()
    xcfg = cfg["xlmr"]
    splits = load_splits(cfg)

    tokenizer = AutoTokenizer.from_pretrained(xcfg["model_name"])
    lengths = {name: token_lengths(tokenizer, df["text"]) for name, df in splits.items()}
    max_length = choose_max_length(lengths["train"], xcfg["length_coverage"], xcfg["length_multiple"])
    loaders = {
        name: make_loader(tokenizer, df, max_length, xcfg["batch_size"], name == "train", cfg["seed"])
        for name, df in splits.items()
    }

    model, optimizer, scheduler = build_model(xcfg, device, len(loaders["train"]))
    started = time.time()
    history, best_epoch = fit(model, loaders, splits["val"]["label"], optimizer, scheduler, device, xcfg)
    total_seconds = round(time.time() - started, 1)

    model_dir = Path(cfg["paths"]["models"]) / "xlmr"
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    report = {
        "model": "xlmr",
        "device": str(device),
        "max_length": max_length,
        "token_lengths": {name: describe_lengths(l, max_length) for name, l in lengths.items()},
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "total_seconds": total_seconds,
        "history": history,
        "model_dir": str(model_dir),
        "metrics": {},
        "predictions": {},
    }
    for name in ("val", "test"):
        df = splits[name]
        y_pred, scores = predict(model, loaders[name], device)
        report["metrics"][name] = compute_metrics(df["label"], y_pred)
        report["predictions"][name] = write_predictions(cfg, "xlmr", name, df, y_pred, scores)

    save_report(cfg, "04_train_xlmr", report)


if __name__ == "__main__":
    main()
