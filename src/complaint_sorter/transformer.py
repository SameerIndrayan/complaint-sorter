"""fine tune a small bert (4 layers, 256 hidden) on cpu for the product class and score it like the baseline"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from complaint_sorter.clean import clean_text
from complaint_sorter.evaluate import summarize, top_k_accuracy
from complaint_sorter.labels import CLASSES
from complaint_sorter.run import DEFAULT_DATA, format_table, load_extract
from complaint_sorter.split import WINDOWS, describe, time_split

BASE_MODEL = "google/bert_uncased_L-4_H-256_A-4"
BASE_REVISION = "43ca9bbcdffc2f4220d09f6e4fc48c28bfffeede"  # refs/pr/2 on the hub, same weights as main but as model.safetensors
DEFAULT_OUT = "artifacts/bert_product"
DEFAULT_RESULTS = "docs/results/bert_product.json"
DEFAULT_CACHE = "artifacts/hf_cache"  # downloads stay inside the project


def set_seed(seed: int) -> None:
    """same seed for python numpy and torch so a rerun gives the same model"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def cap_per_class(df: pd.DataFrame, cap: int, label: str = "product_class", seed: int = 0) -> pd.DataFrame:
    """at most cap rows per class, drawn at random with a fixed seed, classes smaller than cap keep every row"""
    if cap <= 0:
        raise ValueError(f"cap must be positive, got {cap}")
    parts = [g.sample(n=min(cap, len(g)), random_state=seed) for _, g in df.groupby(label, sort=True)]
    return pd.concat(parts).sort_values("date_received", kind="stable").reset_index(drop=True)  # back in time order, groupby shuffled it


def batches(n: int, size: int) -> list[range]:
    """index ranges of at most size covering 0..n"""
    return [range(i, min(i + size, n)) for i in range(0, n, size)]


class BertClassifier:
    """tokenizer plus sequence classifier with the same top_k shape as TfidfBaseline"""

    def __init__(self, model, tokenizer, max_length: int = 256):
        self.model = model
        self.tokenizer = tokenizer
        self.max_length = max_length

    @classmethod
    def from_pretrained(cls, name: str, classes: Sequence[str], max_length: int = 256, revision: str | None = None,
                        cache_dir: str | None = None) -> "BertClassifier":
        """pretrained encoder with a fresh classification head over classes"""
        kw = {"revision": revision, "cache_dir": cache_dir}
        tok = AutoTokenizer.from_pretrained(name, **kw)
        model = AutoModelForSequenceClassification.from_pretrained(
            name, num_labels=len(classes), id2label=dict(enumerate(classes)),
            label2id={c: i for i, c in enumerate(classes)}, **kw)  # the head is new and random, the encoder is pretrained
        return cls(model, tok, max_length)

    @property
    def classes(self) -> list[str]:
        id2label = self.model.config.id2label
        return [id2label[i] for i in range(len(id2label))]

    def encode(self, texts: Sequence[str]) -> dict:
        """token ids cut to max_length, padded to the longest text in the batch"""
        return self.tokenizer(list(texts), truncation=True, max_length=self.max_length, padding=True,
                              return_tensors="pt")

    @torch.no_grad()
    def predict_proba(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        self.model.eval()  # no dropout at predict time
        texts = list(texts)
        order = np.argsort([len(t) for t in texts], kind="stable")  # similar lengths together means less padding
        out = np.zeros((len(texts), len(self.classes)), dtype=np.float64)
        for r in batches(len(texts), batch_size):
            idx = order[r.start:r.stop]
            logits = self.model(**self.encode([texts[i] for i in idx])).logits
            out[idx] = torch.softmax(logits.double(), dim=-1).numpy()  # back to the original row order
        return out

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        cls = np.array(self.classes)
        return cls[self.predict_proba(texts).argmax(axis=1)]

    def top_k(self, texts: Sequence[str], k: int = 3) -> list[list[tuple[str, float]]]:
        """k most likely classes per text, highest first"""
        proba = self.predict_proba(texts)
        order = np.argsort(-proba, axis=1)[:, :k]
        cls = self.classes
        return [[(cls[j], float(row[j])) for j in idx] for row, idx in zip(proba, order)]

    def save(self, path: str | Path) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path)  # config keeps id2label so the class order comes back on load
        self.tokenizer.save_pretrained(path)
        (Path(path) / "complaint_sorter.json").write_text(json.dumps({"max_length": self.max_length}) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "BertClassifier":
        extra = json.loads((Path(path) / "complaint_sorter.json").read_text())
        return cls(AutoModelForSequenceClassification.from_pretrained(path), AutoTokenizer.from_pretrained(path),
                   extra["max_length"])


def evaluate_model(model: BertClassifier, texts: list[str], truth: list[str]) -> dict:
    """same summary as the baseline: per class scores, confusion matrix and top-3 accuracy"""
    ranked = [[c for c, _ in row] for row in model.top_k(texts, k=3)]
    out = summarize(truth, [r[0] for r in ranked], CLASSES)
    out["top3_accuracy"] = top_k_accuracy(truth, ranked, 3)
    return out


def fine_tune(model: BertClassifier, texts: Sequence[str], labels: Sequence[str], epochs: int = 4,
              batch_size: int = 32, lr: float = 1e-4, warmup: float = 0.1, seed: int = 0,
              val: tuple[Sequence[str], Sequence[str]] | None = None, log=print) -> dict:
    """plain adamw loop with linear warmup and decay, keeps the epoch with the best val macro f1 if val is given"""
    set_seed(seed)
    label2id = {c: i for i, c in enumerate(model.classes)}
    y = torch.tensor([label2id[c] for c in labels])  # unknown label raises a keyerror on purpose
    texts = list(texts)
    steps = epochs * len(batches(len(texts), batch_size))
    opt = torch.optim.AdamW(model.model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(warmup * steps), steps)  # ramp up then linear down to 0
    gen = torch.Generator().manual_seed(seed)  # own generator so the shuffle order only depends on seed
    history, best, best_state = [], -1.0, None
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.model.train()  # dropout on
        perm = torch.randperm(len(texts), generator=gen).tolist()
        total = 0.0
        for r in batches(len(texts), batch_size):
            idx = perm[r.start:r.stop]
            out = model.model(**model.encode([texts[i] for i in idx]), labels=y[idx])  # cross entropy over the classes
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)  # guards against one bad batch
            opt.step()
            sched.step()
            opt.zero_grad()
            total += out.loss.item() * len(idx)
        row = {"epoch": epoch, "train_loss": total / len(texts), "seconds": time.perf_counter() - t0}
        if val is not None:
            pred = model.predict(val[0])
            row["val_macro_f1"] = summarize(list(val[1]), list(pred), model.classes)["macro_f1"]
            if row["val_macro_f1"] > best:
                best = row["val_macro_f1"]
                best_state = {k: v.detach().clone() for k, v in model.model.state_dict().items()}  # copy, training keeps changing the tensors
        history.append(row)
        log(f"epoch {epoch} loss {row['train_loss']:.4f} val macro f1 {row.get('val_macro_f1', float('nan')):.4f} "
            f"{row['seconds']:.0f}s")
    train_seconds = time.perf_counter() - t0  # includes the val passes used to pick the epoch
    best_epoch = epochs
    if best_state is not None:
        model.model.load_state_dict(best_state)
        best_epoch = max(history, key=lambda h: h["val_macro_f1"])["epoch"]
    return {"history": history, "best_epoch": best_epoch, "train_seconds": train_seconds}


def train_and_evaluate(df: pd.DataFrame, model: BertClassifier, mode: str = "mask", cap: int = 1000,
                       epochs: int = 4, batch_size: int = 32, lr: float = 1e-4, seed: int = 0, log=print) -> dict:
    """cap the train window per class, fine tune, pick the epoch on val, score val and test"""
    df = df.assign(text=[clean_text(t, mode) for t in df["narrative"]])
    parts = time_split(df, WINDOWS)
    train = cap_per_class(parts["train"], cap, seed=seed)
    fit = fine_tune(model, train["text"].tolist(), train["product_class"].tolist(), epochs=epochs,
                    batch_size=batch_size, lr=lr, seed=seed,
                    val=(parts["val"]["text"].tolist(), parts["val"]["product_class"].tolist()), log=log)
    result = {
        "model": "bert_small",
        "target": "product_class",
        "redaction_mode": mode,
        "max_length": model.max_length,
        "cap_per_class": cap,
        "train_rows_used": int(len(train)),
        "epochs": epochs,
        "best_epoch": fit["best_epoch"],
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
        "split": describe(parts),
        "train_seconds": fit["train_seconds"],
        "history": fit["history"],
    }
    for name in ("val", "test"):
        part = parts[name]
        t0 = time.perf_counter()
        result[name] = evaluate_model(model, part["text"].tolist(), part["product_class"].tolist())
        result[name]["predict_seconds"] = time.perf_counter() - t0  # whole window in batches of 64, bench does per complaint latency later
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--mode", default="mask", choices=["keep", "mask", "drop"])
    ap.add_argument("--base", default=BASE_MODEL, help="hub name or a local folder with a model and tokenizer")
    ap.add_argument("--revision", default=BASE_REVISION, help="hub commit, ignored for a local folder")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--cap", type=int, default=1000, help="most train rows per class, the extract has 840 so it keeps all")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="torch cpu threads, 0 leaves the torch default")
    ap.add_argument("--model-out", default=DEFAULT_OUT)
    ap.add_argument("--results", default=DEFAULT_RESULTS)
    args = ap.parse_args(argv)

    if args.threads:
        torch.set_num_threads(args.threads)
    local = Path(args.base).is_dir()
    model = BertClassifier.from_pretrained(args.base, CLASSES, args.max_length,
                                           revision=None if local else args.revision,
                                           cache_dir=None if local else args.cache_dir)
    df = load_extract(args.data)
    result = train_and_evaluate(df, model, args.mode, args.cap, args.epochs, args.batch_size, args.lr, args.seed)
    result["base_model"] = args.base
    result["base_revision"] = None if local else args.revision
    result["data"] = args.data
    result["machine"] = {"python": platform.python_version(), "torch": torch.__version__, "system": platform.system(),
                         "arch": platform.machine(), "cpus": os.cpu_count(), "torch_threads": torch.get_num_threads()}
    model.save(args.model_out)
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.results).write_text(json.dumps(result, indent=2) + "\n")
    print(format_table(result))
    print(f"test accuracy {result['test']['accuracy']:.3f} top-3 {result['test']['top3_accuracy']:.3f} "
          f"train {result['train_seconds']:.1f}s best epoch {result['best_epoch']}")


if __name__ == "__main__":
    main()
