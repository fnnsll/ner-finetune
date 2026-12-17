"""Score saved models on validation with leakage split and bootstrap confidence intervals.

Usage: uv run python score.py BASELINE_DIR [OTHER_DIR ...] [--max-length 256] [--split test]

Predictions follow eval_minimal.py exactly (same alignment, batching, argmax, seqeval entities).
Reports F1 on all validation docs, on "clean" docs (no train near-duplicate) and on leaked docs,
with 95% bootstrap CIs over documents, plus paired bootstrap differences vs the first model.
--split test scores the on-disk test split instead (leakage measured against the full train split).
Per-doc counts are cached in each model dir as val_doc_counts_<max_length>.json (test_doc_counts_... for test) (recomputed if the weights are newer).
"""

from __future__ import annotations

import argparse
import json
import os
from functools import partial

import numpy as np
from datasets import Dataset, concatenate_datasets
from seqeval.metrics.sequence_labeling import get_entities
from transformers import AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification, Trainer

from train import find_leaks
from train_minimal import DATA_DIR, load_train_validation, tokenize_and_align_labels

N_BOOT = 2000


def doc_counts(model_dir: str, validation, max_length: int, prefix: str = "val") -> np.ndarray:
    """Per-doc [true positives, predicted entities, gold entities], as seqeval counts them."""
    cache = f"{model_dir}/{prefix}_doc_counts_{max_length}.json"
    weights = f"{model_dir}/model.safetensors"
    # Reuse the cache only if it is newer than the weights (a dir can be overwritten, e.g. by reproduce.sh).
    if os.path.exists(cache) and not (os.path.exists(weights) and os.path.getmtime(weights) > os.path.getmtime(cache)):
        return np.array(json.load(open(cache)))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir, attn_implementation="eager")
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    tokenized = validation.map(
        partial(tokenize_and_align_labels, tokenizer=tokenizer, label2id={l: i for i, l in enumerate(labels)}, max_length=max_length),
        batched=True,
        remove_columns=validation.column_names,
    )
    out = Trainer(model=model, data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer)).predict(tokenized)
    counts = []
    for pred_row, label_row in zip(out.predictions.argmax(-1), out.label_ids):
        keep = label_row != -100
        gold = set(get_entities([labels[i] for i in label_row[keep]]))
        pred = set(get_entities([labels[i] for i in pred_row[keep]]))
        counts.append([len(gold & pred), len(pred), len(gold)])
    json.dump(counts, open(cache, "w"))
    return np.array(counts)


def f1(c: np.ndarray) -> float:
    tp, n_pred, n_gold = c.sum(0)
    return 2 * tp / (n_pred + n_gold) if n_pred + n_gold else 0.0


def boot_ci(stat, idx: np.ndarray, rng) -> tuple[float, float]:
    samples = [stat(rng.choice(idx, len(idx))) for _ in range(N_BOOT)]
    return tuple(np.percentile(samples, [2.5, 97.5]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dirs", nargs="+")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()

    data = load_train_validation()
    if args.split == "test":  # held-out test: train pool = the full on-disk train split
        data = {"train": concatenate_datasets([data["train"], data["validation"]]),
                "validation": Dataset.load_from_disk(f"{DATA_DIR}/test")}
    val_leaks, _ = find_leaks(data["train"], data["validation"])
    subsets = {
        "all": np.arange(len(data["validation"])),
        "clean": np.array([i for i in range(len(data["validation"])) if i not in val_leaks]),
        "leaked": np.array(sorted(val_leaks)),
    }
    print(f"{args.split} docs: all {len(subsets['all'])}, clean {len(subsets['clean'])}, leaked {len(subsets['leaked'])}")

    counts = {d: doc_counts(d, data["validation"], args.max_length, "test" if args.split == "test" else "val") for d in args.model_dirs}
    rng = np.random.default_rng(0)
    base = args.model_dirs[0]
    for d, c in counts.items():
        print(f"\n{d}  (eval @{args.max_length})")
        for name, idx in subsets.items():
            lo, hi = boot_ci(lambda s: f1(c[s]), idx, rng)
            print(f"  {name:6s} F1 {f1(c[idx]):.4f}  95% CI [{lo:.4f}, {hi:.4f}]")
        if d != base:
            diff = lambda s: f1(c[s]) - f1(counts[base][s])
            for name in ("all", "clean"):
                idx = subsets[name]
                samples = np.array([diff(rng.choice(idx, len(idx))) for _ in range(N_BOOT)])
                print(f"  {name:5s} Δ vs first {diff(idx):+.4f}  95% CI [{np.percentile(samples, 2.5):+.4f}, "
                      f"{np.percentile(samples, 97.5):+.4f}]  P(Δ>0) {np.mean(samples > 0):.2f}")


if __name__ == "__main__":
    main()
