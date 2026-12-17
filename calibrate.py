"""Tune the classifier bias of the O tag to maximize F1, baked into the weights (argmax eval stays unchanged).

Usage:
  uv run python calibrate.py MODEL_DIR                      # report F1 vs O-offset, cross-fitted gain
  uv run python calibrate.py MODEL_DIR --apply D --out DIR  # save copy with classifier.bias[O] += D

Offsets are tuned on clean validation docs only (no train near-duplicate), see score.py.
"""

from __future__ import annotations

import argparse
import os
from functools import partial

import numpy as np
from seqeval.metrics.sequence_labeling import get_entities
from transformers import AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification, Trainer

from train import find_leaks
from train_minimal import MAX_LENGTH, load_train_validation, tokenize_and_align_labels

OFFSETS = np.round(np.arange(-3.0, 3.01, 0.1), 2)


def val_logits(model_dir: str, validation):
    """Logits and labels on validation, cached in MODEL_DIR (same pipeline as eval_minimal.py)."""
    cache = f"{model_dir}/val_logits_{MAX_LENGTH}.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        return z["logits"], z["labels"]
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir, attn_implementation="eager")
    label2id = {model.config.id2label[i]: i for i in range(model.config.num_labels)}
    tokenized = validation.map(
        partial(tokenize_and_align_labels, tokenizer=tokenizer, label2id=label2id),
        batched=True,
        remove_columns=validation.column_names,
    )
    out = Trainer(model=model, data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer)).predict(tokenized)
    np.savez_compressed(cache, logits=out.predictions, labels=out.label_ids)
    return out.predictions, out.label_ids


def doc_counts(logits, labels, id2label, o_id: int, offset: float) -> np.ndarray:
    shifted = logits.copy()
    shifted[..., o_id] += offset
    preds = shifted.argmax(-1)
    counts = []
    for p, l in zip(preds, labels):
        keep = l != -100
        gold = set(get_entities([id2label[i] for i in l[keep]]))
        pred = set(get_entities([id2label[i] for i in p[keep]]))
        counts.append([len(gold & pred), len(pred), len(gold)])
    return np.array(counts)


def f1(c: np.ndarray) -> float:
    tp, n_pred, n_gold = c.sum(0)
    return 2 * tp / (n_pred + n_gold) if n_pred + n_gold else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("--apply", type=float)
    parser.add_argument("--out")
    args = parser.parse_args()

    model = AutoModelForTokenClassification.from_pretrained(args.model_dir, attn_implementation="eager")
    id2label = model.config.id2label
    o_id = model.config.label2id["O"]

    if args.apply is not None:
        model.classifier.bias.data[o_id] += args.apply
        model.save_pretrained(args.out)
        AutoTokenizer.from_pretrained(args.model_dir).save_pretrained(args.out)
        print(f"Saved {args.out} with O bias offset {args.apply:+.2f}")
        return

    data = load_train_validation()
    leaks, _ = find_leaks(data["train"], data["validation"])
    clean = np.array([i for i in range(len(data["validation"])) if i not in leaks])
    logits, labels = val_logits(args.model_dir, data["validation"])
    grid = {o: doc_counts(logits, labels, id2label, o_id, o) for o in OFFSETS}  # per-doc counts per offset

    best = max(OFFSETS, key=lambda o: f1(grid[o][clean]))
    print(f"{args.model_dir}")
    print(f"  offset 0.0: clean F1 {f1(grid[0.0][clean]):.4f}  all F1 {f1(grid[0.0]):.4f}")
    print(f"  best {best:+.1f} (tuned on all clean): clean F1 {f1(grid[best][clean]):.4f}  all F1 {f1(grid[best]):.4f}")
    curve = "  ".join(f"{o:+.1f}:{f1(grid[o][clean]):.4f}" for o in OFFSETS if abs(o * 2 - round(o * 2)) < 1e-9 and abs(o) <= 2)
    print(f"  clean F1 by offset: {curve}")

    # Cross-fitting: tune on one random half of clean docs, score the other half; repeat over splits.
    rng = np.random.default_rng(0)
    gains, offsets = [], []
    for _ in range(50):
        perm = rng.permutation(clean)
        a, b = perm[: len(perm) // 2], perm[len(perm) // 2 :]
        for tune, test in ((a, b), (b, a)):
            o = max(OFFSETS, key=lambda o: f1(grid[o][tune]))
            gains.append(f1(grid[o][test]) - f1(grid[0.0][test]))
            offsets.append(o)
    print(f"  cross-fitted gain on held-out half: mean {np.mean(gains):+.4f}  "
          f"[{np.percentile(gains, 2.5):+.4f}, {np.percentile(gains, 97.5):+.4f}]  P(gain>0) {np.mean(np.array(gains) > 0):.2f}  "
          f"chosen offsets median {np.median(offsets):+.1f}")


if __name__ == "__main__":
    main()
