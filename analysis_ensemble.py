"""Upper-bound check for ensemble distillation: score the average of several models' probabilities on validation.

Run (CPU): CUDA_VISIBLE_DEVICES= uv run python analysis_ensemble.py BEST_DIR OTHER_DIRS...
Prints each single model, then ensembles of the first k models (k = 2..N), with paired doc-bootstrap Δ vs BEST_DIR.
Same tokenization/argmax pipeline as eval_minimal (logits cached by calibrate.val_logits).
"""

from __future__ import annotations

import sys

import numpy as np
from seqeval.metrics.sequence_labeling import get_entities
from transformers import AutoConfig

from calibrate import val_logits
from train import find_leaks
from train_minimal import load_train_validation


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def doc_counts(scores: np.ndarray, labels: np.ndarray, id2label: dict) -> np.ndarray:
    """Per-doc (tp, n_pred, n_gold) for argmax predictions."""
    out = []
    for p, l in zip(scores.argmax(-1), labels):
        k = l != -100
        g = set(get_entities([id2label[x] for x in l[k]]))
        q = set(get_entities([id2label[x] for x in p[k]]))
        out.append((len(g & q), len(q), len(g)))
    return np.array(out)


def f1(c: np.ndarray) -> float:
    tp, n_pred, n_gold = c.sum(0)
    return 2 * tp / (n_pred + n_gold)


def paired_delta(a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = np.array([f1(b[i]) - f1(a[i]) for i in idx])
    return f"{f1(b) - f1(a):+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}] P(Δ>0) {(d > 0).mean():.2f}"


def main() -> None:
    dirs = sys.argv[1:]
    data = load_train_validation()
    leaks, _ = find_leaks(data["train"], data["validation"])
    clean = np.array([i not in leaks for i in range(len(data["validation"]))])
    id2label = AutoConfig.from_pretrained(dirs[0]).id2label
    probs, labels = [], None
    for d in dirs:
        assert AutoConfig.from_pretrained(d).id2label == id2label, f"label order differs: {d}"
        logits, labels = val_logits(d, data["validation"])
        probs.append(softmax(logits.astype(np.float64)))

    base = doc_counts(probs[0], labels, id2label)
    print("single models:")
    for d, p in zip(dirs, probs):
        c = doc_counts(p, labels, id2label)
        print(f"  all {f1(c):.4f}  clean {f1(c[clean]):.4f}  {d}")
    print(f"ensembles of the first k models (mean probability), Δ vs {dirs[0]}:")
    for k in range(2, len(dirs) + 1):
        c = doc_counts(np.mean(probs[:k], axis=0), labels, id2label)
        print(f"  k={k}  all {f1(c):.4f}  clean {f1(c[clean]):.4f}   Δ all {paired_delta(base, c)}   Δ clean {paired_delta(base[clean], c[clean])}")


if __name__ == "__main__":
    main()
