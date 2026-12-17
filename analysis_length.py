"""F1 of a trained model on validation, bucketed by document length and by entity position.

Run (CPU): CUDA_VISIBLE_DEVICES= uv run python analysis_length.py mmbert-ner-output/<run>
Scores each doc under two eval conditions: truncated at 256 tokens (as eval_minimal) and full length.
"""

from __future__ import annotations

import collections
import sys

import torch
from seqeval.metrics.sequence_labeling import get_entities
from transformers import AutoModelForTokenClassification, AutoTokenizer

from train_minimal import load_train_validation

LENGTH_BUCKETS = [(0, 256), (257, 384), (385, 512), (513, 10_000)]
POSITION_BUCKETS = [(0, 255), (256, 511), (512, 10_000)]


def predict(model, tokenizer, words: list[str], max_length: int) -> tuple[list[str], list[int]]:
    """Return per-word predicted tags for words that survive truncation, plus each word's first-token position."""
    enc = tokenizer(words, is_split_into_words=True, truncation=True, max_length=max_length, return_tensors="pt")
    with torch.no_grad():
        pred_ids = model(**enc).logits[0].argmax(-1).tolist()
    tags, positions, previous = [], [], None
    for pos, word_id in enumerate(enc.word_ids(0)):
        if word_id is not None and word_id != previous:
            tags.append(model.config.id2label[pred_ids[pos]])
            positions.append(pos)
        previous = word_id
    return tags, positions


def prf(tp: int, n_pred: int, n_gold: int) -> str:
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return f"P {p:.3f}  R {r:.3f}  F1 {f:.3f}"


def main() -> None:
    model_dir = sys.argv[1]
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir, attn_implementation="eager").eval()
    validation = load_train_validation()["validation"]

    for max_length in (256, 2048):
        by_len = collections.defaultdict(lambda: [0, 0, 0, 0, collections.Counter()])  # tp, pred, gold, docs, langs
        by_pos = collections.defaultdict(lambda: [0, 0, 0])
        for row in validation:
            n_tokens = len(tokenizer(row["text_split"], is_split_into_words=True)["input_ids"])
            pred, positions = predict(model, tokenizer, row["text_split"], max_length)
            gold = row["ner_labels"][: len(pred)]  # words past truncation are unscored, as in eval_minimal
            gold_ents = {(t, s, e) for t, s, e in get_entities(gold)}
            pred_ents = {(t, s, e) for t, s, e in get_entities(pred)}
            tp = gold_ents & pred_ents

            bucket = next(b for b in LENGTH_BUCKETS if b[0] <= n_tokens <= b[1])
            stats = by_len[bucket]
            stats[0] += len(tp); stats[1] += len(pred_ents); stats[2] += len(gold_ents); stats[3] += 1
            stats[4][row["language"]] += 1

            for ents, idx in ((tp, 0), (pred_ents, 1), (gold_ents, 2)):
                for _, start, _ in ents:
                    pos_bucket = next(b for b in POSITION_BUCKETS if b[0] <= positions[start] <= b[1])
                    by_pos[pos_bucket][idx] += 1

        print(f"\n=== eval truncated at {max_length} tokens ===")
        print("by doc length (subword tokens):")
        for bucket in LENGTH_BUCKETS:
            tp, n_pred, n_gold, docs, langs = by_len[bucket]
            en = langs["en"] / docs if docs else 0
            print(f"  {bucket[0]:>4}-{bucket[1]:<5} docs {docs:3d}  gold ents {n_gold:4d}  {prf(tp, n_pred, n_gold)}  (en {en:.0%})")
        print("by entity start position (token index):")
        for bucket in POSITION_BUCKETS:
            tp, n_pred, n_gold = by_pos[bucket]
            if n_gold or n_pred:
                print(f"  {bucket[0]:>4}-{bucket[1]:<5} gold ents {n_gold:4d}  {prf(tp, n_pred, n_gold)}")
        totals = [sum(v[i] for v in by_len.values()) for i in range(3)]
        print(f"  overall: {prf(*totals)}")


if __name__ == "__main__":
    main()
