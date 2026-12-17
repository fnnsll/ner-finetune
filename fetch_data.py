"""Build data/ner_dataset from public MultiNERD (Babelscape/multinerd on the HF Hub, CC BY-NC-SA 4.0).

The original exercise data is not redistributable. This script makes a stand-in with the same schema and a
similar shape: same tag set (O, B/I-PER, B/I-ORG, B/I-LOC), ~3,424 training documents capped at 250 words.
Differences (read before comparing numbers):
  - MultiNERD is Wikipedia/Wikinews sentences with automatic labels, in 10 languages (original: 32 languages, news).
    The original per-language document counts of those 10 languages are scaled up to keep the total at 3,424.
  - Its other 12 entity types (ANIM, BIO, CEL, DIS, EVE, FOOD, INST, MEDIA, MYTH, PLANT, TIME, VEHI) become O.
  - Documents are consecutive sentences of the file (mostly article order) packed to <= 250 words, so most
    context is real but document boundaries are not.
  - The test split is real: built from MultiNERD's test split, so no sentence is shared with train.

Run: uv run python fetch_data.py   (downloads ~150 MB of parquet; output data/ner_dataset/{train,test})
"""

import random
import uuid

from datasets import Dataset, DatasetDict, load_dataset

OUT_DIR = "data/ner_dataset"
MAX_WORDS = 250
SEED = 42
TOTAL_DOCS = 3424
# Original per-language document counts, for the languages MultiNERD covers.
ORIG = {"en": 1301, "es": 381, "de": 314, "pt": 268, "fr": 206, "it": 192, "ru": 138, "zh": 103, "nl": 13, "pl": 7}
TEST_FRACTION = 0.15  # test docs per language, relative to train docs (the original test size is unknown)
KEEP = {1: "B-PER", 2: "I-PER", 3: "B-ORG", 4: "I-ORG", 5: "B-LOC", 6: "I-LOC"}  # MultiNERD ids; all others -> O
NS = uuid.UUID("6ba7b811-9dad-11d1-80b4-00c04fd430c8")


def pack(sents):
    """Pack consecutive sentences into documents of <= MAX_WORDS words."""
    docs, words, tags = [], [], []
    for s in sents:
        toks, labs = list(s["tokens"][:MAX_WORDS]), [KEEP.get(t, "O") for t in s["ner_tags"][:MAX_WORDS]]
        if words and len(words) + len(toks) > MAX_WORDS:
            docs.append((words, tags))
            words, tags = [], []
        words, tags = words + toks, tags + labs
    return docs + ([(words, tags)] if words else [])


def build(split, lang, n, rng):
    docs = pack(split.filter(lambda l: l == lang, input_columns="lang"))
    docs = [docs[i] for i in sorted(rng.sample(range(len(docs)), min(n, len(docs))))]
    return [{"id": str(uuid.uuid5(NS, f"{lang}/{i}/{' '.join(w[:20])}")), "language": lang, "text": " ".join(w),
             "text_split": w, "ner_labels": t} for i, (w, t) in enumerate(docs)]


def main():
    rng = random.Random(SEED)
    ds = load_dataset("Babelscape/multinerd")
    scale = TOTAL_DOCS / sum(ORIG.values())
    rows = {"train": [], "test": []}
    for lang, n in ORIG.items():
        n_train = round(n * scale)
        rows["train"] += build(ds["train"], lang, n_train, rng)
        rows["test"] += build(ds["test"], lang, max(1, round(n_train * TEST_FRACTION)), rng)
        print(f"{lang}: train {n_train} docs", flush=True)
    dd = DatasetDict({k: Dataset.from_list(v) for k, v in rows.items()})
    for split in dd.values():  # self-check: schema invariants the training scripts rely on
        assert len(set(split["id"])) == len(split)
        for r in split:
            assert len(r["text_split"]) == len(r["ner_labels"]) <= MAX_WORDS and r["text"] == " ".join(r["text_split"])
            assert set(r["ner_labels"]) <= set(KEEP.values()) | {"O"}
    dd.save_to_disk(OUT_DIR)
    print(dd)


if __name__ == "__main__":
    main()
