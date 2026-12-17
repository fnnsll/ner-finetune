"""How repeated entity mentions are labeled, how models handle them, and what consistent repeat behavior would score.

Run (CPU): CUDA_VISIBLE_DEVICES= uv run python analysis_repeats.py mmbert-ner-output/<run> [more runs]

A "repeat" is a later exact occurrence (same word sequence) of a surface that is tagged somewhere in the same doc.
1. Label convention (train portion, full docs): tag rate of repeats by type, language, repeat index, distance;
   per-doc consistency; short forms (one word of an earlier multi-word entity).
2. Per model (validation, scored words only, as eval_minimal): gold-tag vs predicted-tag table on repeats.
3. Simulation on each model's predictions: tag every repeat of a predicted surface / untag all predicted repeats.
"""

from __future__ import annotations

import collections
import sys

from seqeval.metrics.sequence_labeling import get_entities
from transformers import AutoConfig

from calibrate import val_logits
from train import find_leaks
from train_minimal import load_train_validation


def occurrences(words: list[str], surface: tuple[str, ...]) -> list[int]:
    n = len(surface)
    return [i for i in range(len(words) - n + 1) if tuple(words[i : i + n]) == surface]


def repeats(words: list[str], tags: list[str]) -> list[dict]:
    """Every occurrence of every surface tagged in the doc, in order, with whether it is tagged exactly there."""
    ents = get_entities(list(tags))
    exact = {(s, e): t for t, s, e in ents}
    covered = {i for _, s, e in ents for i in range(s, e + 1)}
    out = []
    for surface in dict.fromkeys(tuple(words[s : e + 1]) for _, s, e in ents):
        types = collections.Counter(t for t, s, e in ents if tuple(words[s : e + 1]) == surface)
        starts = occurrences(words, surface)
        for k, start in enumerate(starts):
            end = start + len(surface) - 1
            tagged = (start, end) in exact
            inside_other = not tagged and any(i in covered for i in range(start, end + 1))
            out.append(dict(surface=surface, type=types.most_common(1)[0][0], index=k, start=start, end=end, dist=start - starts[0],
                            tagged=tagged, inside_other=inside_other))
    return out


def rate(rows: list[dict]) -> str:
    return f"{sum(r['tagged'] for r in rows) / len(rows):.2f} (n={len(rows)})" if rows else "-"


def convention(train) -> None:
    print("=== 1. label convention, train portion (full docs) ===")
    first, reps, docs = [], [], []
    short = []
    for words, tags, lang in zip(train["text_split"], train["ner_labels"], train["language"]):
        occ = [dict(r, lang=lang) for r in repeats(words, tags) if not r["inside_other"]]
        for r in occ:
            (first if r["index"] == 0 else reps).append(r)
        doc_reps = [r for r in occ if r["index"] > 0]
        if len(doc_reps) >= 2:
            docs.append(sum(r["tagged"] for r in doc_reps) / len(doc_reps))
        # short forms: standalone untagged-or-tagged occurrences of the last word of an earlier multi-word entity
        ents = get_entities(list(tags))
        exact = {(s, e) for _, s, e in ents}
        covered = {i for _, s, e in ents for i in range(s, e + 1)}
        for _, s, e in ents:
            if e > s:
                last = words[e]
                for i in range(e + 1, len(words)):
                    if words[i] == last and (i in covered) == ((i, i) in exact):  # standalone, not inside a longer entity
                        short.append(dict(tagged=(i, i) in exact))
    print(f"first mentions tagged: {rate(first)}   repeats tagged: {rate(reps)}")
    print("repeats by type:      " + "  ".join(f"{t} {rate([r for r in reps if r['type'] == t])}" for t in ("PER", "ORG", "LOC")))
    print(f"repeats by language:  en {rate([r for r in reps if r['lang'] == 'en'])}  other {rate([r for r in reps if r['lang'] != 'en'])}")
    print("repeats by index:     " + "  ".join(f"#{k + 1} {rate([r for r in reps if min(r['index'], 4) == k])}" for k in (1, 2, 3, 4)) + " (#5 = 5th+)")
    print("repeats by distance:  " + "  ".join(f"{a}-{b} words {rate([r for r in reps if a <= r['dist'] <= b])}" for a, b in ((1, 20), (21, 60), (61, 120), (121, 10_000))))
    print(f"repeats by len:       1 word {rate([r for r in reps if len(r['surface']) == 1])}  2+ words {rate([r for r in reps if len(r['surface']) > 1])}")
    print(f"short forms (last word of earlier multi-word entity): {rate(short)}")
    p = sum(r["tagged"] for r in reps) / len(reps)
    allt, nonet = sum(d == 1 for d in docs), sum(d == 0 for d in docs)
    print(f"per-doc consistency (docs with >=2 repeats, n={len(docs)}): all tagged {allt / len(docs):.2f}  none tagged {nonet / len(docs):.2f}"
          f"  mixed {1 - (allt + nonet) / len(docs):.2f}   (independent coin at p={p:.2f} would give mixed ~{1 - p**2 - (1 - p)**2:.2f}+ )")


def prf(tp: int, n_pred: int, n_gold: int) -> float:
    return 2 * tp / (n_pred + n_gold) if n_pred + n_gold else 0.0


def simulate(pred: list[str], words: list[str], mode: str) -> list[str]:
    """Apply a consistent repeat policy to predicted tags: 'tag' every repeat of a predicted surface, or 'untag' them."""
    pred = list(pred)
    ents = get_entities(pred)
    if mode == "untag":
        seen = set()
        for _, s, e in ents:
            surface = tuple(words[s : e + 1])
            if surface in seen:
                pred[s : e + 1] = ["O"] * (e + 1 - s)
            seen.add(surface)
    else:
        for t, s, e in ents:
            surface = tuple(words[s : e + 1])
            for i in occurrences(words, surface):
                j = i + len(surface)
                if all(x == "O" for x in pred[i:j]):
                    pred[i:j] = [f"B-{t}"] + [f"I-{t}"] * (j - i - 1)
    return pred


def models(run_dirs: list[str], train, val) -> None:
    leaks, _ = find_leaks(train, val)
    for run in run_dirs:
        logits, labels = val_logits(run, val)
        id2 = AutoConfig.from_pretrained(run).id2label
        table = collections.Counter()
        sim = {m: {"all": [0, 0, 0], "clean": [0, 0, 0]} for m in ("as-is", "tag", "untag")}
        for i, (p, l) in enumerate(zip(logits.argmax(-1), labels)):
            k = l != -100
            gold, pred = [id2[x] for x in l[k]], [id2[x] for x in p[k]]
            words = val[i]["text_split"][: len(gold)]
            pred_ents = set(get_entities(pred))
            for r in repeats(words, gold):
                if r["index"] > 0 and not r["inside_other"]:
                    hit = (r["type"], r["start"], r["end"]) in pred_ents
                    table[(r["tagged"], hit)] += 1
            g = set(get_entities(gold))
            for mode in sim:
                q = set(get_entities(pred if mode == "as-is" else simulate(pred, words, mode)))
                for split in ("all", "clean") if i not in leaks else ("all",):
                    c = sim[mode][split]
                    c[0] += len(g & q); c[1] += len(q); c[2] += len(g)
        print(f"\n=== {run} ===")
        print("2. repeats in scored text (gold tagged? x predicted exactly?):")
        for gt in (True, False):
            print(f"  gold {'tagged  ' if gt else 'untagged'}: predicted {table[(gt, True)]:4d}  not predicted {table[(gt, False)]:4d}")
        print("3. simulated repeat policy on this model's predictions (F1):")
        for mode, c in sim.items():
            d = "" if mode == "as-is" else "  Δ all {:+.4f}  Δ clean {:+.4f}".format(
                prf(*c["all"]) - prf(*sim["as-is"]["all"]), prf(*c["clean"]) - prf(*sim["as-is"]["clean"]))
            print(f"  {mode:6s} all {prf(*c['all']):.4f}  clean {prf(*c['clean']):.4f}{d}")


def main() -> None:
    data = load_train_validation()
    convention(data["train"])
    models(sys.argv[1:], data["train"], data["validation"])


if __name__ == "__main__":
    main()
