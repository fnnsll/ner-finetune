"""EDA on NER train split. Run: uv run python eda.py """
import collections as C
import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer

d = Dataset.load_from_disk("data/ner_dataset/train")
tok = AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-small")
rows = d.to_list()
p = lambda *a: print(*a)

p("== integrity ==")
p("rows", len(rows), "unique ids", len({r["id"] for r in rows}), "unique texts", len({r["text"] for r in rows}),
  "unique word-seqs", len({tuple(r["text_split"]) for r in rows}))
p("len mismatch words/labels", sum(len(r["text_split"]) != len(r["ner_labels"]) for r in rows))
p("empty docs", sum(len(r["text_split"]) == 0 for r in rows))
p("empty/whitespace words", sum(w.strip() == "" for r in rows for w in r["text_split"]))
wl = np.array([len(r["text_split"]) for r in rows])
p("words/doc pct 0/1/50/99/100", np.percentile(wl, [0, 1, 50, 99, 100]), "docs at max 250:", (wl == wl.max()).sum())
# does text_split reconstruct text?
p("text == ' '.join(text_split)", sum(r["text"] == " ".join(r["text_split"]) for r in rows))
p("text startswith first words", sum(r["text"].startswith(r["text_split"][0]) for r in rows if r["text_split"]))

p("\n== labels ==")
tags = C.Counter(t for r in rows for t in r["ner_labels"])
tot = sum(tags.values())
for t, c in sorted(tags.items()):
    p(f"  {t:7s} {c:7d} {c/tot:.4f}")


def spans(labels):
    """BIO -> (type, start, end); count I- without matching preceding tag."""
    out, bad, cur = [], 0, None
    for i, t in enumerate(labels + ["O"]):
        if t.startswith("B-") or t == "O" or (t.startswith("I-") and (cur is None or cur[0] != t[2:])):
            if cur: out.append((cur[0], cur[1], i))
            cur = None
            if t.startswith("I-"):
                bad += 1
                cur = (t[2:], i)
            elif t.startswith("B-"):
                cur = (t[2:], i)
    return out, bad


ents, bad_total, ents_per_doc = C.Counter(), 0, []
span_len = C.defaultdict(list)
surface = C.defaultdict(C.Counter)
for r in rows:
    sp, bad = spans(r["ner_labels"])
    bad_total += bad
    ents_per_doc.append(len(sp))
    for typ, s, e in sp:
        ents[typ] += 1
        span_len[typ].append(e - s)
        surface[" ".join(r["text_split"][s:e])][typ] += 1
p("entities", dict(ents), "| invalid I- starts (BIO violations):", bad_total)
p("docs with 0 entities", sum(x == 0 for x in ents_per_doc), "| ents/doc pct 50/90/99", np.percentile(ents_per_doc, [50, 90, 99]))
for typ, L in span_len.items():
    p(f"  {typ} span words mean {np.mean(L):.2f} max {max(L)}")
amb = [(s, c) for s, c in surface.items() if len(c) > 1 and sum(c.values()) >= 5]
amb.sort(key=lambda x: -sum(x[1].values()))
p("ambiguous surface forms (>1 type, >=5 occ):", len(amb), "top:", [(s, dict(c)) for s, c in amb[:12]])

# same surface labeled entity in one place and O elsewhere (possible missed annotations)
ent_forms = {s for s, c in surface.items() if sum(c.values()) >= 10 and len(s.split()) == 1}
o_hits = C.Counter()
for r in rows:
    for w, t in zip(r["text_split"], r["ner_labels"]):
        if t == "O" and w in ent_forms:
            o_hits[w] += 1
p("single-word entity forms (>=10 ent occ) also tagged O:",
  [(w, n, dict(surface[w])) for w, n in o_hits.most_common(12)])

p("\n== per language ==")
by_lang = C.defaultdict(lambda: [0, 0, C.Counter()])
for r, n in zip(rows, ents_per_doc):
    b = by_lang[r["language"]]
    b[0] += 1; b[1] += n
    b[2].update(t[2:] for t in r["ner_labels"] if t.startswith("B-"))
p("lang count", len(by_lang))
for lang, (n, e, c) in sorted(by_lang.items(), key=lambda x: -x[1][0])[:25]:
    p(f"  {lang:4s} docs {n:5d} ents/doc {e/n:5.1f} {dict(c)}")

p("\n== tokenization / truncation (MAX_LENGTH=256) ==")
enc = tok([r["text_split"] for r in rows], is_split_into_words=True, truncation=False)
lost_ent, all_ent, lost_words, all_words = 0, 0, 0, 0
lang_tpw = C.defaultdict(list)
for i, r in enumerate(rows):
    wids = enc.word_ids(i)
    n = len(wids)
    lang_tpw[r["language"]].append((n - 2) / max(1, len(r["text_split"])))
    kept = {w for w in wids[:255] if w is not None}  # 255 = 256 minus [SEP]
    lost_words += len(r["text_split"]) - len(kept)
    all_words += len(r["text_split"])
    sp, _ = spans(r["ner_labels"])
    all_ent += len(sp)
    lost_ent += sum(s not in kept for _, s, _ in sp)
p(f"words lost {lost_words}/{all_words} = {lost_words/all_words:.3f} | entities lost {lost_ent}/{all_ent} = {lost_ent/all_ent:.3f}")
p("subword tokens per word by lang (top 12 langs):")
for lang, v in sorted(lang_tpw.items(), key=lambda x: -len(x[1]))[:12]:
    p(f"  {lang:4s} {np.mean(v):.2f}")
lens = np.array([len(x) for x in enc["input_ids"]])
for L in (256, 512, 1024, 2048):
    p(f"  docs fitting in {L}: {(lens <= L).mean():.3f}")

p("\n== CJK sample ==")
for lang in ("zh", "ja"):
    r = next(r for r in rows if r["language"] == lang)
    p(lang, list(zip(r["text_split"], r["ner_labels"]))[:25])

p("\n== near-dup check (first 200 chars) ==")
pref = C.Counter(r["text"][:200] for r in rows)
p("docs sharing 200-char prefix with another:", sum(c for c in pref.values() if c > 1))
