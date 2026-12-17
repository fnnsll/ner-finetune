# EDA — `data/ner_dataset/train`

All numbers measured 2026-10-09 with `eda.py` (+ ad-hoc follow-ups noted inline).
Tokenizer: `jhu-clsp/mmBERT-small`.

## Shape
- 3,424 docs, 32 languages. en 1301, es 381, de 314, pt 268, fr 206, it 192, ru 138, zh 103, tr 98, id 80, ro 78, ko 64; long tail <35 each.
- Words/doc capped at **250** (2,489 docs sit exactly at 250) → data was pre-truncated upstream; test likely the same.
- `text == " ".join(text_split)` for every row → whitespace tokenization.
- No word/label length mismatches, no empty docs, no empty words.

## Labels
- Tag counts: O 91.0%, I-ORG 3.2%, B-ORG 2.4%, B-LOC 1.3%, B-PER 0.8%, I-PER 0.7%, I-LOC 0.6%.
- Entities: ORG 18,135 · LOC 9,858 · PER 5,988. Median 9 ents/doc; 35 docs have none.
- Mean span length (words): LOC 1.47, PER 1.95, ORG 2.34 (max ORG 70, PER 45 → a few bad spans).
- 20 BIO violations (I- without preceding B-/I- of same type).
- Type ambiguity is small: e.g. `US` LOC 82 / ORG 4, `Wall Street` LOC 9 / ORG 11, `Texas` LOC 30 / ORG 5.

## Label noise: repeated mentions are often untagged (key finding)
For single-word entities appearing ≥2× in the same doc (follow-up script):

| occurrence in doc | tagged | O | O-rate |
|---|---|---|---|
| 1st | 5,933 | 141 | 0.02 |
| 2nd | 3,217 | 2,857 | 0.47 |
| 3rd | 1,674 | 1,743 | 0.51 |
| 4th+ | 2,085 | 2,641 | 0.56 |

O-rate by doc quarter: 0.24 / 0.44 / 0.46 / 0.47.
Examples tagged O: "the Oval Office , **Trump** escalated his message", "trade war weapon **China** has instructed".
Looks like silver/LLM annotation that reliably tags the first mention and ~half of repeats.
Test split presumably has the same convention → caps achievable precision/recall on repeats; model must learn the convention, not "correct" it.

## Duplicates / leakage
- 3,424 rows but 3,195 unique texts: 229 duplicate groups (labels identical within each group).
- Baseline random split (seed 42): **48 of 343 validation docs (14%) also appear in train** → validation F1 is optimistic.
- 460 docs share a 200-char prefix with another doc (near-dups, e.g. syndicated news).

## Tokenization & truncation (baseline `MAX_LENGTH=256`)
- Subword tokens per doc: median 297, p90 408, p99 819, max 1452.
- Docs fitting: 256 → 17%, 512 → 96%, 1024 → 99.5%, 2048 → 100%.
- With 256: **18% of words and 13.4% of entities are never seen in training** (and are silently excluded from eval scoring).
- Tokens/word: en 1.13, es 1.21, de 1.43, ru 1.65, tr 1.87, ko 2.52, **zh 4.70**.
- mmBERT-small supports 8,192 positions (config), so no sliding window needed.

## CJK caveat
zh/ja `text_split` is whitespace-split, so a "word" is often a whole clause
(`凯撒旅业与海航系航空公司达成诉讼和解` → one word, label O). Entities inside such chunks cannot be labeled;
only Latin-script tokens (e.g. `OCI`, `Value Investors Club`) get tags. Same format in test → nothing to fix,
but zh/ja metrics will be odd.

## Constraints check (vs PDF brief)
Hard rules from PDF: same base model `jhu-clsp/mmBERT-small`; weights dir must run with `eval_minimal.py`;
training script rerun by graders; exact Linux repro commands; report comparing baseline vs new validation metrics.
Epochs/LR/MAX_LENGTH are baseline constants, not constraints.

Caveats for our changes:
- `eval_minimal.py` imports `MAX_LENGTH`, `tokenize_and_align_labels`, `load_train_validation` from `train_minimal.py`.
  Changing them changes the eval itself → keep them stable or report metrics at both 256 and full length.
- All-subword labeling, dedup, BIO repair: training-only code paths; keep the 10% seed-42 validation split identical.
- Dedup = drop train rows whose text appears in validation; never alter validation.
- Best-epoch / early stopping on val F1 → val metric slightly optimistic.
- ROCm specifics (`HSA_OVERRIDE_GFX_VERSION`, ROCm torch wheel) stay local; deliverable uses locked CUDA torch.
- Final retrain on train+val: allowed but voids `eval_minimal.py` val numbers → user decision.
- `eval_minimal.py` `MODEL_DIR` is hardcoded → point submitted copy at our weights dir.
- Avoid external data / distillation from other NER models (spirit of "identical base model").
