# Findings (narrative, for the report)

Numbers come from `RESULTS.md` and the logs it cites. Labels: **measured** (run this project), **cited** (literature, from memory, unverified), **conjecture**.
All F1 below are seqeval entity-level, eval @256 tokens, on the 10% seed-42 validation slice unless stated.

## 1. The data
- 3,424 docs, 32 languages (en 38%), capped at 250 words; O = 91% of tags. **Measured.**
- **Duplicates:** 13.4% of train rows (458) form 229 exact-duplicate pairs. The validation slice shares 50/343 docs (14.6%) with the train portion (48 exact + 2 near-duplicates, word-5-gram Jaccard ≥ 0.5). **Measured.**
- **Label convention:** first mention of an entity is tagged 98% of the time; later mentions only ~50%. Errors on repeated mentions make up 41% of misses in the first 256 tokens. **Measured.**
  Refined (`analysis_repeats.py`): exact-surface repeats are tagged 40% of the time with no textual predictor (type, language, distance, index all flat; short forms 10%); partly a per-doc annotator habit. Consistent tag-all / untag-all policies both lower F1, so repeat errors are a label-noise ceiling. **Measured.**
- **Truncation:** at 256 tokens 13.4% of entities are never trained on; at 512 only 0.7%. **Measured.**

## 2. How we measure (protocol)
- **Clean val** (293 docs without a train near-duplicate) measures generalization; used to choose settings.
- **All val** (343 docs) for a model trained without removing duplicates is the proxy for the graders' metric, assuming their test was split from the same pool (**conjecture**).
- Paired document-bootstrap CIs (`score.py`); a win needs Δ ≳ +0.012–0.015 on clean val and the same sign across ≥ 2 seeds (seed spread ≈ 0.006). **Measured.**

## 3. Where the model's score comes from: name familiarity (key finding)
Clean-val gold entities split by how often the exact surface is tagged as an entity in the train portion (`logs/seen_unseen_all.log`). **Measured.**

| run | unseen name (1867, 71%) | seen 1–4× (327, 12%) | seen 5+× (433, 16%) |
|---|---|---|---|
| baseline | 0.682 | 0.719 | 0.780 |
| no-dedup, lr 5e-5, 5 ep (s43) | 0.689 (+0.007) | 0.747 (+0.028) | 0.785 (+0.005) |
| dedup, lr 5e-5, 5 ep (s43) | 0.701 (+0.019) | 0.748 (+0.029) | 0.793 (+0.013) |
| entity replacement p=0.3 (s42) | 0.673 (−0.009) | 0.712 (−0.007) | 0.763 (−0.017) |

What it means:
1. **The model leans on name memory.** F1 rises from 0.68 (new names) to 0.78 (frequent names).
2. **Gains so far came mostly from rarely-seen names** (+0.03): more epochs = more exposure to names seen only a few times.
3. **Unseen names are the largest remaining lever.** They are 71% of entities: +1 pt there ≈ +0.7 pt overall vs ≈ +0.15 pt for frequent names.
4. **A ceiling exists even for known names (~0.79):** repeated-mention convention and genuine LOC/ORG ambiguity (`US`, `Wall Street`). Label noise, not model capacity.
5. **Graders' metric:** test docs duplicated in train behave like the "seen" columns; the rest of test resembles clean val, i.e. mostly unseen names.

## 4. Entity replacement: why it did not help
Setup: on-the-fly, per distinct surface p = 0.3, same type (same language if ≥ 20 candidates), consistent within a doc, untagged repeats replaced too. Baseline hparams, seed 42.
Result vs original baseline: all val −0.013 (CI excludes 0), clean −0.010 (n.s.), leaked docs 0.81 → 0.77. **Measured.**
- Not "less data": every doc and entity is kept. **Measured** (dry-run: 30,493 entities before and after).
- Not the intended trade (name memory → context): unseen names did *not* improve; recall fell ~2.5 pts on seen and unseen alike, precision flat. **Measured.**
- Remaining explanations, not separable with this design: implausible contexts (`Jeff Bezos's presidency`, partial names like `Trump` vs `Donald Trump` swapped independently) and fewer authentic name–context pairs per epoch. **Conjecture.**
- Data-size view: simple NER augmentation helps most on small training sets and fades as data grows (**cited**: Dai & Adel 2020, *An Analysis of Simple Data Augmentation for NER*). With ~30k training entities (more than CoNLL-2003 English, ~23k) plus mmBERT pretraining, we are likely past that regime. With 10× data the harm would likely shrink, but so would any benefit. **Conjecture.**
- Caveat: compared against the original baseline (eager attention, random batches, unseeded head); the matched reference run crashed (GPU reset).

## 5. Candidate methods for unseen names (not yet run)
All three train only; the saved checkpoint stays a standard token-classification model (eval condition F2).

### 5a. Entity masking
During training, replace the words of some entity mentions with the tokenizer's mask token (or a generic placeholder), keeping the labels. The model cannot use the name, so it must learn from context ("___ said on Tuesday" → PER; "headquartered in ___" → LOC).
- vs entity replacement: no fake names, so no implausible name–context pairs; the signal is "context only" rather than "wrong name".
- Knobs: probability per mention (e.g. 0.1–0.3), whole mention vs some sub-words.
- Risk: train/test mismatch (test never contains mask tokens); at low probability this is the standard trade-off of dropout-style augmentation. Weakens memorization of duplicated docs (grader metric) like replacement did, but less if p is low.

### 5b. Continued pretraining (task-adaptive pretraining, TAPT)
Before NER fine-tuning, continue mmBERT's original masked-language-modelling objective on our own training texts (and optionally validation texts without labels): randomly mask ~15–30% of tokens and train the model to predict them. Then fine-tune for NER from those adapted weights.
- Why it can help: adapts representations to this domain (news, finance, product listings, 32 languages) and its names and phrasing before the model sees labels. **Cited**: Gururangan et al. 2020, *Don't Stop Pretraining* — gains largest when the task data differs from pretraining data.
- Constraint check: still the same base model (mmBERT-small) adapted on provided data; no external data.
- Cost: one extra MLM run (~same length as a fine-tune) + bookkeeping (save adapted encoder, start fine-tune from it). Grader script must still load a standard checkpoint: yes, the final fine-tuned model is ordinary.

### 5c. Adversarial training (FGM / PGD)
Each training step: compute the loss gradient with respect to the **word embeddings**, add a small perturbation in the direction that most increases the loss (FGM: one step of size ε along the normalized gradient; PGD: a few smaller projected steps), compute the loss again on the perturbed embeddings, and update the weights using both losses. Then restore the embeddings.
- Why it can help: the model learns to give the same tags when token representations wiggle slightly, i.e. it relies less on exact token identity (memorized names) and more on robust features. Commonly reported as a +0.5–1 pt F1 booster for BERT-style NER (**cited**, from memory; e.g. Miyato et al. 2017 for the original text method).
- Knobs: ε (e.g. 0.5–1.0 on embedding norm), FGM vs PGD steps.
- Cost: FGM ≈ 2 forward/backward passes per step (~1.5–2× time); PGD more. No change to the saved model.
