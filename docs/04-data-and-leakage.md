# 4. Data, leakage and how we measure

## 4.1 The dataset (**measured**, `EDA.md`)
- 3,424 documents, 32 languages (en 1,301 · es 381 · de 314 · pt 268 · fr 206 · it 192 · ru 138 · zh 103 · long tail).
- Every doc capped at 250 words upstream; median 297 subword tokens → most docs are cut at 256 tokens (page 2).
- Validation = a fixed 10% slice (seed 42, 343 docs) of the provided training file, created by `train_minimal.py`. The graders score a separate hidden test split.

## 4.2 Label noise you cannot train away
- **Repeated mentions**: an entity's first mention is tagged 99% of the time, later exact repeats only 40% (**measured**, `analysis_repeats.py`).
  Nothing in the text predicts which repeats are tagged (type, language, distance, position all flat); partly a per-document annotator habit.
  Repeats cause 41–56% of the model's missed entities. Simulating "tag every repeat" or "tag none" both *lower* F1 (−0.03 / −0.01) → a ceiling, not a lever.
- **Short forms** ("Merkel" after "Angela Merkel"): tagged only 10%.
- **Type ambiguity**: `US` LOC 82 / ORG 4; `Wall Street` LOC 9 / ORG 11.
- **CJK**: Chinese/Japanese text is whitespace-split, so a "word" is often a whole clause; entities inside it cannot be labelled.

## 4.3 Data leakage: what it is
**Leakage** = information about the evaluation data reaching the model during training, so the score overstates how well it handles new text.
Here it arises from **duplicates**:
- 229 groups of identical documents: 13.4% of rows (458) have an exact twin (**measured**).
- The random 90/10 split puts one twin in train and the other in validation: **48 of 343 validation docs are exact copies of train docs**, plus 2 near-copies (word 5-gram Jaccard ≥ 0.5) → 50 leaked docs (14.6%).
- On a leaked doc the model has already seen the exact text **with its labels**. It scores 0.81 F1 there vs 0.70 on the rest (baseline, **measured**); later models reach 0.93–0.96 on leaked docs by memorizing.
- Effect on the headline number: baseline validation F1 0.7162 includes the leaked docs; without them it is 0.7022 → leakage inflated it by **0.014** (**measured**).

How we found them: `find_leaks()` in `train.py` compares each validation doc to each train doc by the overlap of their word 5-gram sets (Jaccard similarity); ≥ 0.5 counts as a copy. At 0.5 this catches all 48 exact copies plus 2 near-copies; lower thresholds only match shared templates.

## 4.4 Why leakage matters differently for choosing settings vs for the grader's score
Two questions, two measures:
| question | measure | why |
|---|---|---|
| Does a change make the model better on **new** text? | **Clean val**: 293 docs with no train copy | Memorized copies would reward memorization, not generalization |
| What will the **grader** likely see? | **All val** (343 docs) for a model trained *with* duplicates kept | The hidden test was presumably split from the same pool, so ~13–15% of test docs likely have a train twin too (**conjecture**) |

So we pick methods on clean val, and we keep duplicates in training for the shipped model (removing them only throws away the memorization the test will probably reward).
Dedup experiment (**measured**): training without the duplicates/leaked docs changed clean F1 by +0.010 (n.s.) — it is evaluation hygiene, not an improvement.

## 4.5 Bootstrap confidence intervals
With only 343 docs, scores are noisy. `score.py` estimates uncertainty with a **document bootstrap**:
1. Compute per-document TP / predicted / gold counts for each model.
2. Resample the 343 documents with replacement 2,000 times; recompute F1 each time.
3. The middle 95% of resampled F1 values = **95% CI**.

**Paired** comparison: the same resampled documents are used for both models, and we look at the distribution of the *difference*. This cancels "hard documents"
and gives much tighter intervals for Δ than comparing two separate CIs. `P(Δ>0)` = share of resamples where the new model wins.

## 4.6 When do we call something a win?
- Seed-to-seed spread ≈ 0.006 F1 (**measured**).
- Rule: Δ on clean val ≳ +0.012–0.015 (roughly where the paired CI clears 0) **and** the same sign on a second seed.
- Every setting chosen on the same 343 docs gets a small optimistic bias ("winner's curse"); the second-seed check is our guard.

## 4.7 Final model and held-out numbers
Done (`PLAN.md` §2, `reproduce.sh`): retrain the shipped model on all 3,424 rows (train + validation, duplicates kept) with the chosen settings.
That model has no held-out data of its own, so the validation numbers we report come from the experiment runs, trained on the 90% split only.
