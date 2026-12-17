# Plan: fixed eval conditions, metric protocol, improvement levers

Status keys: ✅ adopted · ❌ tested, rejected · ⏳ queued · 💡 open idea · ~ tested, small n.s. gain (optional) · = tested, no difference · ✗ ruled out by fixed eval / brief.
Expected-impact notes are conjecture unless a result is cited (numbers live in `RESULTS.md`).

## 1. Hard-fixed by `eval_minimal.py` / brief
| # | Condition | Source |
|---|---|---|
| F1 | Base model `jhu-clsp/mmBERT-small` | PDF §5 |
| F2 | Loaded via `AutoModelForTokenClassification.from_pretrained(MODEL_DIR, attn_implementation="eager")` → standard ModernBERT token-classification checkpoint; no custom head, no CRF, no remote code | eval_minimal.py:31 |
| F3 | Tokenizer loaded from `MODEL_DIR` (we ship it) | eval_minimal.py:30 |
| F4 | Label set = `model.config.id2label`; must cover all 7 tags in test data (else KeyError in alignment) | eval_minimal.py:37 |
| F5 | Inputs: `tokenize_and_align_labels` with `MAX_LENGTH` from `train_minimal.py` (grader copy likely = 256). Words past truncation are not scored. **Keep `MAX_LENGTH = 256` in the shipped `train_minimal.py`** | train_minimal.py:70 |
| F6 | Scored token = first subword of each word; decision = plain `argmax` over 7 logits. No BIO-constrained decoding, no thresholds, no post-processing | train_minimal.py:126 |
| F7 | Metric: seqeval default (lenient) entity-level micro P/R/F1. Measured: `I-PER I-PER` vs gold `B-PER I-PER` = F1 1.0 → B/I at span start is free; type + boundaries matter | seqeval check 2026-10-12 |
| F8 | Eval runs fp32, batch 8, eager attention (Trainer defaults) | eval_minimal.py:47 |
| F9 | Test split: same schema, unseen; validation = 10% seed-42 slice of train | PDF §2 |

Everything that changes the *weights* (or `config.json` values the model reads) is ours.

## 2. Metric protocol (agreed 2026-10-12)
- 13.4% of train rows are exact-duplicate pairs → hidden test likely shares ~13–15% docs with train (conjecture).
- **Generalization** = F1 on 293 *clean* val docs (`score.py`). Used to pick settings.
- **Grader proxy** = F1 on all 343 val docs for a model trained without `--dedup`.
- Win threshold: paired Δ ≳ +0.012–0.015 on clean val (doc-bootstrap CI), and same sign across ≥2 seeds (seed spread ≈ 0.006).
- Final model: retrain on train+val (all 3424 rows, duplicates kept); report held-out numbers from experiment runs.

## 3. Tested so far
| lever | status | result (clean Δ vs baseline unless noted) |
|---|---|---|
| MAX_LENGTH 512 | ❌ (revisited 2026-10-13 at final config: +0.001, n.s.) | +0.007, n.s.; ~2× slower; 1024 resets GPU |
| lr 5e-5, 5 ep, 10% warmup | ✅ | +0.010 (seed 43, no dedup); grader proxy +0.025 (significant) |
| Dedup (val-copies + within-train dups) | ✅ eval hygiene only | +0.010 vs no-dedup, n.s.; irrelevant for test |
| sdpa + group_by_length (training) | ✅ speed | ~1.7× faster, quality-neutral |
| Uniform soup across seeds | ❌ | clean 0.7082 < both parents |
| O-bias calibration | ❌ | cross-fitted gain ≈ 0 |

## 4. Queued tuning steps (after augmentation exploration)
- ~ **EMA of weights within one run** — tested on 7 runs (all s43): clean +0.001–0.006, all +0.001–0.004 vs own raw weights, each n.s., always positive. Free; default for final model.
- = **lr 3e-5, 5 ep** — tested: equal to lr 5e-5 (all −0.000, clean +0.003, n.s.); plateau. Keep 5e-5.
- ⏳ **Masking p=0.2 at lr 5e-5 × 5 ep, seed 43** (reference = existing no-dedup s43). Per-epoch gap vs reference shrank 0.028 → 0.012 at baseline hparams; augmentation may only pay off once training overfits.

## 5. Data augmentation & sampling
Key constraint from FINDINGS.md §3: 71% of clean-val entities are unseen names (F1 0.68–0.70) → biggest lever.
Per-language F1, clean val (`logs/per_language_f1.log`, dedup-s43 / no-dedup-s43): en 0.725/0.722 · es 0.746/0.722 · de 0.713/0.688 ·
pt 0.722/0.696 · fr 0.697/0.742 · it 0.733/0.710 · ru 0.736/0.762 · other 24 langs 0.690/0.671 (46 docs).
English (38% of train) is *not* better than mid-size languages; long tail ~0.03–0.05 lower but per-language CIs are wide (±0.05–0.07).

| idea | status | notes |
|---|---|---|
| Language-balanced (temperature) sampling, e.g. p ∝ n^0.5 | 💡 | Upweights tail langs. Evidence of need is weak (above). Cheap to test via a weighted sampler. |
| Entity replacement: swap a mention for another train mention of the same type | ❌ | p=0.3: all val −0.013, clean −0.010; recall down on seen *and* unseen names. See FINDINGS.md §4 |
| Cross-lingual entity swap / code-switching | 💡 | Riskier; names are often language-agnostic already. |
| Entity masking (replace mention with mask/unknown token) | ❌ | p=0.2: clean −0.013, all −0.013 (both significant); precision up, recall down ~6 pts everywhere |
| Case perturbation (lower/upper-case variants) | 💡 | Robustness; test casing presumably matches train, so low value. |
| Duplicate up-weighting | 💡 | Grader-metric lever only (test copies); ethically report it. |
| Sliding / random windows | 💡 low | At 512 only 0.7% of entities are unseen; position effect mostly label noise. Possible speed/augmentation use only. |
| Emphasize first 256 tokens (eval view) | 💡 | Matches F5; e.g. train at 256 only (current default). |
| Partial-annotation learning on repeated mentions | ❌ by simulation | Repeats tagged 0.40, no textual predictor; forcing tag-all costs clean −0.03, untag-all −0.01; models already better than either (RESULTS.md, repeats diagnosis) |
| Curriculum (short docs first), SeqMix | 💡 low | |

## 6. Other levers (from literature)
**Usual**
| idea | status | notes |
|---|---|---|
| Tuning: lr, epochs, warmup | ✅ partly | see §3–4 |
| Layer-wise lr decay, higher head lr, cosine schedule, weight decay | 💡 | |
| CRF / BIO-constrained decoding | ✗ | F2, F6 |
| Label every subword piece (training only) | 💡 | more signal for zh (4.7 pieces/word), ko, tr |
| Pooling over a word's pieces | ✗ | F6 |
| Longer context | ❌ | §3 |
| Class weighting / focal / dice loss | 💡 | O = 91% of tags; shifts P/R (calibration showed P/R already near optimum) |
| Regularization: label smoothing, R-Drop, classifier dropout | ✅ LS 0.1 + EMA + 7 ep adopted (2 seeds: all +0.015/+0.010, clean +0.016/+0.009 vs adopted+EMA) | LS 0.1 (s43 adopted): clean +0.010, +EMA +0.014 (CI excl. 0), all +0.007/+0.010; all name buckets up; no time cost. Needs 2nd seed. R-Drop, dropout untested. LS+EMA 7 ep: vs 5-ep adopted +0.018 all / +0.018 clean (CIs excl. 0); 7 vs 5 ep n.s. (gain mostly exact copies); ε 0.2 worse (−0.012 all, −0.015 clean) |
| Adversarial training (FGM/PGD on embeddings) | ~ superseded by LS | FGM ε=1: clean +0.009 (s42 base) / +0.008 (s43 adopted), all +0.004 both, unseen +0.009/+0.016; each n.s.; 1.3–1.8× time; on top of LS+EMA: all −0.000, clean +0.003 (not additive), 2× time |
| Weight averaging within a run (EMA/SWA) | ~ | EMA 0.99: clean +0.001–0.006 on 7 runs, each n.s., always positive; RESULTS.md |
| Ensemble → distill into one mmBERT-small | ❌ by upper bound | Ensemble of 2–7 existing models: +0.005–0.010 over best single (≤ threshold, flat in k); student would get less; 4–6× time |
| Task-adaptive MLM pretraining on train texts | ❌ | 5 ep MLM then baseline fine-tune: clean −0.002, all −0.003 (n.s.); unseen names not helped |
| Gazetteers / external data | ✗ in spirit | |

**Less usual, relevant here**
| idea | status | notes |
|---|---|---|
| Auxiliary heads discarded at save (MLM, "is-entity") | 💡 | only standard classifier saved → F2 holds |
| Tag-layer bias calibration | ❌ | §3 |
| Span-based / MRC-style NER | ✗ | F2 |
| LLM-generated labels | ✗ in spirit | |

## 7. Speed / hardware
- ✅ sdpa + group_by_length. ✅ `rocm_run.py` LayerNorm fix (hybrid, +11% step cost).
- Run nothing else during training (APU shares power budget; IDE/Discord slow runs).
- Untested GPU configs need user OK first (resets kill the desktop session).
