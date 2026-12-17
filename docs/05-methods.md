# 5. Tuning methods: what each one does and what it brought

Δ = paired difference vs the stated reference (same seed, same settings except the change), with 95% doc-bootstrap CI (page 4).
"Clean" = 293 validation docs without a train copy (generalization); "all" = all 343 (grader proxy). n.s. = CI includes 0.
Full numbers and run directories: `RESULTS.md`.

## Summary
| # | method | type | Δ clean | Δ all | verdict |
|---|---|---|---|---|---|
| 1 | lr 5e-5, 5 epochs, 10% warmup | schedule | +0.010 … +0.020 | +0.025 (sig.) | ✅ adopted |
| 2 | Label smoothing 0.1 (+ EMA) | regularization | +0.010 (+0.014 with EMA, sig.) | +0.007 (+0.010) | ✅ lead candidate |
| 3 | 7 epochs (with LS + EMA) | schedule | +0.005 vs 5 ep (n.s.) | +0.008 | ✅ in best config |
| 4 | EMA of weights | weight averaging | +0.001 … +0.006 (always +) | +0.001 … +0.004 | ✅ free, keep |
| 5 | FGM adversarial training | regularization | +0.008 / +0.009 | +0.004 | ~ not additive with LS; dropped |
| 6 | Longer training context (512) | data view | +0.007 (n.s.) | — | ❌ 2× slower; revisit once |
| 7 | lr 3e-5 instead of 5e-5 | schedule | +0.003 (n.s.) | −0.000 | = plateau |
| 8 | Label smoothing 0.2 | regularization | −0.015 (sig.) vs LS 0.1 | −0.012 | ❌ |
| 9 | Remove duplicates / leaked docs | data hygiene | +0.010 (n.s.) | n/a | measurement tool only |
| 10 | Entity replacement | augmentation | −0.005 | −0.010 | ❌ |
| 11 | Entity masking | augmentation | −0.013 (sig.) | −0.013 (sig.) | ❌ |
| 12 | Continued pretraining (TAPT) | domain adaptation | −0.002 | −0.003 | ❌ |
| 13 | Seed soup (average weights of 2 runs) | weight averaging | worse than both parents | — | ❌ |
| 14 | O-tag bias calibration | decision threshold | ≈ 0 (cross-fitted) | — | ❌ |
| 15 | Repeated-mention relabelling | label engineering | −0.03 / −0.01 (simulated) | — | ❌ by simulation |
| 16 | Ensemble → distillation | ensembling | upper bound +0.005 … +0.010 | — | ❌ not worth 4–6× cost |

Best config (seed 43): LS 0.1 + EMA 0.99, lr 5e-5, 7 ep, 10% warmup → all **0.7591**, clean **0.7304**;
vs original baseline **+0.043 [+0.030, +0.058]** all, **+0.028 [+0.014, +0.043]** clean (**measured**). Seed 42: all 0.7603, clean 0.7299 (+0.044 / +0.028 vs baseline); same sign vs its adopted reference (+0.010 / +0.009, n.s. alone).

The pattern: the model's main weakness is **unseen names** (71% of clean-val entities; F1 ≈ 0.68 vs 0.78 for frequent names) and it grows
**overconfident** late in training. What helped are methods that train longer while keeping predictions soft (schedule + LS + EMA).
What failed are methods that rewrite the input text (replacement, masking) or add more unlabelled text (TAPT).

---

## 1. Learning rate, epochs, warmup
- **What**: lr 2e-5 → 5e-5, epochs 3 → 5, 10% linear warmup.
- **Why**: baseline F1 was still rising at epoch 3 → under-trained.
- **Result** (**measured**): clean +0.010 (s43, duplicates kept) / +0.020 (s43, duplicates removed) vs baseline; grader proxy (all val, duplicates kept) **+0.025, significant**.
  Gains came mostly from names seen 1–4× in training (+0.03): more passes = more exposure to rare names.
- **Verdict**: adopted.

## 2. Label smoothing
- **What**: replace the hard target "100% this tag" with "90% this tag, 10% spread over all 7 tags" (ε = 0.1) in the training loss. Built into the HF Trainer (`label_smoothing_factor`); ignores `-100` positions.
- **Why**: stops the model pushing logits to extremes → less overconfidence; softer targets also hurt less where labels are noisy (repeats, ambiguous types).
- **Result** (**measured**, s43, adopted schedule): clean +0.010 [−0.002, +0.023], with EMA **+0.014 [+0.001, +0.026]**; all +0.007 / +0.010. Every name bucket improved (reference → LS + EMA:
  unseen 0.689 → 0.703, seen 1–4× 0.747 → 0.769, 5+× 0.785 → 0.792). No time cost. ε = 0.2 was significantly worse (#8).
- **Verdict**: in the best config; awaiting second seed.

## 3. Seven epochs
- **What**: 7 instead of 5 epochs (linear decay stretched over 7).
- **Why**: with LS the F1 curve was still rising at epoch 5.
- **Result** (**measured**): vs 5-ep LS+EMA all +0.008, clean +0.005 (both n.s.). The gain is mostly on duplicated docs (0.926 → 0.959): more memorization of exact copies, which suits the grader metric at no clean cost. Per-epoch F1 plateaus from epoch 5.
- **Verdict**: kept in the best config; cost +40% training time.

## 4. EMA (exponential moving average of weights)
- **What**: keep a shadow copy `θ_ema ← β·θ_ema + (1−β)·θ` after every step (β = 0.99 ≈ average over the last ~100 steps); save the shadow weights.
- **Why**: late in training the weights jitter around a good region; the average sits nearer its centre → better generalization and calibration (Polyak averaging; SWA, Izmailov et al. 2018, cited from memory).
- **Result** (**measured**): vs the run's own raw weights on 7 runs: clean +0.001 … +0.006, all +0.001 … +0.004, always positive, each n.s. Window length untested: the decay ramps as min(β, (1+t)/(10+t)), which reaches 0.99 only at step 890 and 0.998 only at step 4,490, so the "0.998" run (965 steps) ended at ≈ 0.991, i.e. the same as 0.99. In the final 1,498-step run the decay sat at 0.99 for the last ~600 steps. Training itself unchanged (raw weights reproduce exactly).
- **Verdict**: keep; free (one extra 0.56 GB copy, no time).

## 5. FGM adversarial training
- **What**: after the normal backward pass, nudge the embedding vectors of the batch's tokens by ε along the direction that most increases the loss, compute the loss again, add both gradients, restore the embeddings (Miyato et al. 2017, cited from memory).
- **Why**: forces the model to tag correctly even when token representations wiggle → relies less on memorized exact tokens, more on context.
- **Result** (**measured**): clean +0.009 (s42, baseline schedule) and +0.008 (s43, adopted); all +0.004 both; unseen names +0.009 / +0.016. Costs 1.3–2× time.
  On top of LS + EMA: all −0.000, clean +0.003 → **not additive** (both fix the same overconfidence).
- **Verdict**: dropped in favour of label smoothing (same gain, free).

## 6. Longer training context (MAX_LENGTH 512 in training)
- **What**: train on up to 512 tokens instead of 256 (eval stays at 256, F5).
- **Why**: at 256, 13.4% of entities are never trained on.
- **Result** (**measured**): +0.007, n.s.; ~2× slower; 1024 tokens crashed our GPU.
- **Verdict**: rejected for now; one final revisit planned.

## 7. lr 3e-5
- **Result** (**measured**): equal to 5e-5 at 5 epochs (all −0.000, clean +0.003). Plateau; keep 5e-5.

## 8. Label smoothing 0.2
- **Result** (**measured**, 7 ep): vs ε = 0.1: all −0.012 [−0.024, −0.001], clean −0.015 [−0.028, −0.002]; behind at every epoch. Optimum ≤ 0.1.

## 9. Removing duplicates and leaked docs from training
- **What**: drop train docs that duplicate a validation doc, and within-train duplicates.
- **Result** (**measured**): clean +0.010 vs keeping them, n.s. It cleans the measurement; for the hidden test, keeping duplicates is better (page 4).
- **Verdict**: used for analysis only; shipped model keeps duplicates.

## 10. Entity replacement (augmentation)
- **What**: on the fly, swap an entity mention for another mention of the same type from the training set (p = 0.3 per distinct name, same language if possible, consistent within the doc).
- **Why**: break name memorization, force reliance on context.
- **Result** (**measured**, baseline schedule): vs matched reference all −0.010, clean −0.005; recall fell on seen *and* unseen names.
  Likely cause (**conjecture**): implausible name–context pairs ("Jeff Bezos's presidency") and fewer authentic examples per epoch. Simple NER augmentation is known to help mainly on small datasets (Dai & Adel 2020, cited from memory); with ~30k training entities we are past that regime.
- **Verdict**: rejected.

## 11. Entity masking (augmentation)
- **What**: replace all words of some mentions (p = 0.2) with the tokenizer's mask token, keeping the labels.
- **Why**: the model must recognize "___ said on Tuesday" → PER from context alone.
- **Result** (**measured**): clean −0.013, all −0.013, both significant; precision up, recall down ~6 points everywhere (the model learned to be cautious; test text never contains mask tokens).
- **Verdict**: rejected.

## 12. Continued pretraining (TAPT)
- **What**: before NER fine-tuning, run mmBERT's own MLM objective for 5 epochs on our training texts (no labels), then fine-tune from those weights (Gururangan et al. 2020, cited from memory).
- **Why**: adapt the encoder to this domain's vocabulary and names.
- **Result** (**measured**): MLM loss 2.00 → 1.60, but NER clean −0.002, all −0.003 (n.s.); unseen names not helped. ~1M tokens adds nothing the multilingual pretraining lacked (**conjecture**).
- **Verdict**: rejected.

## 13. Seed soup
- **What**: average the weights of two runs with different seeds.
- **Result** (**measured**): clean 0.7082, below both parents. Different seeds end in different regions; their average is not a good model.
- **Verdict**: rejected. (EMA works because it averages points along *one* run.)

## 14. O-tag bias calibration
- **What**: add a constant to the "O" logit (baked into the classifier bias) to trade precision vs recall.
- **Result** (**measured**): with cross-fitting the gain ≈ 0 → precision and recall are already balanced.
- **Verdict**: rejected.

## 15. Repeated-mention relabelling / partial annotation
- **What** (proposed): either tag every repeat of an entity in training, or drop untagged repeats from the loss.
- **Check** (**measured**, `analysis_repeats.py`): repeats are tagged 40% with no textual predictor. Forcing either policy on the models' predictions lowers F1 (tag all: clean −0.026/−0.031; untag all: −0.007/−0.011); the models already predict repeats selectively (precision 0.55–0.60 vs base rate 0.38).
- **Verdict**: not worth a training run; label-noise ceiling.

## 16. Ensemble → distillation
- **What** (proposed): train several teachers, average their probabilities, train one student on the soft averages.
- **Check** (**measured**, `analysis_ensemble.py`): averaging 2–7 existing models beats the best single by only +0.005 … +0.010 and does not grow with more models (they are highly correlated). A student would recover part of that.
- **Verdict**: not worth 4–6× training time and a heavier pipeline for the graders.

## Not tried (ranked by expected value, **conjecture**)
| idea | why it might help | why not yet |
|---|---|---|
| R-Drop / classifier dropout | same regularization family as LS | LS already captures most of it; R-Drop costs 2× |
| Layer-wise lr decay, higher head lr, weight decay, cosine schedule | finer schedule control | lr has plateaued |
| Label every subword piece (training only) | more signal for zh/ko/tr | weak evidence the language tail needs help |
| Language-balanced sampling | upweights low-resource languages | English is not better than mid-size languages |
| Auxiliary heads dropped at save | extra training signal | complexity; F2 allows it |
| Class weights / focal loss | rebalance O vs entities | calibration showed P/R already balanced |
| Duplicate up-weighting | would raise the grader score on test copies | games the metric; reported, not used |
