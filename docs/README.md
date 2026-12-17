# Concept docs — NER fine-tuning of mmBERT-small

Reference pages for every concept used in this project, from the base model up to the tuning methods we tried.
Numbers come from `RESULTS.md` (full log) and `FINDINGS.md` (narrative). Claims are labelled:
**measured** (run in this project), **config** (read from the model's `config.json`), **cited** (literature; "from memory" = not re-checked against the source), **conjecture**.

| # | Page | What it covers |
|---|---|---|
| 1 | [Base model](01-base-model.md) | mmBERT-small, ModernBERT architecture, attention (local/global, RoPE), tokenizer, attention implementations |
| 2 | [NER task and evaluation](02-ner-task-and-eval.md) | Token classification, BIO tags, subword alignment, seqeval, the fixed eval conditions |
| 3 | [Fine-tuning mechanics](03-fine-tuning.md) | Training loop, AdamW, learning-rate schedule, epochs, batch size, mixed precision, seeds and noise |
| 4 | [Data, leakage and measurement](04-data-and-leakage.md) | Dataset shape, label noise, duplicates and leakage, clean vs all validation, bootstrap CIs, win threshold |
| 5 | [Tuning methods](05-methods.md) | Each method tried: what it does, why it might help, what it did here, verdict |
| 6 | [Supply-chain methods](06-supply-chain-methods.md) | How NER fits supply-chain risk monitoring: modern methods behind NER → supplier linking → Tier-N mapping |

Reading order: 1 → 2 → 3 → 4 → 5. Page 5 is self-contained if you only want the outcomes.

Final configuration (confirmed on seeds 43 and 42): label smoothing 0.1 + EMA 0.99, lr 5e-5, 7 epochs, 10% warmup.
All val 0.7591 / clean val 0.7304 vs original baseline 0.7162 / 0.7022 (**measured**, +0.043 / +0.028, CIs exclude 0).
