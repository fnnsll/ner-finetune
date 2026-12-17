# 2. The NER task and how it is scored

## 2.1 Named-entity recognition as token classification
NER = find spans of text that name a **person (PER)**, **organization (ORG)** or **location (LOC)**.
We treat it as *token classification*: the model assigns one tag to every word, and entity spans are read off the tag sequence.

## 2.2 BIO tags
Seven labels (**config** `id2label`): `B-PER I-PER B-ORG I-ORG B-LOC I-LOC O`.
- `B-X` = first word of an entity of type X ("Begin"); `I-X` = continuation ("Inside"); `O` = not an entity.
- Example: `Angela/B-PER Merkel/I-PER visited/O New/B-LOC York/I-LOC`.
- Class balance (**measured**): O = 91% of tags; ORG is the largest entity type (18,135), then LOC (9,858), PER (5,988).

## 2.3 From words to subwords: label alignment
Our data comes pre-split into words; the tokenizer splits words further into subword pieces. `tokenize_and_align_labels` (`train_minimal.py`):
- The **first piece** of each word gets the word's label.
- Continuation pieces and special tokens get `-100` → ignored by the loss and by scoring.
- Inputs longer than `MAX_LENGTH` (256) tokens are **truncated**; words past the cut get no label and are **not scored**.

Consequence (**measured**): at 256 tokens 18% of words and 13.4% of entities are never seen in training or scored. The grader imports
the same function and `MAX_LENGTH`, so their test is scored the same way.

## 2.4 The model's decision
For every scored first-piece the model outputs 7 numbers (logits); the prediction is the **argmax** (largest logit).
There is no constraint that `I-PER` must follow `B-PER`; any tag sequence is possible. No thresholds, no post-processing (condition F6).

## 2.5 The metric: seqeval entity-level F1
`seqeval` (default, "lenient" mode) turns tag sequences into entity spans and compares spans:
- **True positive** = predicted span with exactly the same start, end and type as a gold span.
- **Precision** = TP / predicted spans; **recall** = TP / gold spans; **F1** = harmonic mean = 2·TP / (predicted + gold).
- Micro-averaged over all entities in all documents.
- Lenient mode (**measured**): `I-PER I-PER` vs gold `B-PER I-PER` still counts as a match → B vs I at a span start is free; type and boundaries are what matter.
- A partial match (right type, one word short) counts as **both** a false positive and a false negative.

## 2.6 Fixed evaluation conditions (what we cannot change)
| # | condition | source |
|---|---|---|
| F1 | Base model `jhu-clsp/mmBERT-small` | brief |
| F2 | Loaded with `AutoModelForTokenClassification`, eager attention → no custom head, no CRF | `eval_minimal.py` |
| F3 | Tokenizer loaded from our model dir | `eval_minimal.py` |
| F4 | Labels = our `config.id2label`, must cover all 7 tags | `eval_minimal.py` |
| F5 | `MAX_LENGTH` and alignment imported from `train_minimal.py` → keep 256 in the shipped copy | `eval_minimal.py` |
| F6 | First-piece argmax, no post-processing | `train_minimal.py` |
| F7 | seqeval default (lenient) entity micro-F1 | `train_minimal.py` |
| F8 | fp32, batch 8, eager | `eval_minimal.py` |
| F9 | Hidden test split, same schema | brief |

Everything that changes the **weights** is ours: data used, loss, schedule, regularization, augmentation, number of epochs, etc.
Every method on page 5 respects F1–F9: the shipped checkpoint is always a plain token-classification model.
