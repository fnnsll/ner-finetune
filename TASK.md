# Task: improve a multilingual NER fine-tuning baseline

Restated from the original take-home brief (paraphrased; data path adapted to this repo).

## 1. Overview
A small project fine-tunes the multilingual encoder [`jhu-clsp/mmBERT-small`](https://huggingface.co/jhu-clsp/mmBERT-small)
for named-entity recognition and already produces a working baseline. The task is not to build it from scratch but to
analyse the baseline, find what limits its quality, and improve the results.

Scoring happens offline on a held-out test split that is not in the repository: the submitted model is run through the
same metrics (precision, recall, F1) and compared with the baseline.

## 2. Data
A HuggingFace `DatasetDict` on disk (`data/ner_dataset/` in this repo). It declares `train` and `test` splits, but only
`train` is provided; `test` is withheld for scoring. The baseline therefore carves a deterministic 10% validation slice
out of `train` (seed 42) for local iteration.

| field | type | description |
|---|---|---|
| `id` | string | unique document id |
| `language` | string | ISO language code (e.g. `en`, `de`, `zh`) |
| `text` | string | raw document text |
| `text_split` | list[string] | pre-tokenized words (model input) |
| `ner_labels` | list[string] | BIO tag per word, aligned to `text_split` |

## 3. Baseline code
- `train_minimal.py`: loads the data, carves the validation split, tokenizes and aligns labels, fine-tunes mmBERT-small,
  prints validation metrics, saves model + tokenizer to `mmbert-ner-output/<timestamp>/`.
- `eval_minimal.py`: reloads a saved run and reports precision / recall / F1 (seqeval) on the same validation split.

## 4. Run
```bash
uv sync
uv run python train_minimal.py
uv run python eval_minimal.py
```

## 5. Requirements and deliverables
Goal: improve on the baseline fine-tuning performance. The base model must stay `jhu-clsp/mmBERT-small`.

Deliverables, in one results directory:
- **Final weights**, to be scored on the held-out test split; `eval_minimal.py` must run on them unchanged.
- **Training code** that produced those weights from the same base model; it will be rerun.
- **Exact commands** to reproduce the best configuration end to end. Verification runs on Linux, so the code must be
  fully runnable and any setup (e.g. the virtual environment) documented.
- **Short report**: changes made, rationale, baseline vs new validation metrics, and what to explore with more time.

How this repo answers it: [`REPORT.md`](REPORT.md) (report), `train.py` (training code), `reproduce.sh` (commands).
