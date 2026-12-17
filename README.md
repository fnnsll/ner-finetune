# mmBERT NER fine-tuning

Improving a multilingual NER baseline built on [`jhu-clsp/mmBERT-small`](https://huggingface.co/jhu-clsp/mmBERT-small)
(BIO tags `O, B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC`, 32 languages, news text).
The base model and evaluation script are fixed, so every gain has to come from *how* the model is fine-tuned.

## Results (original assessment data)

All numbers in this repo (`REPORT.md`, `RESULTS.md`, `FINDINGS.md`, `docs/`, `logs/`) were measured on the **original assessment
dataset**: 3,424 multilingual news documents (32 languages), scored on a fixed 10% validation slice (343 docs) exactly as
`eval_minimal.py` does (seqeval entity-level micro P/R/F1, inputs truncated at 256 tokens).

| model | precision | recall | **F1** | F1, duplicate-free val (293 docs) |
|---|---|---|---|---|
| Baseline (`train_minimal.py`) | 0.7180 | 0.7144 | **0.7162** | 0.7022 |
| Final recipe, seed 43 | 0.7727 | 0.7480 | **0.7601** | 0.7312 |
| Final recipe (256-token training), seed 42 | 0.7646 | 0.7560 | **0.7603** | 0.7299 |

Gain **+0.044 F1** on both seeds (paired document-bootstrap 95% CI [+0.030, +0.059]); +0.029 / +0.028 on duplicate-free
validation (CIs exclude 0). Recipe: lr 5e-5 + 10% warmup, label smoothing 0.1, EMA of weights (0.99), 7 epochs, 512-token training.
The assessment's own held-out test split was scored by the assessors and is not reported here.

### Training and validation loss

![Training and validation loss, and validation F1, per epoch](docs/loss_curves.png)

From `logs/baseline_train.log` and `logs/ls01-len512-lr5e-5-ep7-wu10-s43_train.log` (`plot_loss.py`). What it shows, and what it does not:
- **Validation F1 never drops**: it rises every epoch and levels off at epochs 6–7 (0.752 last-step weights; 0.760 with EMA). There is no
  sign of overfitting in the metric we optimise.
- **Validation loss is flat to slightly rising after epoch 3** (0.515 → 0.530 in the final recipe; 0.090 → 0.093 at epoch 3 of the
  baseline). That is the usual pattern of mild over-confidence: the model gets more certain on tokens it gets wrong while getting
  more entities right. It is a calibration effect, not a loss of accuracy, but it is not "no overfitting at all".
- **Training loss is sparse**: these runs logged it every 500 steps only (1–2 points). `train.py` now logs every 25 steps; a dense
  curve needs a rerun. Loss levels differ between the panels because label smoothing adds a constant-like term to both losses.

> **About the data — candidly:** the original dataset is **not included and cannot be reproduced from this repo**. It came with the
> assessment, it is not a public benchmark that we could identify (2025 news articles with hashed IDs; its schema matches no public
> NER set we checked), and its rows are full copyrighted news articles. So this repo replaces it with a **public stand-in built from
> [MultiNERD](https://huggingface.co/datasets/Babelscape/multinerd)** (`fetch_data.py`, see [Data](#data)). The stand-in was chosen to
> resemble the original (same size, document length, tag set and entity density), but it differs in languages, text genre and entity
> mix, so **numbers on it will not match the table above**. Results of the recipe on the stand-in: _not yet run_.

| file | what |
|---|---|
| [`TASK.md`](TASK.md) | the task brief: goal, data, constraints, deliverables |
| [`REPORT.md`](REPORT.md) | summary: changes, rationale, baseline vs final metrics, rejected methods |
| [`FINDINGS.md`](FINDINGS.md) | narrative findings (label noise, train/val leakage, unseen-name gap) |
| [`RESULTS.md`](RESULTS.md) | full experiment log, every run with numbers |
| [`PLAN.md`](PLAN.md), [`EDA.md`](EDA.md) | experiment plan and data analysis |
| [`docs/`](docs/README.md) | concept notes: model, NER evaluation, fine-tuning, leakage, each method tried |
| `train_minimal.py`, `eval_minimal.py` | baseline training / evaluation (`eval_minimal.py` reads `model/`) |
| `train.py` | improved training script (`--help` lists all flags) |
| `plot_loss.py` | loss / validation-F1 curves from training logs |
| `score.py` | paired bootstrap comparison of runs, incl. duplicate-free validation |
| `analysis_*.py`, `calibrate.py`, `soup.py`, `tapt.py`, `eda.py` | analyses and side experiments |
| `rocm_run.py`, `run_job*.sh` | local helpers for an AMD Radeon 780M iGPU (ROCm); not needed elsewhere |
| `logs/` | raw logs behind the numbers in `RESULTS.md` |

## Data

The dataset is **not included**. The scripts expect a HuggingFace `DatasetDict` saved with `save_to_disk` at
`data/ner_dataset/`, with a `train` split of these fields:

| field | type | description |
|---|---|---|
| `id` | string | document id |
| `language` | string | ISO code (`en`, `de`, `zh`, …) |
| `text` | string | raw text (`" ".join(text_split)`) |
| `text_split` | list[string] | whitespace-split words (model input) |
| `ner_labels` | list[string] | one BIO tag per word |

`uv run python fetch_data.py` builds the public stand-in from [MultiNERD](https://huggingface.co/datasets/Babelscape/multinerd)
(CC BY-NC-SA 4.0, downloaded, not redistributed here) and writes `data/ner_dataset/{train,test}`:

| | original assessment data | MultiNERD stand-in |
|---|---|---|
| train docs / words | 3,424 / 765k | 3,424 / 809k |
| test split | withheld by the assessors | 513 docs (from MultiNERD's test split) |
| languages | 32 (en 38%) | 10 (same relative proportions, scaled to 3,424 docs) |
| text | news articles, ≤250 words | Wikipedia/Wikinews sentences, consecutive ones packed to ≤250 words |
| entity-tagged words | 9.0% | 9.5% |
| entity mix | ORG 53%, LOC 29%, PER 18% | LOC 44%, PER 40%, ORG 16% (other MultiNERD types → `O`) |
| labels | provided | automatic (silver) |

Data-specific findings in this repo (near-duplicate leakage, untagged repeated mentions, the 32-language long tail) do not carry over to the stand-in.
Validation is a deterministic 10% slice of `train` (seed 42), so numbers will differ on other data.

## Setup and usage

Dependencies are managed with [uv](https://docs.astral.sh/uv/). Scripts pick CUDA → Apple MPS → CPU automatically.

```bash
uv sync
uv run python train_minimal.py   # baseline → mmbert-ner-output/
uv run python train.py --max-length 512 --epochs 7 --lr 5e-5 --warmup-ratio 0.1 \
    --label-smoothing 0.1 --ema 0.99 --seed 43 --group-by-length --tag check-s43   # final recipe, held-out val
uv run python score.py mmbert-ner-output/<baseline-run> mmbert-ner-output/<run>-check-s43/ema0.99   # compare with CIs
bash reproduce.sh                # final model on train+val → model/, then eval_minimal.py
```

`EPOCHS=0.01 bash reproduce.sh` smoke-tests the whole pipeline in about a minute on CPU.
