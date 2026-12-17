# 3. Fine-tuning mechanics

Fine-tuning = start from the pretrained weights, add the random 7-label head, and train *all* weights on our labelled documents.

## 3.1 The training loop (HF `Trainer`)
For each **step**:
1. Take a **batch** of 16 documents (tokenized, padded to the longest in the batch).
2. **Forward pass**: model → logits for every token.
3. **Loss**: cross-entropy between logits and gold labels, averaged over scored tokens (`-100` ignored). Low when the model puts high probability on the right tag.
4. **Backward pass**: gradients = how each weight should change to reduce the loss.
5. **Optimizer step** (AdamW) updates the weights.

One **epoch** = one pass over all training docs. With 3,081 train docs and batch 16: 193 steps per epoch (**measured** via step counts).
After each epoch the Trainer evaluates on validation (per-epoch F1 in our logs).

## 3.2 The dials
| dial | baseline | ours (best) | what it controls |
|---|---|---|---|
| learning rate (lr) | 2e-5 | 5e-5 | size of each weight update |
| epochs | 3 | 7 | how many passes over the data |
| warmup | 0 | 10% of steps | lr ramps up from 0 at the start (protects pretrained weights from a random-head shock) |
| lr schedule | linear decay to 0 | same | lr shrinks steadily to 0 by the last step |
| batch size | 16 | 16 | docs per step; noise of each update |
| weight decay | 0 | 0 | AdamW shrink of weights each step |
| label smoothing | 0 | 0.1 | page 5 |
| EMA | off | 0.99 | page 5 |
| max training length | 256 | 256 | tokens per doc seen in training |
| seed | 42 | 42/43 | head init, batch order |

**AdamW**: an optimizer that adapts each weight's step size from running averages of its gradients (and of their squares); the "W" is decoupled weight decay.

**Learning rate × epochs interact**: with linear decay, more epochs also means a slower-decaying lr. "7 epochs" is a different schedule, not just 2 more epochs of the 5-epoch run.

## 3.3 Under-fitting vs over-fitting (what we observed)
- **Baseline (2e-5, 3 ep)**: F1 still rising at epoch 3 → under-trained (**measured**: 0.678 → 0.712 → 0.717).
- **5e-5, 5 ep**: validation *loss* bottoms out at epoch 2 and rises after, while F1 keeps improving to epoch 4–5 (**measured**).
  Rising loss with stable F1 = **overconfidence**: the model's wrong predictions become very confident. This motivated the regularizers on page 5 (EMA, FGM, label smoothing).
- **With label smoothing**: F1 keeps rising through epoch 5 and plateaus 5–7 (**measured**).

## 3.4 Mixed precision (fp16)
Training runs most maths in 16-bit floats (faster, less memory) with a master fp32 copy of the weights and loss scaling to avoid underflow.
Evaluation runs in fp32 (F8). Scores at fp16 vs fp32 eval differ in the 4th decimal (**measured**).

## 3.5 Length-grouped batches
`train_sampling_strategy="group_by_length"`: batches contain documents of similar length, so less padding is computed.
**Measured**: ~1.5× faster alone, ~1.74× with sdpa attention; no quality effect.

## 3.6 Seeds and run-to-run noise
The seed fixes the random head initialization and the batch order. Two runs differing only in seed differ by ~0.006 F1 (**measured**).
Same seed + same settings reproduce **exactly** on our setup (**measured**: identical per-epoch F1 when only an unrelated EMA copy was added).
Rule we use: a change must beat its same-seed reference by ≳ +0.012–0.015 on clean validation and keep the same sign on a second seed (page 4).

## 3.7 Checkpoint saved
After training: `trainer.save_model` writes `config.json` + `model.safetensors` + tokenizer files. `train.py` then reloads with eager attention and scores,
exactly as `eval_minimal.py` does. With `--ema`, the averaged weights are saved to `<run>/ema0.99/` as a second complete checkpoint.
