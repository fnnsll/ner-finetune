"""Fine-tune jhu-clsp/mmBERT-small for NER with configurable settings.

Reuses the data split, label, alignment and metric helpers from train_minimal.py,
so validation rows and scoring are identical to the baseline.

Train:          uv run python train.py
Evaluate only:  uv run python train.py --eval-only mmbert-ner-output/<run> --eval-lengths 256 512
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from datetime import datetime
from functools import partial

import torch
from datasets import concatenate_datasets
from seqeval.metrics.sequence_labeling import get_entities
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from train_minimal import (
    MODEL_ID,
    OUTPUT_BASE_DIR,
    build_label_list,
    load_train_validation,
    make_compute_metrics,
    tokenize_and_align_labels,
)


def find_leaks(train, validation, threshold: float = 0.5, n: int = 5) -> tuple[set[int], set[int]]:
    """Find train/validation document pairs with word ``n``-gram Jaccard similarity >= ``threshold``.

    Returns (leaked validation indices, train indices that leak into validation).
    At 0.5 this catches the 48 exact duplicates plus 2 near-duplicates; lower values only match templates.
    """

    def shingles(words: list[str]) -> set[tuple[str, ...]]:
        return {tuple(words[i : i + n]) for i in range(max(1, len(words) - n + 1))}

    train_shingles = [shingles(words) for words in train["text_split"]]
    val_leaks, train_leaks = set(), set()
    for i, words in enumerate(validation["text_split"]):
        s = shingles(words)
        for j, t in enumerate(train_shingles):
            if len(s & t) / len(s | t) >= threshold:
                val_leaks.add(i)
                train_leaks.add(j)
    return val_leaks, train_leaks


def build_mention_pool(train) -> dict[tuple[str, str], list[list[str]]]:
    """Map (language, entity type) and ("*", entity type) to the list of mention word sequences in ``train``."""
    pool = defaultdict(list)
    for words, tags, lang in zip(train["text_split"], train["ner_labels"], train["language"]):
        for ent_type, start, end in get_entities(list(tags)):
            mention = list(words[start : end + 1])
            pool[(lang, ent_type)].append(mention)
            pool[("*", ent_type)].append(mention)
    return dict(pool)


def replace_entities(words, tags, lang, pool, p: float, rng: random.Random, min_pool: int = 20):
    """Swap each distinct entity surface (prob ``p``) for a same-type mention, consistently across the doc.

    Untagged repeats of a replaced surface are replaced too (tags stay O), preserving the doc's labeling habit.
    Replacements come from the same language when its pool has >= ``min_pool`` mentions, else any language.
    """
    spans = get_entities(list(tags))
    swap = {}
    for ent_type, start, end in spans:
        surface = tuple(words[start : end + 1])
        if surface in swap or rng.random() >= p:
            swap.setdefault(surface, None)
            continue
        candidates = pool.get((lang, ent_type), [])
        if len(candidates) < min_pool:
            candidates = pool[("*", ent_type)]
        swap[surface] = rng.choice(candidates)
    swap = {k: v for k, v in swap.items() if v is not None and list(k) != v}
    if not swap:
        return list(words), list(tags)

    tagged = {start: (ent_type, end) for ent_type, start, end in spans}
    new_words, new_tags, i = [], [], 0
    while i < len(words):
        if i in tagged:
            ent_type, end = tagged[i]
            surface = tuple(words[i : end + 1])
            mention = swap.get(surface, list(surface))
            new_words += mention
            new_tags += [f"B-{ent_type}"] + [f"I-{ent_type}"] * (len(mention) - 1)
            i = end + 1
            continue
        for surface, mention in swap.items():  # untagged repeat of a swapped surface
            if tuple(words[i : i + len(surface)]) == surface and all(tags[j] == "O" for j in range(i, i + len(surface))):
                new_words += mention
                new_tags += ["O"] * len(mention)
                i += len(surface)
                break
        else:
            new_words.append(words[i])
            new_tags.append(tags[i])
            i += 1
    return new_words, new_tags


def mask_entities(words, tags, p: float, rng: random.Random, mask_token: str):
    """Replace every word of each tagged mention (prob ``p`` per mention) with ``mask_token``; tags unchanged."""
    words = list(words)
    for _, start, end in get_entities(list(tags)):
        if rng.random() < p:
            words[start : end + 1] = [mask_token] * (end + 1 - start)
    return words, list(tags)


class AugmentedDataset(torch.utils.data.Dataset):
    """Training set with on-the-fly entity replacement and/or masking: same size, a new variant on every access."""

    def __init__(self, train, tokenizer, label2id, max_length: int, replace_p: float, mask_p: float, seed: int):
        self.rows = train.to_list()
        self.pool = build_mention_pool(train)
        self.tokenizer, self.label2id, self.max_length = tokenizer, label2id, max_length
        self.replace_p, self.mask_p = replace_p, mask_p
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        words, tags = row["text_split"], row["ner_labels"]
        if self.replace_p > 0:
            words, tags = replace_entities(words, tags, row["language"], self.pool, self.replace_p, self.rng)
        if self.mask_p > 0:
            words, tags = mask_entities(words, tags, self.mask_p, self.rng, self.tokenizer.mask_token)
        batch = tokenize_and_align_labels(
            {"text_split": [words], "ner_labels": [tags]}, self.tokenizer, self.label2id, self.max_length
        )
        return {k: v[0] for k, v in batch.items()}


class EMACallback(TrainerCallback):
    """Keep an exponential moving average of the weights for each decay in ``decays`` (shadow copies on the model's device).

    Decay ramps as min(beta, (1 + t) / (10 + t)) so the untrained starting weights fade out quickly.
    Only the shadow weights are averaged; training itself is unchanged.
    """

    def __init__(self, decays: list[float]):
        self.decays = decays

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        # Built here, after the Trainer has moved the model to its device.
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.shadows = {beta: [p.detach().clone().float() for p in self.params] for beta in self.decays}

    def on_step_end(self, args, state, control, **kwargs):
        t = state.global_step
        current = [p.detach().float() for p in self.params]
        for beta, shadow in self.shadows.items():
            torch._foreach_lerp_(shadow, current, 1 - min(beta, (1 + t) / (10 + t)))

    @torch.no_grad()
    def copy_to(self, model, beta: float) -> None:
        for p, s in zip(self.params, self.shadows[beta]):
            p.copy_(s)


class FGMTrainer(Trainer):
    """Adversarial training with FGM (Miyato et al. 2017): after the normal backward pass, nudge the input embedding
    matrix by ``eps`` along its normalized gradient, backprop the loss on the perturbed embeddings too, then restore.

    The optimizer step uses the sum of clean and adversarial gradients. The saved model is unchanged in form.
    """

    def __init__(self, *args, fgm_eps: float, **kwargs):
        super().__init__(*args, **kwargs)
        self.fgm_eps = fgm_eps

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        emb = model.get_input_embeddings().weight
        norm = emb.grad.norm()  # fp16 loss scaling cancels out in the normalization
        if not torch.isfinite(norm) or norm == 0:
            return loss  # overflow step (skipped by the scaler anyway) or no signal
        ids = inputs["input_ids"].unique().to(emb.device)  # only these rows have gradient
        backup = emb.data[ids].clone()
        with torch.no_grad():
            emb[ids] += self.fgm_eps * emb.grad[ids] / norm
        super().training_step(model, inputs, num_items_in_batch)
        with torch.no_grad():
            emb[ids] = backup  # exact restore (add/subtract would leave rounding drift)
        return loss  # log the clean loss, comparable with other runs


def evaluate(model, tokenizer, validation, max_length: int, output_dir: str) -> dict[str, float]:
    """Score the model on validation with inputs truncated at ``max_length`` (fp32, like eval_minimal)."""
    label_list = [model.config.id2label[i] for i in range(model.config.num_labels)]
    label2id = {label: i for i, label in enumerate(label_list)}
    tokenized = validation.map(
        partial(tokenize_and_align_labels, tokenizer=tokenizer, label2id=label2id, max_length=max_length),
        batched=True,
        remove_columns=validation.column_names,
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir=output_dir, per_device_eval_batch_size=8, report_to="none"),
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
        compute_metrics=make_compute_metrics(label_list),
    )
    metrics = trainer.predict(tokenized).metrics
    return {k: round(metrics[f"test_{k}"], 4) for k in ("precision", "recall", "f1")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-length", type=int, default=256, help="training length; per-epoch eval also uses it, final scoring uses --eval-lengths")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.0)
    parser.add_argument("--full", action="store_true", help="final model: train on train + validation (no validation scoring)")
    parser.add_argument("--dedup", action="store_true", help="drop train docs that leak into validation + duplicate train texts")
    parser.add_argument("--entity-replace", type=float, default=0.0, help="on-the-fly same-type entity replacement prob")
    parser.add_argument("--entity-mask", type=float, default=0.0, help="on-the-fly prob of masking each entity mention")
    parser.add_argument("--init-from", default=MODEL_ID, help="encoder weights to start from (e.g. a domain-adapted MLM checkpoint)")
    parser.add_argument("--ema", type=float, nargs="*", default=[], help="EMA decays; each saved to <run>/ema<beta>")
    parser.add_argument("--fgm-eps", type=float, default=0.0, help="FGM adversarial perturbation size on embeddings (0 = off)")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="label smoothing factor (eval loss is then smoothed too)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="")
    parser.add_argument("--attn", default="sdpa", help="training attention; saved weights are identical, eval uses eager")
    parser.add_argument("--group-by-length", action="store_true", help="batch similar lengths (~1.5x faster)")
    parser.add_argument("--eval-lengths", type=int, nargs="+", default=[256])
    parser.add_argument("--eval-only", metavar="MODEL_DIR")
    args = parser.parse_args()

    validation = load_train_validation()["validation"]

    if args.eval_only:
        tokenizer = AutoTokenizer.from_pretrained(args.eval_only)
        model = AutoModelForTokenClassification.from_pretrained(args.eval_only, attn_implementation="eager")
        for length in args.eval_lengths:
            print(f"eval@{length}: {evaluate(model, tokenizer, validation, length, args.eval_only)}")
        return

    set_seed(args.seed)  # before model init, so the classifier head is reproducible
    run_dir = f"{OUTPUT_BASE_DIR}/{datetime.now():%Y%m%d-%H%M%S}{'-' + args.tag if args.tag else ''}"
    dataset = load_train_validation()
    label_list = build_label_list(dataset)
    if args.dedup:
        _, train_leaks = find_leaks(dataset["train"], dataset["validation"])
        seen, keep = set(), []
        for i, text in enumerate(dataset["train"]["text"]):
            if i not in train_leaks and text not in seen:
                keep.append(i)
            seen.add(text)
        print(f"dedup: train {len(dataset['train'])} -> {len(keep)} docs")
        dataset["train"] = dataset["train"].select(keep)
    if args.full:
        dataset["train"] = concatenate_datasets([dataset["train"], dataset["validation"]])
        print(f"full: training on train + validation = {len(dataset['train'])} docs")
    label2id = {label: i for i, label in enumerate(label_list)}
    id2label = dict(enumerate(label_list))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenized = dataset.map(
        tokenize_and_align_labels,
        batched=True,
        remove_columns=dataset["train"].column_names,
        fn_kwargs={"tokenizer": tokenizer, "label2id": label2id, "max_length": args.max_length},
    )
    model = AutoModelForTokenClassification.from_pretrained(
        args.init_from, num_labels=len(label_list), id2label=id2label, label2id=label2id, attn_implementation=args.attn
    )

    ema = EMACallback(args.ema) if args.ema else None
    trainer = (partial(FGMTrainer, fgm_eps=args.fgm_eps) if args.fgm_eps > 0 else Trainer)(
        model=model,
        callbacks=[ema] if ema else None,
        args=TrainingArguments(
            output_dir=run_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=8,
            learning_rate=args.lr,
            label_smoothing_factor=args.label_smoothing,
            warmup_steps=args.warmup_ratio,  # float < 1 = fraction of total steps (transformers 5)
            eval_strategy="no" if args.full else "epoch",
            logging_steps=25,  # dense training-loss curve for plot_loss.py
            save_strategy="no",
            fp16=torch.cuda.is_available(),
            seed=args.seed,
            train_sampling_strategy="group_by_length" if args.group_by_length else "random",
            report_to="none",
        ),
        train_dataset=(
            AugmentedDataset(
                dataset["train"], tokenizer, label2id, args.max_length, args.entity_replace, args.entity_mask, args.seed
            )
            if args.entity_replace > 0 or args.entity_mask > 0
            else tokenized["train"]
        ),
        eval_dataset=None if args.full else tokenized["validation"],
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
        compute_metrics=make_compute_metrics(label_list),
    )
    trainer.train()
    trainer.save_model(run_dir)
    tokenizer.save_pretrained(run_dir)
    saved = {"": run_dir}
    for beta in args.ema:
        ema.copy_to(model, beta)
        saved[f"ema{beta}"] = f"{run_dir}/ema{beta}"
        trainer.save_model(saved[f"ema{beta}"])
        tokenizer.save_pretrained(saved[f"ema{beta}"])

    results = {"args": vars(args), "history": trainer.state.log_history}
    for name, path in saved.items() if not args.full else []:  # validation was trained on with --full
        # Final scoring uses eager attention, exactly as eval_minimal.py loads the checkpoint.
        model = AutoModelForTokenClassification.from_pretrained(path, attn_implementation="eager")
        for length in args.eval_lengths:
            key = f"eval@{length}" + (f"-{name}" if name else "")
            results[key] = evaluate(model, tokenizer, validation, length, path)
            print(f"{key}: {results[key]}")
    with open(f"{run_dir}/results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
