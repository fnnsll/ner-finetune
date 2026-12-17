"""Fine-tune jhu-clsp/mmBERT-small for token-classification (NER) on the local dataset.

Run with: uv run python train_minimal.py
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import torch
from datasets import Dataset, DatasetDict
from seqeval.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
)

MODEL_ID = "jhu-clsp/mmBERT-small"
DATA_DIR = "data/ner_dataset"
OUTPUT_BASE_DIR = "mmbert-ner-output"
MAX_LENGTH = 256  # max number of tokens in a sequence
VALIDATION_SPLIT = 0.1  
SPLIT_SEED = 42  


def load_train_validation(data_dir: str = DATA_DIR) -> DatasetDict:
    """Load the dataset and carve a validation split out of ``train``.

    Only the on-disk ``train`` split is used; any other split (e.g. ``test``)
    is ignored. The split is deterministic (fixed seed) so that train_minimal
    and eval_minimal evaluate on exactly the same validation rows.

    Args:
        data_dir: Path to the saved DatasetDict on disk.

    Returns:
        A DatasetDict with ``train`` and ``validation`` splits.
    """
    train = Dataset.load_from_disk(f"{data_dir}/train")
    split = train.train_test_split(test_size=VALIDATION_SPLIT, seed=SPLIT_SEED)
    return DatasetDict({"train": split["train"], "validation": split["test"]})


def build_label_list(dataset: DatasetDict) -> list[str]:
    """Collect the sorted set of NER tag strings present in the dataset.

    Args:
        dataset: The loaded DatasetDict with a string ``ner_labels`` sequence feature.

    Returns:
        The sorted list of unique label strings (e.g. ``["B-LOC", ..., "O"]``).
    """
    labels: set[str] = set()
    for split in dataset:
        for row in dataset[split]["ner_labels"]:
            labels.update(row)
    return sorted(labels)


def tokenize_and_align_labels(
    examples: dict[str, Any],
    tokenizer: PreTrainedTokenizerFast,
    label2id: dict[str, int],
    max_length: int = MAX_LENGTH,
) -> dict[str, Any]:
    """Tokenize pre-split words and align word-level NER tags to subword tokens.

    The first subword of each word receives the word's label id; subword
    continuations and special tokens receive ``-100`` so they are ignored by
    the loss and metrics.

    Args:
        examples: A batch with ``text_split`` (list of word lists) and
            ``ner_labels`` (list of tag-string lists).
        tokenizer: A fast tokenizer supporting ``word_ids``.
        label2id: Mapping from tag string to integer id.
        max_length: Maximum sequence length for truncation.

    Returns:
        The tokenizer output augmented with an aligned integer ``labels`` field.
    """
    tokenized = tokenizer(
        examples["text_split"],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
    )

    aligned_labels: list[list[int]] = []
    for i, tags in enumerate(examples["ner_labels"]):
        word_ids = tokenized.word_ids(batch_index=i)
        previous_word_id: int | None = None
        label_ids: list[int] = []
        for word_id in word_ids:
            if word_id is None:
                label_ids.append(-100)
            elif word_id != previous_word_id:
                label_ids.append(label2id[tags[word_id]])
            else:
                label_ids.append(-100)
            previous_word_id = word_id
        aligned_labels.append(label_ids)

    tokenized["labels"] = aligned_labels
    return tokenized


def make_compute_metrics(label_list: list[str]):
    """Build a ``compute_metrics`` function bound to the given label list.

    Args:
        label_list: Ordered list of tag strings indexed by label id.

    Returns:
        A function that maps Trainer predictions to precision/recall/F1 via seqeval.
    """

    def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=-1)

        true_predictions: list[list[str]] = []
        true_labels: list[list[str]] = []
        for prediction, label in zip(predictions, labels):
            pred_seq: list[str] = []
            label_seq: list[str] = []
            for pred_id, label_id in zip(prediction, label):
                if label_id == -100:
                    continue
                pred_seq.append(label_list[pred_id])
                label_seq.append(label_list[label_id])
            true_predictions.append(pred_seq)
            true_labels.append(label_seq)

        return {
            "precision": precision_score(true_labels, true_predictions),
            "recall": recall_score(true_labels, true_predictions),
            "f1": f1_score(true_labels, true_predictions),
        }

    return compute_metrics


def main() -> None:
    """Run the full training and validation-evaluation flow, then save the model."""
    run_output_dir = f"{OUTPUT_BASE_DIR}/{datetime.now():%Y%m%d-%H%M%S}"
    print("Loading dataset...")
    dataset = load_train_validation()
    print(f"Training dataset size: {len(dataset['train'])} examples")
    label_list = build_label_list(dataset)
    label2id = {label: i for i, label in enumerate(label_list)}
    id2label = {i: label for i, label in enumerate(label_list)}
    print(f"Found {len(label_list)} labels: {label_list}")

    print(f"Loading tokenizer and tokenizing ({MODEL_ID})...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenized_dataset = dataset.map(
        tokenize_and_align_labels,
        batched=True,
        remove_columns=dataset["train"].column_names,
        fn_kwargs={"tokenizer": tokenizer, "label2id": label2id},
    )

    print("Loading model...")
    # attn_implementation="eager" avoids ModernBERT's Flash Attention 2 path,
    # which is unavailable on CPU/MPS, keeping the script runnable on any machine.
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_ID,
        num_labels=len(label_list),
        id2label=id2label,
        label2id=label2id,
        attn_implementation="eager",
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=run_output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=16,
        learning_rate=2e-5,
        eval_strategy="epoch",
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        data_collator=data_collator,
        compute_metrics=make_compute_metrics(label_list),
    )

    print("Starting training...")
    trainer.train()

    print("Running final evaluation...")
    print(trainer.evaluate())

    print(f"Saving model to {run_output_dir}...")
    trainer.save_model(run_output_dir)
    tokenizer.save_pretrained(run_output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
