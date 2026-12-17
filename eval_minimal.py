"""Run inference with the fine-tuned NER model on the validation split.

Reports precision, recall, and F1. Run after train_minimal.py with:
    uv run python eval_minimal.py
"""

from __future__ import annotations

from functools import partial

from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
)

from train_minimal import (
    load_train_validation,
    make_compute_metrics,
    tokenize_and_align_labels,
)

# Point this at a specific training run subdir produced by train_minimal.py,
# e.g. "mmbert-ner-output/20260630-104930".
MODEL_DIR = "model"  # weights from reproduce.sh, or any mmbert-ner-output/<run>

def main() -> None:
    """Load the saved model, run inference on validation, and print metrics."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_DIR,
        attn_implementation="eager",
    )

    label_list = [model.config.id2label[i] for i in range(model.config.num_labels)]
    label2id = {label: i for i, label in enumerate(label_list)}

    dataset = load_train_validation()
    validation = dataset["validation"]
    tokenized_validation = validation.map(
        partial(tokenize_and_align_labels, tokenizer=tokenizer, label2id=label2id),
        batched=True,
        remove_columns=validation.column_names,
    )

    trainer = Trainer(
        model=model,
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
        compute_metrics=make_compute_metrics(label_list),
    )

    predictions = trainer.predict(tokenized_validation)
    metrics = predictions.metrics

    print(f"precision: {metrics['test_precision']:.4f}")
    print(f"recall:    {metrics['test_recall']:.4f}")
    print(f"f1:        {metrics['test_f1']:.4f}")


if __name__ == "__main__":
    main()
