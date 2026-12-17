"""Task-adaptive pretraining: continue mmBERT-small's masked-LM objective on the training texts (no labels).

Only the train portion is used (validation texts are excluded so validation stays unseen).
Fine-tune from the output with: uv run python train.py --init-from <OUT_DIR>

Run: uv run python tapt.py --out mmbert-tapt
"""

from __future__ import annotations

import argparse

import torch
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

from train_minimal import MAX_LENGTH, MODEL_ID, load_train_validation


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--mlm-prob", type=float, default=0.3, help="mmBERT/ModernBERT pretrain with 30% masking")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attn", default="sdpa")
    parser.add_argument("--max-steps", type=int, default=-1, help="debug: stop early")
    args = parser.parse_args()

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    train = load_train_validation()["train"]
    tokenized = train.map(
        lambda b: tokenizer(b["text"], truncation=True, max_length=MAX_LENGTH),
        batched=True,
        remove_columns=train.column_names,
    )
    # sparse_prediction: compute vocab logits only at masked positions (256k vocab would otherwise dominate memory).
    model = AutoModelForMaskedLM.from_pretrained(MODEL_ID, attn_implementation=args.attn, sparse_prediction=True)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.out,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            per_device_train_batch_size=args.batch_size,
            learning_rate=args.lr,
            warmup_steps=0.06,
            save_strategy="no",
            logging_steps=50,
            fp16=torch.cuda.is_available(),
            train_sampling_strategy="group_by_length",
            seed=args.seed,
            report_to="none",
        ),
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm_probability=args.mlm_prob),
    )
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"Saved adapted encoder to {args.out}")


if __name__ == "__main__":
    main()
