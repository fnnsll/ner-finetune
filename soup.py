"""Uniform model soup: average the weights of fine-tuned runs into one standard checkpoint.

Usage: uv run python soup.py OUT_DIR RUN_DIR [RUN_DIR ...]
Runs must share architecture and label mapping (same base model, same training config).
"""

import sys

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer


def main() -> None:
    out_dir, run_dirs = sys.argv[1], sys.argv[2:]
    models = [AutoModelForTokenClassification.from_pretrained(d) for d in run_dirs]
    assert all(m.config.id2label == models[0].config.id2label for m in models), "label mappings differ"
    states = [m.state_dict() for m in models]
    soup = {k: torch.stack([s[k].float() for s in states]).mean(0).to(states[0][k].dtype) for k in states[0]}
    models[0].load_state_dict(soup)
    models[0].save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(run_dirs[0]).save_pretrained(out_dir)
    print(f"Averaged {len(run_dirs)} runs -> {out_dir}")


if __name__ == "__main__":
    main()
