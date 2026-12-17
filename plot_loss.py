"""Plot training loss and validation loss/F1 per epoch from Trainer logs (logs/*_train.log).

Usage: uv run --no-project --with matplotlib python plot_loss.py OUT.png TITLE=LOG [TITLE=LOG ...]
Training loss is whatever the run logged (every `logging_steps`); validation is evaluated once per epoch.
With label smoothing both losses include the smoothing term, so their level is not comparable across runs, only their shape.
"""

import ast
import re
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"  # validated default slots 1-2, light surface


def parse(path):
    text = open(path, encoding="utf-8", errors="replace").read().replace("\r", "\n")
    train, val = {}, {}
    for m in re.finditer(r"\{'(?:loss|eval_loss)'[^{}]*\}", text):
        d = {k: float(v) for k, v in ast.literal_eval(m.group()).items()}
        if "loss" in d:
            train[d["epoch"]] = d["loss"]
        else:
            val[round(d["epoch"], 3)] = (d["eval_loss"], d["eval_f1"])
    return sorted(train.items()), sorted(val.items())


def main():
    out, runs = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
    fig, axes = plt.subplots(2, len(runs), figsize=(5.2 * len(runs), 6.4), squeeze=False,
                             gridspec_kw={"height_ratios": [2, 1]}, sharex="col")
    for col, (title, path) in enumerate(runs):
        train, val = parse(path)
        ax, axf = axes[0][col], axes[1][col]
        ax.plot(*zip(*train), color=BLUE, lw=2, marker="o" if len(train) < 10 else None, ms=8, label="training loss")
        ve = [e for e, _ in val]
        ax.plot(ve, [l for _, (l, _) in val], color=ORANGE, lw=2, marker="o", ms=8, label="validation loss")
        axf.plot(ve, [f for _, (_, f) in val], color=INK2, lw=2, marker="o", ms=8)
        best = min(val, key=lambda v: v[1][0])
        ax.annotate(f"min val loss\nepoch {best[0]:g}", (best[0], best[1][0]), textcoords="offset points",
                    xytext=(0, -34), ha="center", fontsize=9, color=INK2)
        axf.annotate(f"{val[-1][1][1]:.3f}", (ve[-1], val[-1][1][1]), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=9, color=INK)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_ylabel("loss", color=INK2)
        axf.set_ylabel("validation F1", color=INK2)
        axf.set_xlabel("epoch", color=INK2)
        axf.xaxis.set_major_locator(MaxNLocator(integer=True))
        for a in (ax, axf):
            a.grid(axis="y", color="#e6e6e6", lw=0.8)
            a.spines[["top", "right"]].set_visible(False)
            a.spines[["left", "bottom"]].set_color("#bbbbbb")
            a.tick_params(colors=INK2, labelsize=9)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
