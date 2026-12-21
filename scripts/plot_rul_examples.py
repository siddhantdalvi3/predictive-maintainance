"""Draw predicted vs true remaining useful life for a few test engines.

Usage:
    uv run python scripts/plot_rul_examples.py \
        reports/robustness/diagnostics_FD001.csv docs/rul_examples.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PRED, TRUE = "#257de0", "#9c9c9c"


def main(diagnostics_path: str, out_path: str, engines: int = 4) -> None:
    diag = pd.read_csv(diagnostics_path)
    subset = Path(diagnostics_path).stem.split("_")[-1]
    # The engines with the longest records show the whole degradation curve.
    chosen = diag.groupby("unit_id")["cycle"].max().nlargest(engines).index.sort_values()

    fig, axes = plt.subplots(1, engines, figsize=(9, 3), dpi=200, sharey=True)
    for ax, unit in zip(axes, chosen, strict=True):
        engine = diag[diag["unit_id"] == unit].sort_values("cycle")
        ax.plot(engine["cycle"], engine["rul"], color=TRUE, linewidth=2, linestyle="--",
                label="True (capped at 130)")
        ax.plot(engine["cycle"], engine["pred_rul"], color=PRED, linewidth=1.5,
                label="Predicted")
        ax.set_title(f"Engine {unit}", color=INK, fontsize=9)
        ax.set_xlabel("Cycle", color=MUTED, fontsize=8)
        ax.tick_params(colors=MUTED, labelsize=7.5, length=0)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    axes[0].set_ylabel("Remaining life (cycles)", color=MUTED, fontsize=8)
    axes[0].set_ylim(0, None)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=2, frameon=False, fontsize=8,
               labelcolor=INK)
    fig.suptitle(f"Predicted vs true remaining life, {subset} test engines",
                 x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")


if __name__ == "__main__":
    main(*sys.argv[1:3])
