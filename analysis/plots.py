"""Render publication figures from aggregate statistics."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
NAVY, TEAL, RED = "#244A70", "#006B64", "#B24924"


def save(fig, name):
    for extension in ("pdf", "svg"):
        fig.savefig(FIGURES / f"{name}.{extension}", bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def timing():
    data = pd.read_csv(RESULTS / "effects.csv").query("unit == 'ms'")
    effects = data.set_index(["control", "subset"])
    panels = {
        "A   Graph minus behavior": [("behavior", r, r) for r in ("R4", "R5", "R7", "All")],
        "B   Same trials, different EEG windows": [
            ("behavior", "current_common", "Current − behavior"),
            ("behavior", "previous_common", "Previous − behavior"),
            ("previous", "All", "Current − previous"),
        ],
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 1.77), layout="constrained")
    for ax, (title, rows) in zip(axes, panels.items()):
        ax.axvline(0, color="#8796a5", ls="--", lw=0.8)
        for i, (reference, subset, _) in enumerate(rows):
            row = effects.loc[reference, subset]
            color = TEAL if subset == "All" else NAVY
            if row.high >= 0:
                color = RED
            ax.plot([row.low, row.high], [i, i], color=color, lw=1.55)
            ax.scatter(row.delta, i, s=24, color=color, zorder=3)
        ax.set_yticks(range(len(rows)), [row[-1] for row in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(-1.32, 0.42)
        ax.set_xticks([-1.2, -0.8, -0.4, 0, 0.4])
        ax.set_title(title, fontsize=8.5, fontweight="bold", loc="left")
        ax.set_xlabel("Difference in MAE (ms)")
    save(fig, "timing")


def sensitivity():
    channels = pd.read_csv(RESULTS / "electrodes.csv")
    times = pd.read_csv(RESULTS / "time.csv")
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(3.42, 2.77), layout="constrained")
    for panel in (ax, bx):
        panel.axhline(1, lw=0.6, color="grey", ls="--")
        panel.set_ylabel("Relative score")
    for key, name, color, style, marker in [
        ("rt", "Log RT", NAVY, "-", "o"), ("slow", "Slow response", RED, "--", "x")
    ]:
        ax.plot(range(1, 129), channels[key], color=color, lw=0.9, label=name, ls=style)
        scores = times[key].to_numpy().reshape(10, 25).mean(axis=1)
        bx.plot(np.arange(-2.375, 0, 0.25), scores, color=color, lw=1.1,
                marker=marker, ms=2.6, ls=style)
    ax.set_xlim(0, 130)
    ax.set_ylim(0, 7.3)
    ax.set_xticks([1, 20, 40, 60, 80, 100, 120])
    ax.set_xlabel("Electrode index")
    ax.legend(frameon=False, loc="upper left", fontsize=6.9)
    for i in channels.rt.nlargest(3).index:
        peak = max(channels.rt[i], channels.slow[i])
        ax.text(i + 1, peak + 0.3, channels.electrode[i], ha="center", fontsize=7)
    bx.set_xlim(-2.5, 0)
    bx.set_xlabel("Time relative to contrast change (s)")
    save(fig, "sensitivity")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    mpl.rcParams.update({
        "font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.labelcolor": "#192e42", "text.color": "#192e42", "axes.edgecolor": "#a2afb9",
        "xtick.color": "#364758", "ytick.color": "#364758", "ytick.major.size": 0,
    })
    timing()
    sensitivity()
