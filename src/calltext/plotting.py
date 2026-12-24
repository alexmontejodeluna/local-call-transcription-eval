"""Draw the README figures from `results/metrics.json`."""

from __future__ import annotations

import json

from .assets import ROOT
from .experiments import RECOGNISERS, RESULTS
from .recognisers import NAMES
from .study import REWRITTEN

INK, MUTED, GRID, BLUE, ORANGE, VIOLET = "#191919", "#666666", "#dfe3e8", "#257de0", "#f47230", "#6a4ce2"
METHODS = [("rules+model", "Ordinary detectors", ORANGE), (REWRITTEN, "Digits first, then ordinary detectors", VIOLET),
           ("rules+model+spoken", "This project", BLUE)]


def draw() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
    m = json.loads((RESULTS / "metrics.json").read_text())
    (ROOT / "assets").mkdir(exist_ok=True)
    left(plt, m)
    speed(plt, m)


def clean(ax, grid: str = "x") -> None:
    for side in ax.spines.values():
        side.set_visible(False)
    ax.grid(axis=grid, color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def left(plt, m: dict) -> None:
    c = m["calls"]
    rows = ["perfect, spoken", *sorted(RECOGNISERS, key=lambda n: -c["sources"][n]["redactors"]["rules+model"]["left"])]
    fig, ax = plt.subplots(figsize=(10.5, 5.6), dpi=160)
    for y, source in enumerate(reversed(rows)):
        xs = [100 * c["sources"][source]["redactors"][k]["left"] / c["values"] for k, _, _ in METHODS]
        ax.plot([min(xs), max(xs)], [y, y], color=GRID, lw=5, solid_capstyle="round", zorder=1)
        for x, (_, label, colour) in zip(xs, METHODS):
            ax.scatter([x], [y], s=120, color=colour, edgecolor="white", linewidth=2, zorder=3, label=label if y == 0 else None)
        ax.annotate(f"{xs[0]:.0f}%", (xs[0], y), (12, 0), textcoords="offset points", va="center", fontsize=11)
        ax.annotate(f"{xs[2]:.1f}%", (xs[2], y), (0, 11), textcoords="offset points", ha="center", fontsize=11, fontweight="bold")
        if xs[1] - xs[2] > 4 and xs[0] - xs[1] > 4:
            ax.annotate(f"{xs[1]:.0f}%", (xs[1], y), (0, 11), textcoords="offset points", ha="center", fontsize=11)
    ax.set_yticks(range(len(rows)), [NAMES.get(r, "Perfect transcript,\nas spoken") for r in reversed(rows)])
    ax.set_xlim(-2, 86)
    ax.set_ylim(-0.6, len(rows) - 0.35)
    ax.set_xticks(range(0, 81, 20), [f"{v}%" for v in range(0, 81, 20)])
    ax.set_xlabel(f"Personal values that can still be read, of {c['values']} spoken in {c['calls']} calls")
    clean(ax)
    fig.suptitle("Detectors made for documents miss what people say aloud", x=0.02, y=0.975, ha="left", fontsize=17, fontweight="bold")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.01, 0.925), ncols=3, frameon=False, handletextpad=0.2, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(ROOT / "assets" / "what_is_left.png")
    plt.close(fig)


def speed(plt, m: dict) -> None:
    heard = m["speech"]["read, phone channel"]["recognisers"]
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=160)
    for n in RECOGNISERS:
        x, (y, lo, hi) = m["speed"][n]["audio_hours_in_8h"], (100 * v for v in heard[n]["wer"])
        ax.plot([x, x], [lo, hi], color=MUTED, lw=1.5, zorder=2)
        ax.scatter([x], [y], s=110, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        above = n == "qwen3-asr"
        ax.annotate(NAMES[n], (x, hi if above else y), (0, 6) if above else (11, 0), textcoords="offset points", va="bottom" if above else "center",
                    ha="center" if above else "left", fontsize=11)
    ax.set_xlim(0, 1.32 * max(v["audio_hours_in_8h"] for v in m["speed"].values()))
    ax.set_ylim(0, None)
    ax.set_yticks(range(0, 31, 10), [f"{v}%" for v in range(0, 31, 10)])
    ax.set_xlabel("Hours of audio transcribed in 8 hours on two CPU cores")
    ax.set_ylabel("Word error rate, phone channel")
    clean(ax, "both")
    fig.suptitle("Accuracy and speed of five recognisers without a GPU", x=0.02, y=0.97, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(ROOT / "assets" / "accuracy_and_speed.png")
    plt.close(fig)
