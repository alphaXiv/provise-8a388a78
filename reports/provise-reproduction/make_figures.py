"""Render the reader-facing figures from the frozen reproduction summary."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).parent
OUT = HERE / "images"
OUT.mkdir(exist_ok=True)
DATA = json.loads((HERE / "results.json").read_text())

INK = "#17212b"
VISUAL = "#e76f51"
TEXT = "#277da1"
UNIVERSAL = "#8d99ae"
GRID = "#d9e2e8"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 14,
        "axes.labelsize": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def finish(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


rows = DATA["primary"]["task_scores"]
tasks = [row["task"].replace("relationship", "relation") for row in rows]
visual = np.array([row["visual"] * 100 for row in rows])
text = np.array([row["text"] * 100 for row in rows])
universal = np.array([row["universal"] * 100 for row in rows])

# Figure 1: paired task-level headline result.
fig, ax = plt.subplots(figsize=(9.4, 5.4))
y = np.arange(len(tasks))
ax.hlines(y, np.minimum(visual, text), np.maximum(visual, text), color=GRID, lw=4)
ax.scatter(visual, y, s=85, color=VISUAL, label="visual-answer model", zorder=3)
ax.scatter(text, y, s=85, color=TEXT, marker="s", label="text-output VLM", zorder=3)
for idx, (v, t) in enumerate(zip(visual, text)):
    ax.text(max(v, t) + 2.0, idx, f"{v - t:+.0f}", va="center", fontsize=9)
ax.set_yticks(y, tasks)
ax.invert_yaxis()
ax.set_xlim(-2, 108)
ax.set_xlabel("released task score (%)   ·   right-hand labels: visual − text")
ax.set_title("Pixel answers lead on grounding and trajectory; multihop favors text")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.14),
    frameon=False,
    ncols=2,
)
finish(fig, "primary_task_scores.png")

# Figure 2: the prespecified capability grouping.
groups = {
    "Directly externalizable\n(4 tasks)": [0, 1, 2, 3],
    "Compositional reasoning\n(2 tasks)": [5, 6],
}
g_visual = [visual[indexes].mean() for indexes in groups.values()]
g_text = [text[indexes].mean() for indexes in groups.values()]
fig, ax = plt.subplots(figsize=(7.6, 4.4))
x = np.arange(len(groups))
width = 0.31
bars1 = ax.bar(x - width / 2, g_visual, width, color=VISUAL, label="visual answer")
bars2 = ax.bar(x + width / 2, g_text, width, color=TEXT, label="text answer")
for bars in (bars1, bars2):
    ax.bar_label(bars, fmt="%.1f", padding=3)
for idx, (v, t) in enumerate(zip(g_visual, g_text)):
    ax.text(idx, max(v, t) + 11, f"gap {v - t:+.1f} pp", ha="center", weight="bold")
ax.set_xticks(x, list(groups))
ax.set_ylim(0, 112)
ax.set_ylabel("mean task score (%)")
ax.set_title("The interface advantage appears only where answers externalize directly")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.legend(frameon=False, loc="upper right")
finish(fig, "capability_groups.png")

# Figure 3: deterministic parser versus one universal VLM parser.
delta = visual - universal
fig, ax = plt.subplots(figsize=(9.2, 4.8))
colors = [VISUAL if value >= 0 else UNIVERSAL for value in delta]
bars = ax.bar(np.arange(len(tasks)), delta, color=colors)
ax.bar_label(bars, fmt="%+.0f", padding=3)
ax.axhline(0, color=INK, lw=1)
ax.set_xticks(np.arange(len(tasks)), tasks, rotation=28, ha="right")
ax.set_ylabel("fixed parser − universal parser (points)")
fixed_mean = visual.mean()
universal_mean = universal.mean()
text_mean = text.mean()
ax.set_title(
    f"Parser substitution flips aggregate ordering: "
    f"fixed {fixed_mean:.1f} > text {text_mean:.1f} > universal {universal_mean:.1f}"
)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.spines[["top", "right", "left"]].set_visible(False)
finish(fig, "parser_substitution.png")

# Figure 4: attribution across all three visual-generation passes.
failures = DATA["primary"]["all_passes_visual_failures"]
labels = ["valid semantic error", "generation failure", "protocol failure", "parser failure"]
values = [
    failures["valid_semantic"],
    failures["generation"],
    failures["protocol"],
    failures["parser"],
]
colors = [VISUAL, "#f4a261", UNIVERSAL, TEXT]
fig, ax = plt.subplots(figsize=(8.4, 4.2))
bars = ax.bar(np.arange(len(labels)), values, color=colors)
ax.bar_label(bars, padding=3, weight="bold")
ax.set_xticks(
    np.arange(len(labels)),
    ["valid semantic", "generation", "protocol", "parser"],
)
ax.set_ylabel("failed visual answers")
ax.set_ylim(0, 49)
ax.set_title("44 of 53 failures were valid outputs with the wrong spatial answer")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.spines[["top", "right", "left"]].set_visible(False)
finish(fig, "failure_attribution.png")

# Figure 5: primary versus stochastic repeats, as available.
primary_shards = {
    "depth + relation": 0.90 - 0.90,
    "grounding + trajectory": 0.8731756953571841 - 0.40,
    "counting + prediction": 0.40 - 0.50,
    "multihop + orientation": 0.50 - 0.30,
}
aliases = {
    ("depth", "relationship"): "depth + relation",
    ("grounding", "trajectory"): "grounding + trajectory",
    ("counting", "prediction"): "counting + prediction",
    ("multihop", "orientation"): "multihop + orientation",
}
repeat_points: dict[str, list[float]] = {key: [] for key in primary_shards}
for run in DATA["repeat_runs"]:
    key = aliases[tuple(run["tasks"])]
    repeat_points[key].append((run["visual_mean"] - run["text_mean"]) * 100)
fig, ax = plt.subplots(figsize=(9.0, 4.6))
for idx, (label, primary_gap) in enumerate(primary_shards.items()):
    ax.scatter(primary_gap * 100, idx, marker="D", s=80, color=INK, zorder=3)
    points = repeat_points[label]
    if points:
        offsets = np.linspace(-0.10, 0.10, len(points))
        ax.scatter(points, idx + offsets, s=65, color=VISUAL, alpha=0.85, zorder=3)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(np.arange(len(primary_shards)), list(primary_shards))
ax.invert_yaxis()
ax.set_xlabel("visual − text score (percentage points)")
ax.set_title("Grounding advantage persists; other shard gaps vary across repeats")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.scatter([], [], marker="D", s=70, color=INK, label="predeclared primary")
ax.scatter([], [], s=60, color=VISUAL, label="repeat")
ax.legend(frameon=False, loc="lower right")
finish(fig, "repeat_robustness.png")
