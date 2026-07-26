#!/usr/bin/env python3
"""Render the five figures used by the reader-facing report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "results.json").read_text())
OUT = HERE / "images"
OUT.mkdir(exist_ok=True)

BLUE = "#167D9A"
ORANGE = "#E17C3A"
PURPLE = "#7656A6"
GRAY = "#667085"


def finish(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


groups = DATA["group_mean_percent"]
labels = ["Directly drawable", "Compositional"]
x = np.arange(2)
fig, ax = plt.subplots(figsize=(8.2, 4.6))
w = 0.32
visual = [groups["direct"]["visual"], groups["compositional"]["visual"]]
text = [groups["direct"]["text"], groups["compositional"]["text"]]
b1 = ax.bar(x - w / 2, visual, w, label="Visual answer", color=BLUE)
b2 = ax.bar(x + w / 2, text, w, label="Text answer", color=ORANGE)
ax.bar_label(b1, fmt="%.1f", padding=3)
ax.bar_label(b2, fmt="%.1f", padding=3)
ax.set_xticks(x, labels)
ax.set_ylabel("Mean released-metric score (%)")
ax.set_ylim(0, 100)
ax.legend(frameon=False, ncols=2, loc="upper right")
ax.set_title("The answer interface changes which spatial skills look strongest", loc="left")
ax.spines[["top", "right"]].set_visible(False)
finish(fig, "headline_groups.png")


tasks = list(DATA["task_mean_percent"])
task_data = DATA["task_mean_percent"]
y = np.arange(len(tasks))
fig, ax = plt.subplots(figsize=(8.6, 5.5))
for i, task in enumerate(tasks):
    v, t = task_data[task]["visual"], task_data[task]["text"]
    ax.plot([v, t], [i, i], color="#CCD2D8", lw=3, zorder=1)
ax.scatter([task_data[t]["visual"] for t in tasks], y, s=70, color=BLUE, label="Visual answer", zorder=2)
ax.scatter([task_data[t]["text"] for t in tasks], y, s=70, color=ORANGE, marker="s", label="Text answer", zorder=2)
ax.axhline(3.5, color="#98A2B3", lw=1, ls="--")
ax.text(101, 1.5, "direct", va="center", color=GRAY)
ax.text(101, 5.5, "reasoning/control", va="center", color=GRAY)
ax.set_yticks(y, [t.replace("_", " ").title() for t in tasks])
ax.invert_yaxis()
ax.set_xlim(-3, 112)
ax.set_xlabel("Three-replicate mean score (%)")
ax.legend(frameon=False, ncols=2, loc="lower right")
ax.set_title("Task-level effects are complementary, not uniform", loc="left")
ax.spines[["top", "right", "left"]].set_visible(False)
finish(fig, "task_profile.png")


rep = DATA["replicate_macro_percent"]
shards = ["direct", "grounding_trajectory", "reasoning", "multihop_orientation"]
fixed = [np.mean(rep[s]["visual"]) for s in shards]
universal = [np.mean(rep[s]["universal"]) for s in shards]
y = np.arange(4)
fig, ax = plt.subplots(figsize=(8.4, 4.7))
for i in range(4):
    ax.plot([fixed[i], universal[i]], [i, i], color="#CCD2D8", lw=4)
ax.scatter(fixed, y, s=80, color=BLUE, label="Fixed task parser", zorder=2)
ax.scatter(universal, y, s=80, color=PURPLE, marker="D", label="Universal VLM parser", zorder=2)
ax.set_yticks(y, ["Depth + relationship", "Grounding + trajectory", "Counting + prediction", "Multihop + orientation"])
ax.invert_yaxis()
ax.set_xlim(-3, 100)
ax.set_xlabel("Mean score (%)")
ax.legend(frameon=False, ncols=2, loc="lower right")
ax.set_title("A universal parser materially changes measured performance", loc="left")
ax.spines[["top", "right", "left"]].set_visible(False)
finish(fig, "parser_sensitivity.png")


observed_counts = DATA["visual_failure_attribution"]
cats = ["semantic_spatial_error", "protocol_noncompliance", "parser_failure", "generation_failure"]
pretty = ["Semantic", "Protocol", "Parser", "Generation"]
obs = np.array([observed_counts[c] for c in cats], dtype=float)
obs = 100 * obs / obs.sum()
paper = np.array([DATA["paper_failure_attribution_percent"][c] for c in cats])
colors = [BLUE, "#D4A72C", PURPLE, "#A8B2BD"]
fig, ax = plt.subplots(figsize=(8.4, 4.2))
left = np.zeros(2)
for name, color, vals in zip(pretty, colors, np.array([paper, obs]).T):
    ax.barh(["Paper", "Reproduction"], vals, left=left, label=name, color=color)
    left += vals
ax.set_xlim(0, 100)
ax.set_xlabel("Share of non-correct visual outcomes (%)")
ax.legend(frameon=False, ncols=4, loc="lower center", bbox_to_anchor=(0.5, -0.34))
ax.set_title("Most visual failures remain semantic spatial errors", loc="left")
ax.spines[["top", "right", "left"]].set_visible(False)
finish(fig, "failure_attribution.png")


fig, ax = plt.subplots(figsize=(8.4, 4.7))
display = ["Direct", "Ground + trajectory", "Counting + prediction", "Multihop + orientation"]
for i, shard in enumerate(shards):
    vals = rep[shard]["visual"]
    ax.plot([1, 2, 3], vals, marker="o", lw=2, label=display[i])
ax.set_xticks([1, 2, 3])
ax.set_xlabel("Independent visual-generation replicate")
ax.set_ylabel("Visual shard score (%)")
ax.set_ylim(-3, 100)
ax.legend(frameon=False, ncols=2, loc="lower left")
ax.set_title("Three replicates expose uncertainty hidden by a single run", loc="left")
ax.spines[["top", "right"]].set_visible(False)
finish(fig, "replicate_stability.png")
