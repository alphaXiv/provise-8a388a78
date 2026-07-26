import marimo

__generated_with = "0.23.15"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    return mo, np, plt


@app.cell
def _(mo):
    mo.md(r"""
    # Show, don’t tell: a bounded ProVisE reproduction

    Spatial benchmarks normally ask models for words or coordinates. ProVisE instead lets an
    image generator answer by drawing under a fixed protocol, then uses deterministic code to
    recover the structured answer. This notebook contains the complete published evidence from
    a fresh 40-item SpatialGen-Bench reproduction; no expensive model calls are required.

    **Verdict: partially reproduced.** Visual answers led by **17.3 points** on directly
    drawable tasks, while text answers led by **22.2 points** on compositional tasks. Replacing
    fixed parsers with one universal vision-language model changed run scores by **22.2 points**
    on average in absolute value.
    """)
    return


@app.cell
def _():
    task_rows = [
        ("Depth", "Direct", 86.6667, 80.0, 60.0),
        ("Relationship", "Direct", 86.6667, 100.0, 86.6667),
        ("Grounding", "Direct", 86.6667, 80.0, 0.0),
        ("Trajectory", "Direct", 69.3221, 0.0, 58.2543),
        ("Counting", "Compositional", 53.3333, 100.0, 53.3333),
        ("Prediction", "Compositional", 13.3333, 0.0, 0.0),
        ("Multihop", "Compositional", 6.6667, 40.0, 20.0),
        ("Orientation", "Control", 40.0, 20.0, 0.0),
    ]
    group_rows = [
        ("Directly drawable", 82.3305, 65.0),
        ("Compositional", 24.4444, 46.6667),
    ]
    replicates = {
        "Direct": [90.0, 90.0, 80.0],
        "Grounding + trajectory": [87.3176, 69.5448, 77.1207],
        "Counting + prediction": [40.0, 40.0, 20.0],
        "Multihop + orientation": [50.0, 0.0, 20.0],
    }
    parser_deltas = [-20.0, -20.0, 0.0, -62.076, -41.5847, -42.941, 0.0, -30.0, 10.0, -30.0, 0.0, -10.0]
    failures = {"Semantic spatial error": 44, "Protocol noncompliance": 0, "Parser failure": 2, "Generation failure": 7}
    return failures, group_rows, parser_deltas, replicates, task_rows


@app.cell
def _(group_rows, np, plt):
    labels = [r[0] for r in group_rows]
    visual = [r[1] for r in group_rows]
    text = [r[2] for r in group_rows]
    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(8, 4.3))
    width = 0.32
    b1 = ax.bar(x - width / 2, visual, width, label="Visual answer", color="#167D9A")
    b2 = ax.bar(x + width / 2, text, width, label="Text answer", color="#E17C3A")
    ax.bar_label(b1, fmt="%.1f", padding=3)
    ax.bar_label(b2, fmt="%.1f", padding=3)
    ax.set(xticks=x, xticklabels=labels, ylabel="Mean released-metric score (%)", ylim=(0, 100))
    ax.set_title("Answer interfaces expose complementary strengths", loc="left")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    The headline averages use depth, relationship, grounding, and trajectory as directly
    drawable tasks; counting, prediction, and multihop form the compositional group.
    Orientation is shown below as a control but excluded from that contrast. Each task contains
    five fixed public examples and each visual condition has three independent generations.
    """)
    return


@app.cell
def _(mo, task_rows):
    mo.ui.table(
        [
            {
                "Task": task,
                "Group": group,
                "Visual (%)": round(visual, 1),
                "Text (%)": round(text, 1),
                "Universal parser (%)": round(universal, 1),
            }
            for task, group, visual, text, universal in task_rows
        ],
        pagination=False,
    )
    return


@app.cell
def _(mo, np, parser_deltas):
    mo.md(
        f"""
        ## Does parser choice matter?

        Across 12 paired run-level comparisons, a universal Qwen2.5-VL-72B parser changed the
        score by **{np.mean(np.abs(parser_deltas)):.1f} points on average in absolute value**
        (signed mean: {np.mean(parser_deltas):.1f}). The released deterministic parsers reproduced
        their recorded output on **113 of 113** generated answers. This isolates parser substitution
        as a measurement intervention rather than ordinary rerun noise.
        """
    )
    return


@app.cell
def _(failures, mo):
    total = sum(failures.values())
    mo.vstack(
        [
            mo.md("## Failure attribution"),
            mo.ui.table(
                [
                    {"Category": key, "Count": value, "Share (%)": round(100 * value / total, 1)}
                    for key, value in failures.items()
                ],
                pagination=False,
            ),
            mo.md(
                """
                **83.0%** of non-correct visual outcomes were validly parsed but spatially wrong,
                close in direction to the paper’s 88.03%. The reproduction’s 13.2% generation-failure
                share is much higher than the paper’s 0.06%, consistent with the service-backed model
                substitution and the uncertainty of only 53 failures.
                """
            ),
        ]
    )
    return


@app.cell
def _(mo, replicates):
    mo.md(
        f"""
        ## Replicate-level evidence

        - Direct: {replicates["Direct"]}
        - Grounding + trajectory: {replicates["Grounding + trajectory"]}
        - Counting + prediction: {replicates["Counting + prediction"]}
        - Multihop + orientation: {replicates["Multihop + orientation"]}

        The direct shards remain strongest, but the 0–50% spread for multihop plus orientation makes
        clear that this is a directional bounded reproduction, not a precise leaderboard estimate.
        """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Protocol, compute, and limitations

    The benchmark revision was pinned to `4f777db69601234b49ba7ce09a3b153ef8d0afd8`.
    Nano Banana 2 (`google/gemini-3.1-flash-image-preview`) supplied visual answers;
    Qwen3-VL-8B-Instruct supplied text answers; Qwen2.5-VL-72B-Instruct was the universal parser.

    All formal evidence ran on OpenResearch Kubernetes with NVIDIA RTX PRO 6000 Blackwell GPUs.
    Four 4-GPU shards reached 16 concurrent GPUs. Twelve successful jobs accumulated 1.159
    harness-hours; the observed Kubernetes campaign wall time was 0.489677 hours.

    This substitutes for the paper’s proprietary GPT Image 2 and GPT-5.4 systems and evaluates
    40 of 470 benchmark examples. A full reproduction needs exact endpoints, the complete
    dataset, more seeds, and the paper’s full parser panel.

    [Detailed report](https://github.com/alphaXiv/provise-8a388a78/blob/main/reports/provise-reproduction/report.md)
    · [Paper](https://arxiv.org/abs/2607.21072)
    """)
    return


if __name__ == "__main__":
    app.run()
