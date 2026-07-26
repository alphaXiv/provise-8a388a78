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
    # Do pixel answers reveal spatial skill?

    Spatial benchmarks usually demand words, option labels, or coordinates. ProVisE asks an
    image-making model to draw a constrained answer, then uses a fixed program to recover the
    prediction. This notebook contains the measured evidence from our public, bounded
    SpatialGen-Bench reproduction; no expensive model run is required.

    **Verdict: partially reproduced.** Pixel answers led by 23.7 points on directly
    externalizable tasks, but compositional reasoning tied overall. Replacing the fixed
    parser with a universal vision-language model lowered the same visual outputs by 28.0
    points and reversed model ordering.
    """)
    return


@app.cell
def _():
    # Embedded evidence from four predeclared primary Kubernetes shards (five items/task).
    tasks = [
        "depth",
        "relationship",
        "grounding",
        "trajectory",
        "counting",
        "prediction",
        "multihop",
        "orientation",
    ]
    visual = [80.0, 100.0, 100.0, 74.635, 60.0, 20.0, 20.0, 80.0]
    text = [80.0, 100.0, 80.0, 0.0, 100.0, 0.0, 40.0, 20.0]
    universal = [40.0, 100.0, 0.0, 50.483, 80.0, 0.0, 40.0, 0.0]
    groups = ["direct", "direct", "direct", "direct", "other", "compositional", "compositional", "other"]
    return groups, tasks, text, universal, visual


@app.cell
def _(np, plt, tasks, text, visual):
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(tasks))
    ax.hlines(y, np.minimum(visual, text), np.maximum(visual, text), color="#d9e2e8", lw=4)
    ax.scatter(visual, y, s=80, color="#e76f51", label="visual answer", zorder=3)
    ax.scatter(text, y, s=80, marker="s", color="#277da1", label="text answer", zorder=3)
    ax.set(yticks=y, yticklabels=tasks, xlim=(-2, 105), xlabel="released task score (%)")
    ax.invert_yaxis()
    ax.grid(axis="x", color="#d9e2e8")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(frameon=False)
    ax.set_title("Primary task scores")
    fig
    return


@app.cell
def _(groups, mo, np, text, visual):
    direct = np.array(groups) == "direct"
    compositional = np.array(groups) == "compositional"
    direct_gap = np.mean(np.array(visual)[direct]) - np.mean(np.array(text)[direct])
    reasoning_gap = np.mean(np.array(visual)[compositional]) - np.mean(np.array(text)[compositional])
    mo.md(
        f"""
        ## 1. Separate task type from answer interface

        The directly externalizable group—depth, relationship, grounding, and trajectory—averaged
        **{direct_gap:+.1f} visual-minus-text points**. Prediction and multihop averaged
        **{reasoning_gap:+.1f} points**: multihop favored text, but prediction favored visual by
        the same amount. With only five items per task, one binary item moves a score by 20 points.
        """
    )
    return


@app.cell
def _(mo, np, tasks, text, universal, visual):
    fixed_mean = np.mean(visual)
    text_mean = np.mean(text)
    universal_mean = np.mean(universal)
    parser_delta = np.array(visual) - np.array(universal)
    mo.md(
        f"""
        ## 2. Hold outputs fixed and change only the reader

        Fixed ProVisE parsers scored visual outputs at **{fixed_mean:.1f}%**. Qwen2.5-VL-72B,
        acting as a universal reader on the identical outputs, scored **{universal_mean:.1f}%**;
        direct text answers scored **{text_mean:.1f}%**. The ordering therefore changes from
        `visual > text` to `text > visual`.

        Task-level fixed-minus-universal shifts:

        {mo.as_html(dict(zip(tasks, [round(x, 1) for x in parser_delta])))}
        """
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Attribute failures before interpreting accuracy

    The primary visual pass produced 13 unsuccessful answers. Twelve were valid,
    deterministically parsed images with the wrong spatial answer; one request produced no
    image. Across all three passes, **44 of 53 failures (83.0%) were semantic**; seven were
    generation failures and two were parser failures. The paper reports 88.03% semantic
    failures. Deterministic parser repeats agreed on all 113 generated outputs checked.

    | Failure type | Count |
    |---|---:|
    | Valid semantic error | 44 |
    | Generation failure | 7 |
    | Protocol failure | 0 |
    | Deterministic parser failure | 2 |
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. What this does and does not establish

    This is a claim-level reproduction on a fixed 40-item subset, not the paper's full
    31-system leaderboard. We substituted Nano Banana 2 and Qwen3-VL-8B for proprietary GPT
    Image 2 and GPT-5.4. Three stochastic passes diagnose generation variance; the first pass
    remains the primary result.

    Formal runs used Kubernetes, four GPUs per shard, on NVIDIA RTX PRO 6000 Blackwell
    hardware, with 16 GPUs at peak concurrency. Full per-item evidence is printed in terminal
    logs by `scripts/reproduce_claims.py`; the public report links the exact experiment
    branches and measured campaign wall time.
    """)
    return


if __name__ == "__main__":
    app.run()
