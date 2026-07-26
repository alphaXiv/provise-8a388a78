# Do pixel answers reveal spatial skill? A bounded ProVisE reproduction

Spatial tests are usually graded from words, labels, or coordinates, which may hide what an image-making model can express directly. ProVisE instead asks a model to draw a constrained answer and uses a fixed task-specific program to read the pixels. We tested whether that interface changes the apparent strengths of spatial models and whether replacing the fixed reader with another vision-language model changes the result.

## Verdict

**Partially reproduced.** On a fixed 40-item public SpatialGen-Bench subset, the visual-answer model was 23.7 percentage points stronger on four directly externalizable tasks, but the two compositional tasks tied in aggregate: text led multihop by 20 points while visual led prediction by 20. The parser claim was strongly aligned: changing only the reader lowered the visual score from 66.8% to 38.8% and reversed its ordering against the 52.5% text baseline. Scope was five examples in each of eight tasks, with three stochastic passes used only as robustness checks.

![Task-level visual and text scores](images/primary_task_scores.png)

**How to read this figure.** Each row uses the benchmark’s released task metric; circles are protocol-constrained visual answers and squares are direct text answers. The number at right is visual minus text. The large grounding and trajectory gains support the interface claim, while the multihop result—but not prediction—supports the claimed compositional advantage.

## What was tested

We froze the public dataset at revision `4f777626…` and selected the first five records in depth, relationship, grounding, trajectory, counting, prediction, multihop, and orientation. The visual model was OpenRouter’s `nanobanana2` (Google Gemini 3.1 Flash Image / Nano Banana 2); the text model was Qwen3-VL-8B-Instruct. These replace the paper’s proprietary GPT Image 2 and GPT-5.4 systems, so this is a claim-level reproduction, not an exact leaderboard recreation.

Every generated image was read by the released ProVisE parser and scored by the released task metric. The same visual outputs were then read by one fixed universal substitute, Qwen2.5-VL-72B-Instruct. Re-running each deterministic parser twice provided a direct stability check.

![Scores grouped by capability](images/capability_groups.png)

The direct group averaged 88.7% visual versus 65.0% text. Compositional reasoning averaged 20.0% for both. For context, the paper’s full population comparison reports visual-minus-text gaps of +18.8 points in depth and +6.7 in relationship, but −9.4 in grounding and −5.8 in trajectory; its best listed text and visual systems score 61.04% and 54.49% overall. Our +14.3-point overall visual lead is therefore a result of different models and a small stratified slice, not a replication of those absolute leaderboard numbers.

## The reader changes the conclusion

![Fixed parser minus universal parser](images/parser_substitution.png)

With the fixed parsers, visual answers averaged 66.8%, ahead of text at 52.5%. The universal reader scored those identical images at 38.8%, putting visual last. Task effects ranged from a 100-point loss on grounding to a 20-point gain on counting and multihop. This agrees with the paper’s central direction—the reported universal parsers shift scores by 5.26–5.87 mean absolute points and correlate only 0.31–0.60 with ProVisE—while our larger 28.0-point aggregate shift shows that the substitution is especially unstable on this small slice.

The deterministic programs themselves repeated identically on all 39 generated primary outputs. A bookkeeping comparison in early direct-task logs represented relationship answers once as booleans and once as labels; this changes neither the parsed value nor score and is not counted as parser disagreement.

## What went wrong

![Failure attribution](images/failure_attribution.png)

Of 13 unsuccessful visual answers in the primary pass, 12 were valid images that encoded the wrong spatial answer and one image-generation request failed. Across all three passes, 44 of 53 failures (83.0%) were semantic, seven were generation failures, and two were parser failures. There were no protocol failures. Both views support the paper’s 88.03% valid-but-incorrect share.

![Primary and repeated model gaps](images/repeat_robustness.png)

Repeated image generation was variable, especially for multihop and orientation, but the outputs remained parser-valid. We therefore keep the first, predeclared pass as the headline instead of selecting the best repeat. The fixed sample count also makes every binary task item worth 20 points; individual task gaps have wide uncertainty.

## Assessment and reproduction

| Claim | Paper evidence | Observed evidence | Assessment | Compute cost |
|---|---:|---:|---|---|
| Visual interface exposes direct spatial skill | mixed full-population task gaps | direct group **+23.7 pp** visual | aligned on this subset | 4×4 GPUs; 5.7–8.3 min/shard |
| Text retains compositional advantage | text stronger on complex reasoning | multihop **+20 pp text**; prediction **+20 pp visual**; group tie | partially aligned | same primary shards |
| Universal parser changes scores/order | 5.26–5.87 pp MAE | **−28.0 pp**, ordering reversed | aligned | same primary shards |
| Most failures are semantic | **88.03%** | **92.3% primary; 83.0% pooled** | aligned | 12×4-GPU runs; 0.49 h campaign |

Runs used Kubernetes on NVIDIA RTX PRO 6000 Blackwell GPUs, peaking at 16 GPUs concurrently. The measured campaign elapsed wall time was **0.49 hours**; each shard used four GPUs. Exact prompts, fixed IDs, full per-item records, and plotting data are in the [self-contained notebook](notebook.py) and [results file](results.json). Important experiment branches are the [direct](https://github.com/alphaXiv/provise-8a388a78/tree/orx/dataset-download-fix-direct-shard), [grounding/trajectory](https://github.com/alphaXiv/provise-8a388a78/tree/orx/invalid-output-retention-grounding-shard), [counting/prediction](https://github.com/alphaXiv/provise-8a388a78/tree/orx/dataset-download-fix-reasoning-shard), and [multihop/orientation](https://github.com/alphaXiv/provise-8a388a78/tree/orx/dataset-download-fix-multihop-shard) branches.

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/alphaXiv/provise-8a388a78/blob/main/reports/provise-reproduction/notebook.py)

Molab: https://molab.marimo.io/github/alphaXiv/provise-8a388a78/blob/main/reports/provise-reproduction/notebook.py
