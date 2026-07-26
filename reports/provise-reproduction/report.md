# Reproducing ProVisE’s interface effect on spatial reasoning

Spatial benchmarks usually force every model to answer with words or coordinates, even when an image generator could communicate more naturally by drawing, pointing, or marking pixels. ProVisE proposes fixed visual answer protocols and deterministic readers so that pixel-producing models can be evaluated without a second model judging them. This reproduction asks whether that interface change reveals complementary strengths on public SpatialGen-Bench examples, and whether the choice of parser itself changes the conclusion.

**Verdict — partially reproduced.** On a fixed 40-item subset, Nano Banana 2’s visual answers led Qwen3-VL-8B text answers by **17.3 points** on directly drawable tasks (82.3% versus 65.0%), while text led by **22.2 points** on compositional tasks (46.7% versus 24.4%). A universal Qwen2.5-VL-72B parser changed a run’s score by **22.2 points on average in absolute value**, and **83.0%** of non-correct visual outcomes were valid but semantically wrong. This tests the paper’s directional mechanism, not its proprietary-model leaderboard: four tasks × five examples form each broad group, generation was repeated three times, and open/service-backed substitutes replace GPT Image 2 and GPT-5.4.

![Grouped answer-interface result](images/headline_groups.png)

**How to read this:** higher is better under each task’s released metric. Visual answers are relatively stronger when the result can be directly externalized as pixels; text retains the advantage when several relations must be composed. The reversal, rather than either model’s overall score, is the target claim.

## What was measured

We pinned public SpatialGen-Bench revision `4f777d…` and selected the first five stable IDs from eight tasks. Depth, relationship, grounding, and trajectory formed the directly drawable group; counting, prediction, and multihop formed the compositional group. Orientation was retained as a direct/control task but excluded from the headline grouping because it does not match the paper’s named contrast cleanly.

The visual system was Nano Banana 2 (`google/gemini-3.1-flash-image-preview`) through the released ProVisE adapter. Qwen3-VL-8B-Instruct produced original-space text answers. Released deterministic parsers and metrics scored visual outputs; Qwen2.5-VL-72B-Instruct was the fixed universal-parser substitution. Sample IDs, prompts, task contracts, and metrics were unchanged across all three visual replicates.

The committed harness downloads only the pinned benchmark paths, freezes IDs before inference, and sends each generated image through the released task parser and metric. It prints a terminal evidence block containing per-item predictions, validity, paired outcomes, and failure categories. One consequential guard retains malformed predictions as invalid zero-score outcomes instead of aborting a shard; it does not repair or reinterpret them.

![Per-task profile](images/task_profile.png)

The aggregate hides important exceptions. Visual answering led on depth (+6.7), grounding (+6.7), trajectory (+69.3), prediction (+13.3), and orientation (+20.0), but not relationship (−13.3). Text strongly led counting (+46.7) and multihop (+33.3). Thus the broad direct/compositional reversal aligns with the claim, while a claim that every directly drawable task improves would not.

## Parser choice is part of the measurement

![Fixed versus universal parser](images/parser_sensitivity.png)

Substituting one universal VLM parser reduced the visual mean by 20.6 points overall. Across 12 run-level comparisons, the mean absolute change was 22.2 points; grounding plus trajectory moved most. The shift was not a uniform penalty: one reasoning run improved by 10 points and three runs were unchanged. Rankings among the four shard means also changed—fixed-parser ordering was direct > grounding/trajectory > counting/prediction > multihop/orientation, whereas the universal parser swapped the two reasoning shards.

As a control, rerunning every deterministic parse produced exactly the recorded structure on **113/113 generated outputs**. That supports the paper’s narrower claim that fixed readers remove judge-model variation; it does not imply that every protocol is equally easy for a generator to follow.

## What went wrong in visual answers

![Failure attribution](images/failure_attribution.png)

Of 53 non-correct visual outcomes, 44 were validly parsed but spatially wrong, two were parser failures, seven were generation/service failures, and none were classified as protocol noncompliance. The observed **83.0% semantic share** is close in direction to the paper’s 88.03%, while generation failures were much higher than the paper’s 0.06%. The small sample and service-backed substitute make that tail estimate especially uncertain.

![Replicate stability](images/replicate_stability.png)

The three independent generations also show why the result should be read as directional. Direct and grounding/trajectory shards were consistently strongest, but multihop/orientation ranged from 0% to 50%. The text baseline was deterministic in these runs; the visual model’s sampling and occasional service failures dominate the visible variance.

## Claim-by-claim assessment

| Claim | Paper evidence | Observed evidence | Assessment |
|---|---:|---:|---|
| Pixel answers reveal relative strength on directly externalizable tasks | Visual population: depth +18.85 and relationship +6.74 points over text population | Visual 82.3 vs text 65.0 across four direct tasks | Aligned at grouped level; mixed by task |
| Text retains compositional-reasoning advantage | Text population advantage at reasoning level: 17.63 points | Text 46.7 vs visual 24.4 across counting, prediction, multihop | Aligned |
| Universal parsing changes scores/order | Parser MAE 5.26–5.87 and rank correlation 0.31–0.60 in paper ablation | 22.2-point mean absolute run change; shard ordering changed | Aligned, larger under substitution |
| Most failures are semantic, not parser/protocol failures | 88.03% semantic | 83.0% semantic; 3.8% parser; 0% protocol | Aligned; generation tail diverged |

## Compute and limits

All formal evidence ran on **OpenResearch Kubernetes** using **NVIDIA RTX PRO 6000 Blackwell** GPUs. Four 4-GPU shards ran concurrently for a **16-GPU peak**; 12 successful jobs accumulated 1.159 harness-hours, with 4.4–8.3 minutes per job. End-to-end wall time for the fresh recovery attempt, including setup, reruns, analysis, and publication, was **0.8 hours**.

This is a bounded paired test, not a full 470-example or 31-system reproduction. It cannot resolve narrow task differences, and the proprietary systems were unavailable. A full-scale check still needs the paper’s exact GPT Image 2/GPT-5.4 endpoints, all benchmark samples, more generation seeds, and the paper’s complete parser panel.

[Open the self-contained notebook](../../notebooks/provise_reproduction.py) · [Open in Molab](https://molab.marimo.io/github/alphaXiv/provise-8a388a78/blob/main/notebooks/provise_reproduction.py) · [Paper](https://arxiv.org/abs/2607.21072)
