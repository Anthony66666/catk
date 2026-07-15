# Handoff

## Current State

The pairwise Sinkhorn SceneCopula MVP and its full-device tensor path are implemented on `codex/scenecopula` and remain disabled by default. The original three sampling criteria retain their original code path. The new adapter can be trained only from an explicit frozen baseline checkpoint and is the sole trainable module while the SMART backbone remains in evaluation mode.

## What Changed

- Added CPU-side scene-capacity metadata, static mutual-kNN graph construction, device prefix-sum/scatter edge compaction, fixed-capacity edge masks, fixed-iteration IPF, batched dense Prim maximum-spanning forests, and a GPU sampling schedule.
- Vectorized teacher-forced pair joint NLL over all 16 steps, streamed it through checkpointed 2048-edge IPF chunks, and added globally weighted DDP loss values and gradients.
- Added the marginal-equivalent `topk_tail_prob` independence control.
- Added weights-only frozen-backbone loading and strict adapter-only train/eval/optimizer handling.
- Added exact validation sums/counts for pair NLL gain, coverage, tails, fallbacks, marginal error, edges, and full rollout latency.
- Added a dedicated Hydra experiment config and 46 contract/regression tests; all 46 pass when run out of the default sandbox with the RTX 4090 visible.
- Completed two-process Gloo DDP verification, config composition, compile, default-off/adapter-on constructor smoke checks, and diff validation.

## Open Questions

- Does a real frozen SMART checkpoint load and complete one GPU forward/backward/rollout batch in the official environment?
- Does the static graph/edge-mask path remain free of DtoH copies or synchronization in a CUDA profiler trace?
- What peak memory and recomputation overhead does checkpointed teacher-forced IPF have with a real batch?
- What are p50/p95 full-rollout latency and peak memory versus `topk_tail_prob` under an identical frozen batch and seed?
- Which frozen baseline metric most cleanly exposes dependence failure while holding per-agent marginals fixed?
- Do existing top-K plus tail candidates contain coherent joint actions often enough for dependence modeling to help?
- Does SceneCopula retain an advantage over matched-budget unconstrained pairwise selection and verifier-guided TTC reranking once marginal distortion is measured explicitly?
- Are validation/test TFRecords available for complete local WOSAC evaluation and submission generation?

## Recommended Next Step

Acquire or reproduce a frozen SMART checkpoint, set `model.model_config.backbone_checkpoint_path`, and run the exact one-GPU smoke and profiler sequence in `docs/next.md`. Stop on infrastructure errors and record them; do not tune SceneCopula or report task-level or speed gains before the frozen comparisons are complete.
