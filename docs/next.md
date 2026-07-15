# Next

## In Flight

- Run a one-GPU SceneCopula adapter and CUDA-profiler smoke test from a frozen SMART checkpoint.

## Blockers

- No SMART/CAT-K checkpoint is present locally. Adapter-only mode intentionally refuses to freeze a randomly initialized backbone.
- The default Codex sandbox cannot access the GPU, but approved out-of-sandbox commands see the RTX 4090. Real checkpoint/data forward-backward performance and profiler synchronization remain unverified.
- Black, Ruff, pyflakes, and pytest are unavailable; the implemented CPU suite uses standard-library `unittest`.

## Next Actions

1. Obtain or reproduce a frozen SMART-BC checkpoint and record its exact provenance and checksum.
2. Set `model.model_config.backbone_checkpoint_path` in `experiment=scenecopula_mvp`; keep global `ckpt_path=null` for a fresh adapter run.
3. Run one GPU batch through tokenization, frozen-backbone forward, checkpointed pair NLL backward, optimizer step, validation accumulation, and `scene_copula` rollout; record the exact command, seed, device, peak allocated/reserved memory, rollout latency, and IPF fallbacks.
4. Profile the SceneCopula sample path and verify no DtoH/HtoD copy or synchronization occurs inside mutual-slot prefix-sum/scatter compaction, padded compatibility/IPF, Prim, or tree sampling.
5. Confirm `loss_edge_chunk_size=2048` completes backward within the target GPU memory budget; record the recomputation overhead before considering a chunk-size change.
6. With the same frozen checkpoint, batch, candidate budget, and seed, measure `topk_tail_prob` and `scene_copula` p50/p95 full-rollout latency and peak memory without claiming improvement before results exist.
7. Reproduce and freeze SMART-BC and CAT-K-CLSFT before adapter tuning or empirical claims.
8. Diagnose independent-sampling joint failures and top-K/tail coverage using the frozen baselines, then decide whether the specified MVP experiment is justified.
9. If the dependence hypothesis survives diagnosis, compare SceneCopula against matched-budget controls that isolate other explanations: unconstrained JFP-style pairwise selection and a SWIFT/SaFeR-style verifier reranker. Keep direct LLM judging parked unless a compact learned scorer is demonstrably insufficient.
