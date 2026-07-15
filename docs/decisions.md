# Decisions

## Decision: Use CAT-K as the primary experimental codebase

- Date: 2026-07-14
- Context: SMART and CAT-K could both serve as the starting repository.
- Decision: Use the official CAT-K code path for formal experiments and implement all controlled baselines there.
- Why: CAT-K already contains SMART-BC, closed-loop fine-tuning, token sampling, rollout, and WOSAC evaluation paths, reducing cross-repository confounds.
- Impact: SMART-BC and CAT-K-CLSFT must be reproduced before SceneCopula is added.

## Decision: Preserve fork/upstream separation

- Date: 2026-07-14
- Context: The repository was forked for public research development.
- Decision: Keep `origin` pointed at `Anthony66666/catk`, `upstream` at `NVlabs/catk`, and use `codex/scenecopula` for research work.
- Why: This preserves provenance and makes upstream synchronization auditable.
- Impact: Do not develop directly on `main`.

## Decision: Reuse existing processed Waymo data

- Date: 2026-07-14
- Context: The workspace already contains 486,995 training and 44,097 validation pickle files.
- Decision: Use `/home/anthony/SimAgentJEPA/data/waymo` as `paths.cache_root` for initial training and smoke tests.
- Why: A validation sample matches CAT-K's expected scene schema, so preprocessing can be avoided initially.
- Impact: Original TFRecords may still be needed later for local WOSAC metrics or submission packaging.

## Decision: Keep the first SceneCopula version minimal

- Date: 2026-07-14
- Context: Several possible additions were considered, including diffusion selection, multi-token proposals, distillation, safety reranking, and long-tail generation.
- Decision: Start from scene-level dependence correction over fixed per-agent top-k candidates and add no auxiliary module without a falsifiable need.
- Why: The research claim should isolate a real closed-loop token-simulator problem rather than an engineering combination.
- Impact: First ablations must distinguish candidate coverage, marginal quality, and joint coupling.

## Decision: Implement a sampler scaffold before baseline reproduction

- Date: 2026-07-14
- Context: The user wants to begin SceneCopula implementation in the next session even though formal baselines are not yet available.
- Decision: Implement and unit-test only the opt-in Gaussian-copula sampling primitive and integration seam before reproducing baselines.
- Why: The sampler has a falsifiable mathematical contract—marginal preservation, batch isolation, and controllable dependence—that can be validated synthetically without claiming task-level improvement.
- Impact: The original sampler remains the default. Learning the copula loadings, tuning hyperparameters, and making paper claims stay blocked on environment validation and frozen baselines.

## Decision: Replace the Gaussian scaffold with a pairwise Sinkhorn MVP

- Date: 2026-07-14
- Context: The initial scaffold specified fixed low-rank Gaussian loadings, while the selected SceneCopula method uses token-pair compatibility, exact-marginal IPF couplings, and tree sampling.
- Decision: Replace the Gaussian MVP before source implementation with a learned pairwise compatibility adapter, top-K plus tail marginals, log-space IPF, mutual-information maximum-spanning forests, and pair joint NLL.
- Why: This directly represents discrete token compatibility and matches the intended falsifiable claim that the decoder's independence copula is the failure source.
- Impact: The first code milestone is larger but remains infrastructure-only. SMART stays frozen, the new path stays disabled by default, and no real training, tuning, or empirical claim is allowed before the baselines are frozen.

## Decision: Load frozen baselines as weights, not training resumes

- Date: 2026-07-14
- Context: Lightning's `ckpt_path` restores optimizer and scheduler state in addition to model weights, which is incompatible with the adapter-only optimizer parameter group.
- Decision: Use `model.model_config.backbone_checkpoint_path` to load a pure checkpoint with no SceneCopula keys before adapter training. Reserve `ckpt_path` for resuming a checkpoint that already contains SceneCopula state.
- Why: This prevents optimizer-group mismatches, random frozen backbones, and accidental reuse of previously trained adapter weights in a controlled baseline comparison.
- Impact: Adapter-only mode requires a baseline checkpoint, rejects checkpoints containing SceneCopula state, freezes every backbone parameter, and keeps the backbone in evaluation mode.

## Decision: Use mutual-kNN and batched dense Prim on the input device

- Date: 2026-07-15
- Context: The first SceneCopula implementation used CPU-oriented graph and Kruskal assumptions, which would force CUDA rollout state through host control flow and make adapter latency diagnostics unreliable.
- Decision: Build a deterministic mutual top-K radius graph, run fixed-iteration IPF, scatter MI into per-scene dense adjacency tensors, and compute the exact maximum-spanning forest with batched dense Prim. The Prim schedule directly orients every component for device-native tree sampling.
- Why: The observed Waymo scene sizes make per-scene dense adjacency practical, while Prim avoids a custom GPU union-find and gives deterministic node, parent, and edge schedules. Mutual-kNN enforces the configured degree cap strictly.
- Impact: The mathematical SceneCopula hypothesis and candidate budget do not change, but the old one-sided neighbor cap is now mutual. Scene capacity is captured in Lightning's CPU-side batch-transfer hook; CUDA graph construction ranks valid mutual-neighbor slots with a device prefix sum and scatters them into fixed-capacity edge slots plus an `edge_valid` mask. This avoids unsupported or synchronizing dynamic edge compaction at the cost of padded compatibility/IPF work up to the strict degree-cap bound. CUDA profiler acceptance is still required before performance claims.

## Decision: Stream teacher-forced IPF with activation checkpointing

- Date: 2026-07-15
- Context: A static 16-step edge buffer can contain 593,920 slots for `B=10`, `M=232`, and degree cap `32`. Materializing all differentiable `[E, 9, 9]` couplings and 100 IPF iterations at once can exhaust GPU memory even though invalid edge slots are masked from the loss.
- Decision: Accumulate teacher-forced pair NLL over fixed `loss_edge_chunk_size` chunks and wrap each differentiable compatibility/IPF/NLL chunk in non-reentrant PyTorch activation checkpointing. Keep the smaller `pair_chunk_size` inside compatibility scoring.
- Why: Streaming alone bounds temporary forward tensors but ordinary autograd would retain every chunk's IPF intermediates until backward. Checkpointing recomputes each chunk during backward, bounding saved activation memory while preserving the exact objective and gradients.
- Impact: The default loss-edge chunk is `2048` and the compatibility-feature chunk remains `64`. Training uses more compute in exchange for bounded activation memory; the actual CUDA peak and throughput must be measured before changing either value.

## Decision: Keep test-time-compute reranking as a falsification baseline

- Date: 2026-07-15
- Context: A literature audit found close but distinct precedents: JFP learns unconstrained pairwise trajectory potentials; SaFeR resamples one critical agent's current motion token; SWIFT performs verifier-guided beam search over autoregressive video chunks; RECTOR and RAD-2 rerank complete ego-trajectory candidates; TOAD optimizes trajectories beyond a fixed candidate set. LLM test-time-compute methods similarly use Best-of-N, process/value-guided beam search, MCTS, or tokenwise controlled decoding.
- Decision: Do not fold verifier rewards, TTC search, safety rules, or trajectory optimization into the SceneCopula MVP. If frozen-baseline diagnostics justify the project, compare against a matched-budget reranking/search control as a falsification baseline.
- Why: SceneCopula's intended claim is dependence correction while preserving frozen per-agent marginals. Reward maximization and search deliberately alter the proposal distribution, so combining them would make the source of any gain unidentifiable.
- Impact: Position novelty around marginal-preserving closed-loop multi-agent coupling, not around candidate reranking or learned pairwise compatibility in general. A direct LLM reranker remains parked unless a small scorer first proves inadequate.
