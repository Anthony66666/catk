# Progress

## 2026-07-14 15:00

- Task: Prepare the CAT-K fork for SceneCopula research.
- Result: Verified the fork, added the official repository as `upstream`, and created branch `codex/scenecopula`.
- Files: No model source files changed.
- Validation: Confirmed `origin` is `https://github.com/Anthony66666/catk.git`, `upstream` is `https://github.com/NVlabs/catk.git`, and the starting commit is `d23886761fc5b5628c5973148c40284452745745`.
- Open: The CAT-K environment and baseline training have not been run.
- Next: Create the isolated `catk` Conda environment and run the smoke test.

## 2026-07-14 15:20

- Task: Check whether existing Waymo cache can be reused.
- Result: Found 486,995 training and 44,097 validation pickle files under `/home/anthony/SimAgentJEPA/data/waymo`.
- Files: Inspected `/home/anthony/SimAgentJEPA/data/waymo/validation/7257d440c9ec5f65.pkl`; no data was modified.
- Validation: The sample contains the expected `scenario_id`, `agent`, `map_polygon`, `map_point`, and graph-edge keys; nested agent/map fields match the CAT-K data schema.
- Open: Testing/submission data and validation TFRecord availability are not confirmed.
- Next: Use a Hydra override for `paths.cache_root` in the smoke test.

## 2026-07-14 15:30

- Task: Inspect the available Python environment.
- Result: Located Conda at `/home/anthony/anaconda3`; the existing `smart` environment uses Python 3.9.19, NumPy 1.23.0, and PyTorch 1.12.1.
- Files: No files changed.
- Validation: CAT-K officially requests Python 3.11.9 and PyTorch 2.4.1, so the existing `smart` environment is not accepted as the formal CAT-K environment.
- Open: GPU access is blocked inside the current Codex sandbox; host GPU availability must be checked separately with `nvidia-smi`.
- Next: Create a separate Conda environment named `catk`.

## 2026-07-14 16:00

- Task: Define the first SceneCopula implementation boundary for the next session.
- Result: Located the independent sampling seam and specified an opt-in low-rank Gaussian-copula sampler that preserves top-k categorical marginals by construction.
- Files: Updated project memory and added `docs/scenecopula_mvp.md`; no model or sampler source code changed.
- Validation: Confirmed that `SMARTAgentDecoder.inference()` produces per-agent logits every 0.5 seconds and calls `sample_next_token_traj()` independently; `tokenized_agent["batch"]` is available for scene grouping.
- Open: No SceneCopula code or tests exist yet, and no CAT-K runtime environment is available.
- Next: Implement the parameter-free sampler and synthetic tests, disabled by default.

## 2026-07-14 19:50

- Task: Complete the pairwise Sinkhorn SceneCopula MVP after an interrupted implementation.
- Result: Added top-K plus tail marginals, log-space IPF with mandatory fallback for non-converged edges, swap-equivariant bounded compatibility scores, deterministic maximum-spanning-forest sampling, conditional tail resolution, all-16-step pair joint NLL, adapter-only lifecycle handling, opt-in `topk_tail_prob` and `scene_copula` sampling, diagnostics, and a dedicated experiment config.
- Files: Added `src/smart/modules/scene_copula.py`, `configs/experiment/scenecopula_mvp.yaml`, and four CPU test modules; integrated the adapter through the SMART decoder, model, token processor, and rollout sampler.
- Validation: `/home/anthony/anaconda3/envs/catk/bin/python -m unittest discover -s tests -v` passed 26 tests; `/home/anthony/anaconda3/envs/catk/bin/python -m compileall -q src/smart tests`, Hydra config composition, `git diff --check`, and full-model default-off/adapter-on constructor smoke checks passed. An independent reviewer reran the test suite and found no remaining actionable issue.
- Open: No real checkpoint, data batch forward/backward, GPU execution, WOSAC evaluation, baseline reproduction, or empirical SceneCopula metric was run. Black, Ruff, and pyflakes are not installed in the current environment.
- Next: Supply a frozen SMART checkpoint through `model.model_config.backbone_checkpoint_path` and run the one-GPU smoke test before any adapter training or tuning.

## 2026-07-15 12:00

- Task: Repair SceneCopula so graph construction, exact maximum-spanning forests, IPF, and conditional tree sampling remain on the input device, and correct distributed loss and validation diagnostics.
- Result: Replaced the forest path with deterministic batched dense Prim schedules, added strict mutual-kNN graph construction with static edge capacity and validity masks, fixed-iteration IPF, vectorized 16-step pair loss, globally weighted DDP pair NLL values and gradients, count-based rollout diagnostics, non-persistent validation accumulators, held-out independent-product NLL gain, and full-rollout CPU/CUDA-event timing.
- Files: Updated `src/smart/modules/scene_copula.py`, `src/smart/modules/agent_decoder.py`, `src/smart/model/smart.py`, SceneCopula tests, and research memory files.
- Validation: The full CPU suite passes 45 tests with 3 CUDA tests explicitly skipped; tests forbid dynamic `torch.unique`, `torch.nonzero`, and dense batching in the static graph/Prim path; the vectorized loss matches a stepwise reference in values and adapter gradients; randomized unique-weight Prim matches Kruskal; a real two-process Gloo DDP test verifies both global loss values and gradients; compileall, Hydra composition, default-off/on SMART constructor smoke, and `git diff --check` pass.
- Open: CUDA execution, profiler traces, peak memory, real checkpoint/data forward-backward, and rollout p50/p95 latency are not verified in this sandbox. No performance improvement or profiler cleanliness is claimed until the static CUDA path is measured.
- Next: Run the frozen-checkpoint one-GPU smoke and profiler acceptance before adapter training or tuning.

## 2026-07-15 13:49

- Task: Fix the fixed-capacity teacher-forced pair-loss path after review identified a worst-case autograd memory blow-up.
- Result: Added a separate `loss_edge_chunk_size=2048`, streamed compatibility/IPF/NLL accumulation over fixed edge chunks, and used non-reentrant activation checkpointing so the 100 IPF iterations are recomputed rather than retained for every chunk. The existing `pair_chunk_size=64` still bounds compatibility pair-feature construction.
- Files: Updated `src/smart/modules/scene_copula.py`, `src/smart/modules/agent_decoder.py`, `configs/experiment/scenecopula_mvp.yaml`, `tests/test_scene_copula.py`, and project memory files.
- Validation: The new regression observes every coupling/IPF call and enforces the configured loss-edge bound through backward. The full suite has 46 tests: 43 pass and 3 CUDA-only tests skip explicitly. Vectorized versus stepwise loss, counts, fallback statistics, and adapter gradients remain equivalent.
- Open: The sandbox still cannot measure real CUDA peak memory, checkpoint recomputation cost, profiler synchronization, or full-rollout latency. The chunk defaults are engineering bounds, not tuned hyperparameters.
- Next: Run a frozen-checkpoint one-GPU forward/backward smoke and record peak allocated/reserved memory for teacher-forced pair loss before any training run.

## 2026-07-15 14:30

- Task: Audit token reranking, test-time-compute search, joint forecasting, and LLM verifier precedents for SceneCopula positioning.
- Result: Identified SWIFT as the closest match to "TTC token reranking": it applies verifier-guided stochastic top-K pruning and beam search to autoregressive video chunks in COSMOS. Confirmed that SaFeR reranks current motion tokens for one critical vehicle, JFP learns pairwise potentials over complete per-agent trajectory candidates, and RECTOR/TOAD/RAD-2 operate on ego-trajectory candidates or continuous trajectory search. LLM analogues span Best-of-N, PRM/value-guided block search, MCTS, and tokenwise controlled decoding.
- Files: Downloaded and extracted papers only under `/tmp/pdfs`; no external paper artifact was added to the repository. Updated research memory files.
- Validation: Windows `/mnt/c/Windows/System32/curl.exe` successfully accessed arXiv, its API, and Google; downloaded PDFs were verified as valid PDF documents before text extraction. Claims were checked against paper abstracts and method sections.
- Open: No literature result establishes that TTC reranking preserves SMART per-agent marginals or solves multi-agent closed-loop dependence. No empirical baseline was implemented or run.
- Next: Keep TTC/rule/value reranking outside the MVP and add a matched-candidate-budget falsification control only after frozen SMART/CAT-K baselines expose a measurable dependence failure.

## 2026-07-15 14:12

- Task: Run release-gate tests on the host RTX 4090 and fix the CUDA edge-compaction incompatibility they exposed.
- Result: PyTorch 2.4.1 exposes `torch.nonzero_static` but has no CUDA kernel for it. Replaced that operation with mutual-neighbor slot masks, device prefix-sum ranks, and a fixed-size scatter buffer, preserving the no-host-sync edge interface.
- Files: Updated `src/smart/modules/scene_copula.py` and refreshed current project records.
- Validation: The three previously skipped CUDA tests now pass: CPU/CUDA graph and Prim parity, the 232-agent CUDA peak-memory boundary, and CUDA Event rollout timing. The complete out-of-sandbox suite passes all 46 tests on an NVIDIA GeForce RTX 4090 with PyTorch 2.4.1+cu121. Compileall and `git diff --check` remain clean.
- Open: No real frozen checkpoint/data forward-backward batch, CUDA profiler trace, WOSAC evaluation, or p50/p95 rollout comparison has been run.
- Next: Publish the reviewed infrastructure branch, then obtain a frozen SMART checkpoint for the one-GPU smoke and profiler acceptance.
