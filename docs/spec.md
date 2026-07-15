# Spec

## Goal

Develop and evaluate SceneCopula: a simple scene-level dependence model that turns SMART/CAT-K per-agent top-k motion-token proposals into coherent joint scene actions for closed-loop multi-agent simulation.

## Scope

- Use the official CAT-K repository as the primary implementation and evaluation codebase.
- Establish SMART behavior-cloning (SMART-BC) and CAT-K closed-loop fine-tuning (CAT-K-CLSFT) baselines in the same codebase.
- Preserve each agent's learned token preferences as much as possible while learning cross-agent dependence among candidate choices.
- Evaluate closed-loop scene consistency, realism, safety-related failure modes, marginal behavior quality, compute cost, and robustness across seeds.

## Non-goals

- Replacing the sampler with diffusion merely as a module substitution.
- Combining SceneCopula with safety reranking, four-token proposals, on-policy distillation, and long-tail generation in the first method version.
- Optimizing only for a leaderboard without identifying and measuring the underlying closed-loop failure mode.
- Changing the backbone, token vocabulary, and joint selector simultaneously.

## Constraints

- Target: AAAI 2027 or a comparable venue.
- The contribution must be conceptually clean, implementable, and easy to ablate.
- Existing Waymo pickle data should be reused when compatible.
- Controlled comparisons must use identical candidate generation and evaluation budgets.
- The exact mathematical form of SceneCopula remains a research hypothesis until the baseline failure analysis is complete.

## Acceptance Criteria

1. A one-GPU smoke test completes without data, dependency, forward, backward, or logging errors.
2. SMART-BC and CAT-K-CLSFT baselines are reproduced with recorded configs, seeds, checkpoints, and metrics.
3. Independent per-agent top-k sampling is shown to cause a measurable scene-level dependence failure under closed-loop rollout.
4. A minimal SceneCopula improves the targeted joint metric/failure rate without relying on extra future information or a larger candidate budget.
5. The paper comparison includes SMART-BC, CAT-K-CLSFT, SMART-BC + SceneCopula, and CAT-K-CLSFT + SceneCopula.
6. Ablations isolate dependence modeling from candidate quality, parameter count, training data, and inference compute.

## Current Plan

1. Obtain a frozen SMART checkpoint and run the dedicated SceneCopula one-GPU forward/backward/logging smoke test without tuning.
2. Reproduce and freeze SMART-BC and CAT-K-CLSFT with exact configs, seeds, checkpoints, and metrics.
3. Diagnose joint failures and top-k/tail coverage using the frozen baselines, then train the adapter with pair joint NLL only.
4. Run decisive marginal-preservation, joint-NLL, ordering, tree, compute, and falsification ablations before expanding the method.

## MVP Contract

The first implementation uses a learned, swap-equivariant compatibility score for each pair of top-`K` plus tail categories. Log-space IPF projects every edge coupling so that its marginals equal the frozen temperature-adjusted SMART distribution. Edge mutual information selects a maximum-spanning forest, and tree conditionals provide linear-time joint sampling. Sampling inside the tail is conditional on the original non-top-`K` logits, preserving every full-vocabulary token probability. The adapter is opt-in, zero-initialized to independence, and trained only with teacher-forced pair joint NLL while SMART remains frozen.

## Risks

- Most apparent gain may come from better marginal token selection rather than dependence modeling.
- Existing top-k candidates may not contain a coherent joint action, leaving no selector headroom.
- Joint modeling may reduce diversity or distort per-agent calibration.
- WOSAC local evaluation may require original validation TFRecords in addition to cached pickle files.
- Full CAT-K reproduction is computationally expensive; small experiments must be explicitly labeled as diagnostics.
