# SceneCopula Sinkhorn MVP

## Research Hypothesis

SMART produces useful per-agent categorical token marginals but samples agents
independently at each rollout step. SceneCopula tests whether an explicit
dependence model can improve joint scene behavior while preserving the frozen
SMART categorical marginal for every agent.

The MVP is a learned pairwise compatibility adapter followed by exact-marginal
IPF projections and maximum-spanning-forest sampling. It is infrastructure for
a falsifiable experiment, not evidence that the hypothesis is correct.

## Mathematical Contract

For each agent `i`, apply the configured temperature to the frozen full-vocabulary
logits and construct `K + 1` categories:

- the individual probabilities of the top-`K` tokens;
- one tail category containing the total probability of every non-top-`K` token.

For an undirected interaction edge `(i, j)`, the adapter predicts a bounded,
swap-equivariant compatibility matrix `S_ij`. The unnormalized coupling is

```text
log R_ij(a, b) = log p_i(a) + log p_j(b) + S_ij(a, b).
```

Log-space iterative proportional fitting projects this matrix to `Q_ij` whose
row and column marginals match `p_i` and `p_j`. A non-converged edge must fall
back to the independent product and be counted; marginal violations must never
be silently accepted.

The edge dependence weight is

```text
MI_ij = KL(Q_ij || p_i p_j).
```

For each scene, deterministic batched dense Prim constructs a maximum-spanning
forest over a strict mutual-kNN radius graph. Prim's insertion order directly
provides the rooted GPU sampling schedule. For a rooted tree component,
sampling follows

```text
q(c) = p_root(c_root) * product_(parent i -> child j)
       Q_ij(c_i, c_j) / p_i(c_i).
```

If the sampled category is the tail, the concrete token is sampled from the
frozen full-vocabulary distribution conditioned on not being in the top-`K`.
This two-stage operation preserves the probability of every original token.

## Adapter Contract

The adapter consumes frozen tensors only:

- current agent hidden features;
- top-`K` type-specific token embeddings;
- a learned type-specific tail embedding;
- forward and reverse relative geometry for an undirected pair.

The shared two-layer compatibility MLP is explicitly symmetrized by averaging
the two endpoint orders. Its final layer is zero-initialized and its output is
bounded by `2 * tanh(raw_score)`, so a fresh adapter exactly represents the
independent product.

Default numerical settings:

- `K = 8`, temperature `1.0`;
- interaction radius `30 m`, at most `32` mutual neighbors per node;
- IPF tolerance `1e-6`, exactly `100` iterations followed by one error check;
- fallback threshold `1e-5`;
- `64`-edge pair-feature chunks inside compatibility scoring;
- `2048`-edge checkpointed loss chunks for teacher-forced IPF and NLL.

## Training Contract

Use the existing teacher-forced SMART forward pass and all 16 future 2 Hz
prediction steps. Hidden step `t` supervises `gt_idx[:, t + 1]` (the existing
`gt_idx[:, 2:]` alignment).

An edge contributes only when both endpoints have valid current and target
tokens. During training, both endpoints must also be selected by `train_mask`.
Ground-truth tokens outside top-`K` map to the tail category. The only optimized
objective is mean pair joint NLL:

```text
L_pair = -mean log Q_ij(c_i*, c_j*).
```

The SMART backbone is frozen and kept in evaluation mode. Do not add marginal
cross-entropy, collision cost, safety reward, or closed-loop fine-tuning in the
MVP.

## Integration Contract

- Instantiate SceneCopula only when explicitly enabled.
- Keep `topk_prob`, `topk_prob_sampled_with_dist`, and
  `topk_dist_sampled_with_prob` behavior unchanged.
- Add `topk_tail_prob` as the independence control with exactly the same
  top-`K` + tail marginal semantics as SceneCopula.
- Add `scene_copula` as the opt-in joint sampler.
- Agents outside an interaction component sample independently.
- Default configs and old checkpoints must not acquire SceneCopula parameters.
- CUDA inputs keep graph tensors, couplings, MI, Prim schedules, and sampled
  categories on CUDA. Scene capacity is captured before device transfer;
  fixed-capacity edge slots and validity masks avoid dynamic CUDA compaction.
  CUDA profiler verification is still required before claiming the path has no
  synchronization overhead.

## Required Tests

1. Product recovery and finite gradients for zero compatibility.
2. IPF row/column preservation for random and extreme finite logits.
3. Endpoint-swap equivariance of compatibility scores and couplings.
4. Positive and incompatible synthetic dependence patterns.
5. Full-vocabulary empirical marginal preservation, including tail sampling.
6. Deterministic, acyclic, scene-isolated batched Prim maximum-spanning forests.
7. Singleton, empty-edge, multi-scene, mixed-type, seeded-generator, and CPU
   behavior.
8. Pair target mapping, masks, empty loss, adapter-only gradients, and frozen
   backbone behavior.
9. Regression that the disabled/original sampling path is unchanged.

## Explicitly Deferred

- Offline feature caching and a standalone adapter dataset.
- TTC, path-crossing, yield, merge, or learned edge weights.
- Closed-loop or reinforcement fine-tuning.
- Safety reranking, collision losses, diffusion, multi-token proposals, and
  long-tail generation beyond the probability-preserving tail bucket.
- Formal WOSAC or paper claims before SMART-BC and CAT-K-CLSFT are frozen.

## Stop Condition

Stop after the pure primitives, learned adapter skeleton, pair NLL, default-off
integration, CPU synthetic tests, and truthful smoke-test report are reviewed.
Do not begin real adapter training or tune the defaults in the same pass.
