# Project Instructions

This fork is the primary codebase for the SceneCopula research project.

At the start of every session:

1. Read `docs/spec.md`, `docs/decisions.md`, `docs/progress.md`, `docs/next.md`, and `docs/handoff.md`.
2. Check `git status --short --branch` and preserve unrelated user changes.
3. Treat `docs/spec.md` and `docs/next.md` as the current source of truth.

Working rules:

- Keep `origin` as `Anthony66666/catk` and `upstream` as `NVlabs/catk`.
- Work on `codex/scenecopula` unless the user explicitly chooses another branch.
- SceneCopula infrastructure and synthetic tests may be implemented before baseline reproduction, but do not make empirical claims or tune the method against formal metrics until SMART-BC and CAT-K-CLSFT are frozen.
- Keep SceneCopula minimal: a scene-level dependence model over existing per-agent top-k token candidates. Do not add diffusion, safety reranking, multi-token proposals, or long-tail generation unless an experiment demonstrates they are necessary.
- Follow `docs/scenecopula_mvp.md` for the first implementation. Keep the new path disabled by default and preserve the original independent sampler exactly.
- Use the same CAT-K data pipeline, token vocabulary, backbone, checkpoint, candidate set, and evaluation budget across controlled comparisons.
- Do not claim validation that was not run. Record exact commands, checkpoints, seeds, and metrics.
- Update the session-memory files after meaningful work: rewrite `docs/spec.md` only when scope changes, append to `docs/progress.md` and `docs/decisions.md` when appropriate, refresh `docs/next.md`, and update `docs/handoff.md` before ending a session.
- Do not commit, push, or open a pull request unless the user asks.
