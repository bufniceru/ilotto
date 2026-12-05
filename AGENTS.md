# iLotto project instructions

iLotto is a new Python CLI for research on Romanian Lotto 6/49. The first version validates historical draws, trains a CPU-first LSTM, generates next-draw forecasts and six-number tickets, and evaluates them against uniform baselines. The workspace currently contains project guidance. Treat the architecture and toolchain described here as the starting design for implementation.

## Standing rules

- A draw or ticket contains six distinct integers from 1 through 49. Build forecasts from history strictly before the cutoff. In backtests, use the start of the target date as the shared cutoff for all draws on that date.
- Treat forecasts as experimental estimates. A fair independent draw gives each number a marginal probability of `6/49`. In reports, distinguish per-number estimates, ticket hits, and the corresponding uniform baselines.
- Keep validation, feature generation, training, and evaluation in importable Python modules. Use a thin CLI to invoke them. Start with Python 3.12 and `uv`.
- Preserve source history and completed runs. Record dataset provenance, cutoffs, configuration, and seeds. Use small, labeled synthetic fixtures for automated tests.
- Inspect the relevant files and configuration before making changes. Keep changes scoped, run applicable checks, and report actual results and assumptions.

## Task guides

Apply the standing rules throughout the session. Open the guides that apply to the current task using the [guide index](.ai/AI_RULES.md). Start with [project context and reference apps](.ai/AI_PROJECT_CONTEXT.md) for scope, [domain rules](.ai/AI_DOMAIN_KNOWLEDGE.md) for draw and forecast behavior, and [testing](.ai/AI_TESTING.md) for verification. Update the owning guide when a durable project fact changes.
