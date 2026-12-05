# iLotto testing and evaluation

## Automated tests

Use small, seeded, explicitly labeled synthetic histories. Use pytest once configured and keep ordinary CI tests short enough to exercise on CPU.

- Check draw validation with valid rows, the 1 and 49 boundaries, the wrong number of entries, duplicate numbers, non-integers, out-of-range values, and duplicate or ambiguous draw identities.
- Check feature and target alignment, including the first eligible window, unseen numbers, training split boundaries, and a date with multiple draws. Change the target or append future records and verify that earlier features, fitting inputs, and forecasts agree under the same seed and configuration.
- For a small integration test, exercise history validation, fitting, forecasting, scoring, and a saved result. Check forecast shapes, score ranges, ticket validity, cutoff and seed metadata, and readable failure messages when inputs or checkpoints disagree.
- Test observable outputs and public contracts. Cover error paths where a failed write or interrupted run could leave apparent results. Use exact equality for deterministic values and justified tolerances for floating-point outputs.

## Forecast evaluation

- Split on time. Fit and tune using eligible prior data and reserve held-out dates for evaluation. In a walk-forward replay, make each day's forecasts before incorporating that day's outcomes.
- Compare marginal predictions with `6/49` per number. Compare ticket hits with a seeded uniform baseline on the same targets, ticket count, and duplicate-ticket policy.
- Report the evaluated dates, sample count, repeated seeds where used, and definitions of the metrics. Use per-number Brier score and top-six hit counts as starting metrics. Document uncertainty and distinguish exploratory comparisons from confirmed results.
- Record dataset identity, splits, seed, device, and resolved configuration so that a comparison can be rerun. Keep real-history experiments and synthetic pipeline checks clearly labeled.

Run focused checks first and the relevant broader checks when the repository provides them. Report the exact commands and their outcomes. See [domain knowledge](AI_DOMAIN_KNOWLEDGE.md) for rule definitions.
