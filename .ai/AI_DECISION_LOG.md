# iLotto decision log

Use this log for durable iLotto decisions. Record the date, status, source, rationale, and implications. A proposal becomes accepted when the project owner confirms it. Keep stable IDs and reference the replacement when a decision is superseded.

## Active decisions

### DEC-006 — Start with an LSTM research CLI

Accepted on 2026-12-05 from the project owner's selection of the LSTM-first CLI direction. Use `lotto_ltsm` as the primary design reference and build around validated draw history, LSTM forecasts, chronological backtests, and uniform baselines. Consult `lotto_nn` and `rand_ai` for later ideas in reporting, ranking, and statistical strategies. The [project context](AI_PROJECT_CONTEXT.md) gives the initial scope.

### DEC-007 — Load core guidance at startup

Accepted on 2026-12-05 from the project owner's choice of core guidance at launch. Maintain a single shared [AGENTS.md](../AGENTS.md) at the root and import it from [CLAUDE.md](../CLAUDE.md). Use the [.ai index](AI_RULES.md) for task-specific guidance. The [integration guide](AI_INTEGRATION_INSTRUCTIONS.md) explains how to verify discovery.

### DEC-008 — Replay dispersion with fresh daily fits

Accepted on 2026-12-05 from the project owner's choices for history and training. Use the archived official chronology and fill gaps within the supplied history's date range. Fit both occurrence and occurrence plus dispersion from scratch for each eligible date. A saved run binds the archive evidence, feature columns, settings, and date-level forecasts so Excel can be regenerated independently of training. See the [Excel creation guide](../docs/dispersion-excel.md).

## Inherited template identifiers

The initial documentation template assigned these identifiers. They remain reserved for historical reference.

| ID | Template topic |
| --- | --- |
| DEC-001 | Modular monolith target |
| DEC-002 | HTTP framework boundary |
| DEC-003 | Shared CLI and API use cases |
| DEC-004 | Database adoption |
| DEC-005 | Runtime AI scope |
