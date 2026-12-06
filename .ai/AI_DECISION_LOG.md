# iLotto decision log

Use this log for durable iLotto decisions. Record the date, status, source, rationale, and implications. A proposal becomes accepted when the project owner confirms it. Keep stable IDs and reference the replacement when a decision is superseded.

## Active decisions

### DEC-006 — Start with an LSTM research CLI

Accepted on 2026-12-05 from the project owner's selection of the LSTM-first CLI direction. Use `lotto_ltsm` as the primary design reference and build around validated draw history, LSTM forecasts, chronological backtests, and uniform baselines. Consult `lotto_nn` and `rand_ai` for later ideas in reporting, ranking, and statistical strategies. The [project context](AI_PROJECT_CONTEXT.md) gives the initial scope.

### DEC-007 — Load core guidance at startup

Accepted on 2026-12-05 from the project owner's choice of core guidance at launch. Maintain a single shared [AGENTS.md](../AGENTS.md) at the root and import it from [CLAUDE.md](../CLAUDE.md). Use the [.ai index](AI_RULES.md) for task-specific guidance. The [integration guide](AI_INTEGRATION_INSTRUCTIONS.md) explains how to verify discovery.

### DEC-008 — Require verified draw history for backtests

Accepted on 2026-12-05 from the project owner's request to reconcile every draw before replay. Publish a new, fingerprinted snapshot from the Lottery's monthly archive and use official bulletins for ambiguous same-day order. The first experiment uses full frequency windows, refits on each eligible date, and selects the holdout feature set by development Brier score.

### DEC-009 — Fit one freshness LSTM with all inputs

Accepted on 2026-12-06 from the project owner's request for a single model and one prediction. Fit the same 294-input LSTM at each eligible cutoff. Use binary cross-entropy with a top-six ranking term, and evaluate ticket hits on the chronological holdout against sampled and exact uniform baselines. Version 2 runs record one forecast per eligible date. Reporting continues to read the version 1 comparison.

### DEC-010 — Include full-history frequency in the freshness LSTM

Accepted on 2026-12-06 from the project owner's request for a frequency input covering the whole available history. Divide each number's cumulative hits by the number of completed draws through each feature row. Give every draw equal weight. Append the 49 rates to the existing inputs for a total of 343. Version 3 saves that input width and reporting continues to read versions 1 and 2.

### DEC-011 — Compare named LSTM feature variants in a Windows GUI

Accepted on 2026-12-06 from the project owner's desktop comparison plan. Use the Notes stack with a local pywebview window and a Bun-built React frontend. Compare manual selections of current features against the full-input model on identical chronological splits. Choose the ranking metric for each experiment and freeze the winner before holdout. Store each comparison in its own versioned run directory alongside the existing freshness replays.

### DEC-012 — Build a single Windows executable

Accepted on 2026-12-06 from the project owner's request for a one-file app. Package the GUI and its Python runtime with PyInstaller on Windows x64. Use the installed WebView2 runtime and default to an output folder beside the executable, independent of the working directory.

### DEC-013 — Carry verified history in one JSON file

Accepted on 2026-12-06 from the project owner's request for a single JSON history file. A bundle carries draw rows and reconciliation evidence together. The loader accepts bundles and paired YAML snapshots. JSON-backed CLI replays use version 4 and JSON-backed GUI comparisons use version 2. Each saves its standalone snapshot beside the forecasts and manifest.

### DEC-014 — Run the feature combinations selected in the desktop app

Accepted on 2026-12-06 from the project owner's request to edit inputs even with a single variant. The desktop starts with editable occurrence and full-input variants. It runs the distinct combinations present in the variant list. An included full-input combination also scores the holdout when another selection wins on development.

Superseded by DEC-015.

### DEC-015 — Score each disjoint desktop input group on holdout

Accepted on 2026-12-06 from the project owner's request to compare custom groups with each input assigned at most once. Start with one empty editable group. Train a separate LSTM for each group on identical development and holdout dates. The chosen metric ranks the development results and every group receives holdout scores. This replaces the holdout selection rule for the desktop app in DEC-011. Saved comparisons retain their recorded scores and can be reopened.

## Inherited template identifiers

The initial documentation template assigned these identifiers. They remain reserved for historical reference.

| ID | Template topic |
| --- | --- |
| DEC-001 | Modular monolith target |
| DEC-002 | HTTP framework boundary |
| DEC-003 | Shared CLI and API use cases |
| DEC-004 | Database adoption |
| DEC-005 | Runtime AI scope |
