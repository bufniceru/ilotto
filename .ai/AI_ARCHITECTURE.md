# iLotto architecture

## First-version design

Keep the research workflow in one importable Python application. The local CLI and desktop bridge invoke the same feature, model, and scoring logic.

| Boundary | Responsibility |
| --- | --- |
| History | Parse inputs, validate draw identities and number ranges, keep chronology and dataset provenance |
| Features | Build occurrence, freshness, and chronological input windows using a documented feature schema |
| Modeling | Fit the LSTM, handle model and feature compatibility, and return a forecast from a specified cutoff |
| Evaluation | Own time-based splits, walk-forward scoring, baseline generation, and comparison metrics |
| Run artifacts and reporting | Persist effective settings, model or evaluation outputs, and summaries with a run identity |
| CLI | Parse parameters, invoke application functions, format output, and map expected failures to exit behavior |
| Desktop | Choose verified history and feature variants, run a comparison in one worker, and display saved results |

Keep filesystem, serialization, and CLI concerns at their respective boundaries. Pass validated data and typed configuration to the underlying functions, including random seeds and time boundaries where needed.

## Research workflow

```text
source history -> validated draws -> pre-cutoff features -> LSTM fit and forecast
forecast + target outcomes + uniform baselines -> scores -> run report
```

Define the cutoff at the call boundary so fitting, normalization, and forecast generation can enforce it. Keep the forecast and its target outcome separate until scoring. Reuse the same feature builder and schema across training, replay, and inference.

## Run artifacts

Give each run an identity and record the input dataset fingerprint, effective configuration, feature and model version, seed, software and device details, chronological boundaries, and results. Write new outputs to a run-specific location and commit finished files atomically when interruption could leave partial results. Treat existing reports and checkpoints as versioned inputs once users rely on them.

See [security](AI_SECURITY.md) for safe artifact handling and [refactoring and migration](AI_REFACTORING_AND_MIGRATION.md) for compatibility changes.
