# iLotto documentation

## Product and contributor guidance

The [Sphinx documentation](../docs/source/index.rst) covers CLI operation, proximity features, implementation design, the model API, and completed milestones. Its PowerShell examples draw directly from the [Excel guide](../docs/dispersion-excel.md). Use the strict build command in [README.md](../README.md) to verify changes to the site.

When the CLI is implemented, document its initial workflow in the project README. Keep setup and examples tied to the supported Python environment and actual commands. Use clearly labeled, synthetic examples that can run with disposable output paths.

For changes that affect users or experiments, update the applicable command help, input or output format reference, configuration notes, and migration instructions. Explain what data is accepted, how draw identity and chronological order are determined, what outputs are written, and which errors require action.

## Experiment records

- Describe the source and identity of the dataset, whether it is historical or synthetic, and how the evaluation periods were chosen.
- Record the feature set, model and baseline configuration, seeds, eligibility cutoffs, target count, and metrics. Explain how to rerun or inspect the comparison using an existing run ID when available.
- Present forecast claims in terms of measured results and their uncertainty. Distinguish rankings, per-number probability estimates, and ticket-level outcomes.
- Label examples and proposed features clearly. Use observed CLI behavior, tests, and versioned artifacts as sources for current facts.

## Project decisions

Keep current facts in [project context](AI_PROJECT_CONTEXT.md) and durable agreements in the [decision log](AI_DECISION_LOG.md). For a decision that changes a long-lived interface, storage format, evaluation method, or architecture, use a short decision record with context, alternatives, outcome, and consequences.
