# iLotto coding standards

## Python

- Write typed, readable Python. Use clear domain names for draws, ticket portfolios, forecast cutoffs, and feature windows. Add annotations to public interfaces and document units, array shapes, and ownership when they affect callers.
- Validate at the input boundary and keep invariants close to the values they govern. Use explicit representations for a validated draw and a forecast where those values cross module boundaries.
- Keep functions cohesive and side effects visible. Pass configuration, RNG or seed, and input and output paths explicitly where they affect reproducibility. Use `Path` and context managers for filesystem resources.
- Use project imports and keep model, data, and evaluation dependencies in their owning modules. Keep CLI objects out of the computation and validation code.
- Catch specific expected exceptions and preserve their context when translating them. Keep error messages actionable and keep private paths, records, and credentials out of user-facing diagnostics.

## Numerical code

- Document array axes, dtypes, index ranges, and the mapping between numbers 1 through 49 and model indices. Reuse shared encoders and feature definitions across training and inference.
- Make the target and feature cutoff explicit. Fit normalization and other learned transforms using eligible training history.
- Keep transformations pure when practical. Make randomness traceable through configuration and test observable results with tolerances suited to the backend.
- Use small, representative benchmarks for changes whose purpose is speed or memory reduction.

## Tools

Use the repository's configured commands through `uv`. The initial tooling preferences are Ruff for linting, Black for formatting, Astral `ty` for type checking, and pytest for tests. Configure and verify the actual commands when the Python project is scaffolded.

See [testing](AI_TESTING.md) and [dependency policy](AI_DEPENDENCIES_POLICY.md).
