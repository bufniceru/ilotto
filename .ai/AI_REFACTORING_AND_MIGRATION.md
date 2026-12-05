# iLotto refactoring and migration

Apply this guide when iLotto has implementations or saved artifacts to migrate. Use the user's request and the [decision log](AI_DECISION_LOG.md) to identify deliberate contract changes.

## Establish a baseline

Identify affected callers and tests. Record relevant behavior at the CLI, draw parser, feature schema, chronological split, model checkpoint, and run report boundaries. Use a small labeled fixture and save expected results or metadata when existing tests leave a meaningful gap.

## Make incremental changes

- Keep structural changes small and run focused checks after each coherent step. Separate broad mechanical changes from behavior changes when practical.
- For compatibility changes, introduce support for the new format or interface, migrate callers, and compare old and new results before retiring the old path. Record which artifact and configuration versions each reader supports.
- Compare validated draws, target dates, cutoffs, feature order, ticket hits, and scores with appropriate equality or numerical tolerance. Review intentional metric changes against the same held-out targets and baselines.
- Keep source history and completed runs available for replay. Write converted artifacts to a new location, verify them, and explain rollback or recovery for changes that affect stored runs.

Report the affected contracts, validation evidence, and remaining migration work. See [testing](AI_TESTING.md) and [documentation](AI_DOCUMENTATION.md).
