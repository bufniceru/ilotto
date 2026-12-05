# iLotto AI rules and guide index

[AGENTS.md](../AGENTS.md) holds the standing project instructions. Use this index to find the details needed for each iLotto task.

## Working rules

- Ground decisions in the user's request, the current workspace, and recorded project decisions. Treat examples and reference apps as evidence for a design, and verify any contract before relying on it.
- Identify the intended outcome and relevant checks before implementing a change. For unclear or consequential choices, inspect the available evidence and surface the decision that needs resolution.
- Preserve user work, historical source data, and completed experiments. Keep changes scoped to the task and document changes to interfaces, evaluation methods, or saved formats.
- Report the checks actually run and any material assumptions or limitations. Update durable context when project facts change.

## Detailed guides

| Task | Guide |
| --- | --- |
| Understand the intended product, current state, and reference apps | [Project context](AI_PROJECT_CONTEXT.md) |
| Define draw, ticket, feature, or evaluation semantics | [Domain knowledge](AI_DOMAIN_KNOWLEDGE.md) |
| Design module boundaries, workflows, or run artifacts | [Architecture](AI_ARCHITECTURE.md) |
| Write or review Python | [Coding standards](AI_CODING_STANDARDS.md) |
| Add coverage, design a backtest, or verify a change | [Testing](AI_TESTING.md) |
| Handle input files, model checkpoints, or credentials | [Security](AI_SECURITY.md) |
| Plan a refactor, schema change, or migration | [Refactoring and migration](AI_REFACTORING_AND_MIGRATION.md) |
| Add, upgrade, or remove a dependency | [Dependencies](AI_DEPENDENCIES_POLICY.md) |
| Document a feature, experiment, or interface | [Documentation](AI_DOCUMENTATION.md) |
| Plan, implement, review, or hand off work | [Workflow and review](AI_WORKFLOW_AND_REVIEW.md) |
| Work with branches, commits, reviews, or releases | [Git workflow](AI_GIT_WORKFLOW.md) |
| Check or record a project decision | [Decision log](AI_DECISION_LOG.md) |
| Verify or maintain agent startup guidance | [Integration instructions](AI_INTEGRATION_INSTRUCTIONS.md) |
