# iLotto workflow and review

## Work on a task

1. Read the applicable guides from the [index](AI_RULES.md). Inspect the current files, tests, inputs, and callers for the requested change. Identify confirmed facts, assumptions, and material unknowns.
2. For nontrivial changes, choose a bounded implementation and name the affected behavior, compatibility risks, and checks. Use current project configuration as the source for runnable commands.
3. Make the smallest coherent change and update relevant guidance or tests. Keep refactors and incidental cleanup focused on what the task requires.
4. Verify the behavior at the applicable boundary. For research changes, inspect draw validation, temporal cutoff enforcement, baseline comparability, and reproducibility. For artifact changes, check safe handling of invalid input and interrupted writes.
5. Review the final changes for scope and consistency. Report the outcome, exact checks run, material assumptions, and anything that needs further verification.

## Review and handoff

For a review, describe each actionable finding with the affected behavior and the evidence or test that demonstrates it. Prioritize correctness, leakage, data or artifact integrity, and compatibility. Use the [testing guide](AI_TESTING.md) to judge experiment evidence.

For a handoff, record the objective, current state, decisions, changed files, validation results, and remaining next action. Use the [Git workflow](AI_GIT_WORKFLOW.md) for branch, commit, and merge decisions.
