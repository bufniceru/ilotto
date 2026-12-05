# iLotto Git workflow

## Working tree and branches

Check the current branch and working tree, and verify the configured target branch when integrating changes. Preserve unrelated edits and user work. Use small task branches when the repository workflow calls for them.

## Commits and reviews

- Create coherent commits when requested, using an imperative summary such as `docs(ai): refresh iLotto project guidance`. Stage only the intended changes.
- Review the diff for accidental edits, secrets, generated assets, and changed contracts. Keep temporary outputs, caches, and local experiment artifacts out of commits unless they are deliberate fixtures.
- Describe the problem, change, validation, and compatibility effects in a pull request. For experiment changes, name the affected dataset, evaluation boundaries, comparison baseline, or artifact versions where relevant.
- Follow the configured review and merge policy. Handle history rewrites, force pushes, remote branch deletion, and other destructive operations only with explicit authorization.

## Releases

When releasing a version, use the repository's versioning policy and verify artifacts on the supported targets. Document CLI, data, and checkpoint compatibility along with any required migration. Treat published tags as immutable.

See [workflow and review](AI_WORKFLOW_AND_REVIEW.md) for task-level checks.
