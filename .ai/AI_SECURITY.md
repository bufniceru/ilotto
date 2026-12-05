# iLotto security

## Input boundaries

Treat imported draw histories, configuration, file paths, and model artifacts as untrusted until validated. Use a safe parser for data formats such as YAML and verify both structure and draw invariants before use. Bound input size, run duration, and parallelism when processing inputs from outside the application.

Record the source and fingerprint of historical data. Keep imported snapshots read-only during normal workflows, and write corrected or converted histories to a new location with their own provenance.

## Checkpoints and run outputs

- Prefer data-only serialization for imported artifacts. Load model checkpoints from trusted sources using a weights-only loader where supported. Validate the expected input schema, tensor shapes, and model version.
- Resolve output paths against the intended run directory. Keep generated files separate from inputs. Use unique run identities, atomic publication where partial writes matter, and explicit handling for interrupted runs.
- Keep previous completed results available during retry or migration. Verify new outputs before treating a run as complete.

## Secrets and external operations

Keep credentials out of Git, logs, test fixtures, and examples. Prefer local execution for research data and model artifacts. Review any external transfer for data reuse rights, sensitive content, and destination before enabling it. For subprocesses, pass an explicit argument list, validate inputs, and bound execution time.

See [domain validation](AI_DOMAIN_KNOWLEDGE.md), [dependency policy](AI_DEPENDENCIES_POLICY.md), and [testing](AI_TESTING.md).
