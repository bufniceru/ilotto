# Draw history

`history.yaml` is the user-supplied Romanian 6/49 archive and the default
input to `ilotto history reconcile`. Its `lotto_results.draws` rows contain a
date, a positive draw ID within that date, and six distinct numbers from 1
through 49.

Reconciliation publishes a separate `verified_history.yaml` and
`reconciliation.json` in a new run directory. The verified history records
the official main and supplementary order. The sidecar records month coverage,
both fingerprints, and original and official draw keys. Bundle the pair with
`ilotto history bundle --history PATH` to get one JSON file accepted by the
GUI and backtest CLI. See the [history workflow](../docs/source/getting-started.rst).
