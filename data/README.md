# Draw history

`history.yaml` is the user-supplied Romanian 6/49 archive. Its
`lotto_results.draws` rows contain a date, a positive draw ID within that date,
and six distinct numbers from 1 through 49.

The dispersion backtest checks the [archived verified snapshot](../outputs/freshness-20261205T155308Z-94805379/verified_history.yaml)
and its `reconciliation.json` against this source. The snapshot supplies
official chronology and supplementary draw order. The evidence records month
coverage, both fingerprints, and original and official draw keys. The study
features use the winning numbers to calculate all spacing measurements.
See the [Excel creation guide](../docs/dispersion-excel.md) for the replay and export commands.
