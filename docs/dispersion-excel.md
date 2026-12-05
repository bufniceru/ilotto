# Build the dispersion backtest workbook

The report compares two specifications of `LottoLSTM` on the same chronological draw dates. The [dispersion study](../studies/Lotto_649_Dispersion_Study.md) defines the geometry. The [freshness workbook](../outputs/freshness-20261205T155308Z-94805379/freshness_backtest.xlsx) supplied the Summary layout, ticket hit chart, filters, and draw status columns.

## 1. Validate the history and run the replay

Run these commands from the repository root in PowerShell with Python 3.12 and `uv` installed.

```powershell
uv sync --locked
if ($LASTEXITCODE -ne 0) { throw "iLotto environment setup failed." }

$ilottoReference = 'outputs/freshness-20261205T155308Z-94805379'
uv run --locked ilotto backtest --history 'data/history.yaml' --verified-history (Join-Path $ilottoReference 'verified_history.yaml') --through 2026-11-29 |
    Tee-Object -Variable ilottoReplayOutput
if ($LASTEXITCODE -ne 0) { throw "Dispersion replay failed." }
$ilottoRun = $ilottoReplayOutput[-1]
```

Keep `reconciliation.json` beside the verified YAML. The command checks the two fingerprints, monthly archive counts, and each original-to-official draw mapping. It records both raw and LF-normalized SHA-256 values to account for checkouts using CRLF. The historical replay applies the verified dates and order to the 807 supplied draws and includes the three additional draws before the inclusive end date. The result is 810 draws on 776 dates between 2019-01-06 and 2026-11-29.

Each fit uses a 20-draw input window and starts once 64 training targets with complete windows are available. Both models start from fresh weights and use the same expanding training prefix at each date. The target date's midnight in Europe/Bucharest is the exclusive cutoff shared by its main and supplementary draws. The fit and shuffle seed is the base seed plus the date ordinal. The uniform ticket seed is the base seed multiplied by 1,000,003 plus the date ordinal.

| Input columns in order | Width | Encoding |
| --- | ---: | --- |
| Occurrence, numbers 01 through 49 | 49 | One binary indicator per number |
| Ranks 1 through 6 | 6 | Fair-order-statistic z-scores |
| Five consecutive gaps | 5 | Divide by 48 |
| Mean nearest neighbor, maximum gap share, spacing entropy | 3 | Divide mean nearest neighbor by 48. Share and entropy are already scaled |
| Close-pair counts at radii 1, 2, 3, 5 | 4 | Divide by 15 |
| Largest component and span-adjusted cluster count at each threshold 1, 2, 3, 5 | 8 | Divide largest size by 6 and the residual `K − E[K given span]` by 5 |
| Signed rank changes 1 through 6 | 6 | Divide by 48 |
| Wasserstein distance, shape Wasserstein distance, lag available | 3 | Divide raw distance by 48. Shape distance uses each draw rescaled to its own span. The first draw has zero lag inputs and a cleared flag |

The occurrence model takes the first 49 columns. The dispersion model takes all 84. A common shift to the 49 logits before applying the sigmoid makes the estimates sum to six. The ticket uses the six largest estimates, with ties resolved by ascending number. Report statistics such as span, wrap, and rolling history diagnostics are available alongside the model inputs. The manifest records the effective settings, feature order, fingerprints, cutoffs, and elapsed time. The frozen replay rows are in `replay_history.json` and the per-date forecasts and scores are in `forecasts.json`.

## 2. Generate the Excel source tables

```powershell
uv run --locked ilotto report-data --run $ilottoRun
if ($LASTEXITCODE -ne 0) { throw "Excel source table generation failed." }
```

This command verifies the saved replay and writes `report.json`. It reconstructs the feature rows and checks forecast identities, probability totals, tickets, and scores. The paired holdout intervals use 2,000 moving-block bootstrap replicates over blocks of 10 dates. The rolling audit draws 2,000 independent fair histories of the same length and repeats the maximum absolute z-score across ranks, cluster thresholds, and all complete 50-, 100-, and 250-draw windows. The audit p-value is `(1 + exceedances) / 2001`. Component matches maximize total member Jaccard at a minimum similarity of 1/3, with ties resolved in component order.

## 3. Export, recalculate, and verify Excel

Set the runtime path and the Spreadsheets skill's `container_tools` path to the paths for your Codex installation. The following paths match the bundled runtime used for this run.

```powershell
$ilottoRuntime = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies'
$ilottoStyleTools = Join-Path $env:USERPROFILE '.codex/plugins/cache/openai-primary-runtime/spreadsheets/26.1204.11421/skills/spreadsheets/container_tools'
$ilottoBuild = Join-Path $ilottoRun ('.excel-build-' + [guid]::NewGuid().ToString('N'))
$ilottoDraftDir = Join-Path $ilottoBuild 'draft'

New-Item -ItemType Directory -Path $ilottoBuild -ErrorAction Stop | Out-Null
New-Item -ItemType Junction -Path (Join-Path $ilottoBuild 'node_modules') -Target (Join-Path $ilottoRuntime 'node/node_modules') -ErrorAction Stop | Out-Null
Copy-Item -LiteralPath 'scripts/export_workbook.mjs' -Destination $ilottoBuild

& (Join-Path $ilottoRuntime 'node/bin/node.exe') --max-old-space-size=6144 (Join-Path $ilottoBuild 'export_workbook.mjs') $ilottoRun $ilottoDraftDir
if ($LASTEXITCODE -ne 0) { throw "Workbook export failed." }

& (Join-Path $ilottoRuntime 'python/python.exe') -B 'scripts/finalize_workbook.py' $ilottoRun (Join-Path $ilottoDraftDir 'dispersion_draft.xlsx') --style-tools $ilottoStyleTools
if ($LASTEXITCODE -ne 0) { throw "Workbook verification failed." }
```

The exporter writes typed dates and numeric values, adds filters and frozen identifiers, recalculates summary formulas, and renders worksheet previews in the draft directory. It links the chart bins to `Ticket Hits`. The finalizer adds the native archive hyperlinks, applies workbook styles and print settings, then checks the formulas, worksheet structure, values, chart series, and source links. It independently recomputes geometry measurements, ticket intersections, and marginal scores from workbook detail before publishing `dispersion_backtest.xlsx` in the run directory.

### Regenerate from a saved replay

Copy the validated replay into a new directory, then run steps 2 and 3 there. The copied manifest retains the original replay identity.

```powershell
$ilottoCopy = $ilottoRun + '-reexport-' + [guid]::NewGuid().ToString('N')
New-Item -ItemType Directory -Path $ilottoCopy -ErrorAction Stop | Out-Null
foreach ($ilottoFile in @('source_history.yaml', 'verified_history.yaml', 'reconciliation.json', 'replay_history.json', 'forecasts.json', 'manifest.json')) {
    Copy-Item -LiteralPath (Join-Path $ilottoRun $ilottoFile) -Destination $ilottoCopy -ErrorAction Stop
}
$ilottoRun = $ilottoCopy
```

## Read the workbook

| Worksheet | Contents |
| --- | --- |
| Summary | Development and holdout comparison, draw counts, and the holdout ticket hit chart |
| Draw History | Winning numbers, original and official keys, cutoff, training count, prediction status, tickets, matched numbers, and scores |
| Forecasts | One row per scored draw and model with all 49 marginal estimates. Draws on the same date share the recorded fit |
| Ticket Hits and Holdout Intervals | Observed, sampled uniform, and exact fair hit counts, plus paired uncertainty intervals |
| Number Stats | Historical frequency and holdout marginal estimates and Brier scores for each number |
| Feature History and Model Inputs | Raw geometry and movement, plus the 84 ordered inputs after each draw |
| Components and Component Movement | Interval, members, midpoint, span, matches, appearances, and disappearances for each threshold |
| Geometry Stats and Rank and Spacing | Observed summaries and exact fair distributions for ranked values, gaps, nearest neighbors, span, wrap, and rank changes |
| Close Pairs, Cluster Counts, and Cluster Transitions | The full close-pair curve, exact fair component counts, and transitions between observed component counts |
| Rolling Stats and Rolling Reference | Draw-count rolling levels, z-scores, and simultaneous fair limits |
| Fair Audit and Fair Simulations | The observed joint maximum, Monte Carlo p-value, and all replicate maxima |
| Reconciliation, Archive Months, and Run Info | Source mappings, coverage, archive links, feature and model settings, timing, and fingerprints |

Feature warm-up means fewer than 20 earlier draws. Training warm-up means a complete input window and fewer than 64 training targets. Scored rows have both forecasts. Blank ticket and score cells mark unavailable predictions. A numeric zero in a hit column means the ticket matched zero numbers.

Brier score and log loss average across the 49 binary inclusion outcomes. The fair marginal reference is `6/49` per number. A fair six-number ticket has `36/49` expected hits and a six-hit probability of `1/13,983,816`. The geometry and movement statistics describe observed draws. Forecast results are experimental estimates from a single historical replay and seed.

## Recorded historical run

The [completed workbook](../outputs/dispersion-20261205T171213Z-b2973bfc/dispersion_backtest.xlsx) contains 20 feature warm-up draws, 64 training warm-up draws, 565 scored development draws, and 161 scored holdout draws. The first forecast is dated 2019-10-24 and the holdout begins on 2025-05-25. The 1,388 CPU fits completed in 194.1 seconds with four threads.

| Holdout comparison | Brier | Log loss | Mean ticket hits |
| --- | ---: | ---: | ---: |
| Occurrence | 0.108469 | 0.376641 | 0.714286 |
| Occurrence + Dispersion | 0.108912 | 0.378508 | 0.708075 |
| Exact fair reference | 0.107455 | 0.371776 | 0.734694 |

Adding dispersion increased holdout Brier score by 0.000442. The paired 95% block-bootstrap interval was 0.000043 to 0.000816. The sampled uniform ticket averaged 0.720497 matches. The joint rolling comparison had a Monte Carlo p-value of 0.8961.
