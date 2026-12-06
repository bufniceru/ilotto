# iLotto

iLotto is a Python research project for Romanian Lotto 6/49. One PyTorch
`LottoLSTM` learns jointly from occurrence, rolling and full-history frequencies,
age, and EWMA inputs.
The walk-forward replay scores its tickets and per-number estimates against
fair-draw baselines.

## Research workflow

Use Python 3.12 and `uv`. The [PowerShell walkthrough](docs/source/getting-started.rst)
shows how to pass each command's output to the next.

1. Run `ilotto history reconcile` to publish a verified history snapshot.
2. Run `ilotto backtest` on that snapshot to save a walk-forward replay.
3. Run `ilotto report-data` on the saved replay and export the Excel workbook
   with the bundled spreadsheet runtime.

On Windows, use the [feature comparison GUI](docs/source/desktop.rst) to
choose which inputs reach the LSTM and compare named variants on verified history.
The same guide covers building a portable `iLotto.exe`.

## Exhaustive input comparison

Run all 63 input combinations on the same verified history.

```powershell
uv run --locked python scripts/sweep_inputs.py --history PATH
```

The sweep ranks by mean ticket hits on development and scores every input combination
on the later holdout. It logs progress by combination and saves a leaderboard,
the verified snapshot, configuration, and forecasts in a new `outputs/input-sweep-…`
directory. A full historical sweep takes roughly two hours on the current CPU.

## Freshness input encoding study

Compare current inputs, log-transformed age, and study scaling on three
matched input sets.

In the Windows GUI, choose verified history and select **Run freshness study**.
The results and matched-control gains appear in the app.

```powershell
uv run --locked python scripts/study_freshness_inputs.py --history PATH
```

The study saves its recipes, forecasts, and paired diagnostic holdout gains
under `outputs/freshness-input-study-…`. Use a later untouched block to assess
whether a gain generalizes.

On Windows, build the standalone study executable with
`uv run --locked --group packaging pyinstaller --noconfirm ilotto_freshness_study.spec`.
Double-click `dist/iLotto-freshness-study.exe` and choose a verified history
to run all nine variants. The console shows progress and the completed report
path. By default, the executable saves runs in `outputs` beside itself.

## Documentation

- [Getting started](docs/source/getting-started.rst)
- [Freshness inputs](docs/source/freshness.rst)
- [Implementation design](docs/source/implementation-design.rst)
- [Python API](docs/source/model-api.rst)
- [Step 1. Port the standalone Lotto LSTM](docs/source/standalone-lstm-port.rst)
- [Step 2. Reconcile Lotto history, backtest freshness inputs, and export Excel](docs/source/step-2-freshness-replay.rst)

Build the Sphinx documentation from the repository root.

```console
uv run --locked --group docs sphinx-build -W --keep-going -b html docs/source docs/build/html
```

Open `docs/build/html/index.html` to read the generated site.
