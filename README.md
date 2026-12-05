# iLotto

iLotto is a Python research project for Romanian Lotto 6/49. It compares causal
occurrence and freshness inputs for the PyTorch `LottoLSTM` against fair-draw
probability and ticket baselines.

## Research workflow

Use Python 3.12 and `uv`. The [PowerShell walkthrough](docs/source/getting-started.rst)
shows how to pass each command's output to the next.

1. Run `ilotto history reconcile` to publish a verified history snapshot.
2. Run `ilotto backtest` on that snapshot to save a walk-forward replay.
3. Run `ilotto report-data` on the saved replay and export the Excel workbook
   with the bundled spreadsheet runtime.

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
