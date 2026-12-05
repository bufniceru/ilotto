# iLotto

iLotto is a Python research project for Romanian Lotto 6/49. The dispersion backtest compares occurrence inputs with occurrence plus draw geometry using the PyTorch `LottoLSTM`.

## Run the dispersion backtest

Use Python 3.12 and `uv` from the repository root.

```powershell
uv sync --locked
uv run --locked ilotto backtest --history data/history.yaml --verified-history outputs/freshness-20261205T155308Z-94805379/verified_history.yaml --through 2026-11-29
```

The last line gives the run directory. The [Excel creation guide](docs/dispersion-excel.md) explains how to generate the report tables, export and verify the workbook, and regenerate it from a saved replay.

## Documentation

- [Getting started](docs/source/getting-started.rst)
- [Proximity and dispersion inputs](docs/source/proximity.rst)
- [Implementation design](docs/source/implementation-design.rst)
- [Python API](docs/source/model-api.rst)
- [Dispersion and proximity study](studies/Lotto_649_Dispersion_Study.md)
- [Step 1. Port the standalone Lotto LSTM into iLotto](docs/source/standalone-lstm-port.rst)
- [Step 3. Dispersion inputs and progressive LSTM backtest](docs/source/step-3-dispersion-replay.rst)

Build the Sphinx documentation from the repository root.

```console
uv run --locked --group docs sphinx-build -E -a -n -W --keep-going -b html docs/source docs/build/html
```

Open `docs/build/html/index.html` to read the generated site.
