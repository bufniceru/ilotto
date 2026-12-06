# iLotto

iLotto is a Python research project for Romanian Lotto 6/49. Its current package exposes the standalone PyTorch `LottoLSTM` model from `ilotto.models`.

## Affinity shrinkage research

This branch contains the experimental Frequency and Occurrence overlap blends. The frozen selection records the ranking, weight, and 527-draw fresh-data gate.

Use Python 3.12 and the locked dependencies to run the tests and the experiment CLI.

```powershell
uv sync --locked
uv run --locked pytest
uv run --locked ilotto --help
```

Pass the frozen run’s selection and an extended verified history to the backtest command. Before the sample is complete, the command reports the number of available draws.

```powershell
uv run --locked ilotto backtest --history 'path/to/verified_history.yaml' --selection 'path/to/selection.json'
```

The verified history uses the reconciliation sidecar beside its YAML file. Keep completed run files together so the command can verify their fingerprints.

## Documentation

- [Getting started](docs/source/getting-started.rst)
- [Python API](docs/source/model-api.rst)
- [First Steps — Port the standalone Lotto LSTM into iLotto](docs/source/standalone-lstm-port.rst)

Build the Sphinx documentation from the repository root.

```console
uv run --locked --group docs sphinx-build -W -b html docs/source docs/build/html
```

Open `docs/build/html/index.html` to read the generated site.
