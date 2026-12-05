# iLotto

iLotto is a Python research project for Romanian Lotto 6/49. Its current package exposes the standalone PyTorch `LottoLSTM` model from `ilotto.models`.

## Documentation

- [Getting started](docs/source/getting-started.rst)
- [Python API](docs/source/model-api.rst)
- [First Steps — Port the standalone Lotto LSTM into iLotto](docs/source/standalone-lstm-port.rst)

Build the Sphinx documentation from the repository root.

```console
uv run --locked --group docs sphinx-build -W -b html docs/source docs/build/html
```

Open `docs/build/html/index.html` to read the generated site.
