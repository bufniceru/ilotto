# iLotto project context

## Product and current state

iLotto is a Python project for exploring how an LSTM forecasts Romanian Lotto 6/49 draws and how those forecasts compare with fair-draw baselines. It provides a local CLI for researchers and contributors and a Windows desktop GUI for comparing feature sets.

The package provides `from ilotto.models import LottoLSTM`, ported from the standalone `lotto_ltsm` model at revision `af6d444`. The caller supplies a tensor shaped `(batch, sequence_length, input_size)`. The model returns logits shaped `(batch, 49)`, with columns ordered by number from 1 through 49.

The CLI reconciles local history with the official monthly archive, refits a single 343-input freshness LSTM per eligible date, and prepares report tables from saved results. The [project README](../README.md) describes the workflow and Excel export.

The exhaustive input sweep replays all 63 nonempty subsets of the six-input catalog with shared cutoffs and baselines. It saves the development ranking and all holdout results in one experiment directory.

The batch freshness study compares three input sets under the current, log-age, and study-scaled encodings. It saves paired diagnostic gains against the matching current encoding. Its standalone Windows executable includes a verified-history picker and shows replay progress in the console.

The [desktop GUI](../docs/source/desktop.rst) uses the Notes stack with pywebview and WebView2. It scores named, non-overlapping groups of inputs and runs the nine-variant freshness study. It reopens both saved comparison runs and freshness studies from its output folder. The optional PyInstaller build produces a portable Windows x64 executable.

Use `uv sync --locked` to install the package and `uv run --locked pytest` to run its CPU tests. Test tensors are generated in memory.

## First version

1. Load and validate historical draw records with traceable provenance and chronological order.
2. Build causal occurrence and freshness features and train an LSTM on historical windows.
3. Produce next-draw estimates for the 49 numbers and generate valid six-number tickets.
4. Evaluate forecasts chronologically, including walk-forward backtests, with fair-draw probability and ticket baselines.
5. Save enough information to inspect or rerun an experiment, including the dataset identity, configuration, cutoffs, seed, and metrics.

Start with Python 3.12, `uv`, and CPU-first PyTorch. The [architecture guide](AI_ARCHITECTURE.md) describes the intended boundaries, and the [domain guide](AI_DOMAIN_KNOWLEDGE.md) defines draw and evaluation semantics.

## Reference apps

| Reference | Use in iLotto | Where to look in the reference checkout |
| --- | --- | --- |
| `lotto_ltsm` | Primary reference for the CLI workflow, causal LSTM windows, chronological holdouts, walk-forward scoring, and random baselines | `README.md`, `docs/data_format.md`, and `docs/backtesting.md` |
| `lotto_nn` | Secondary reference for managing runs, interpreting experiment results, and ranking tickets | `README.md` and `docs/statements-and-neural-training.md` |
| `rand_ai` | Secondary reference for draw exploration and candidate statistical signals such as freshness and proximity | `README.md` and `docs/app/index.md` |

On the current Windows workspace, the reference checkouts are at `D:\code_py\lotto_ltsm`, `C:\code_py_ai\lotto_nn`, and `C:\code_py\rand_ai`. The desktop host and frontend toolchain follow `D:\code_py\notes`.

## Open choices

The official Romanian Lottery archive is the reference for historical backtests. Resolve source conflicts with official evidence and preserve a separate verified snapshot. Record durable choices in the [decision log](AI_DECISION_LOG.md).
