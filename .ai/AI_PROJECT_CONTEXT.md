# iLotto project context

## Product and current state

iLotto is a Python application for exploring how an LSTM forecasts Romanian Lotto 6/49 draws and how those forecasts compare with fair-draw baselines. Its first interface is a local CLI. The intended users are researchers and contributors who want to validate history, run experiments, inspect forecasts, and reproduce results.

As of 2026-12-05, the iLotto workspace contains Markdown guidance. The workflows below describe the first version's design. Verify available commands, paths, and formats against the implementation as it takes shape.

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

On the current Windows workspace, the reference checkouts are at `D:\code_py\lotto_ltsm`, `C:\code_py_ai\lotto_nn`, and `C:\code_py\rand_ai`. Treat them as optional design references for iLotto. Dashboards, desktop presentation, strategy portfolios, and executable packaging are possible follow-up work.

## Open choices

Confirm the historical data source and reuse terms, the initial model settings, and the intended public CLI and saved-run formats during implementation. Record durable choices in the [decision log](AI_DECISION_LOG.md).
