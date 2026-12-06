"""Command-line entry point for the frozen overlap replay."""

import argparse
import sys
from pathlib import Path

from ilotto.backtest import BacktestConfig, configure_cpu
from ilotto.history import load_verified_history
from ilotto.markov_runs import run_markov_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ilotto", description="Romanian Lotto 6/49 experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    backtest = commands.add_parser("backtest", help="Replay the frozen Markov–Bayes forecasts")
    backtest.add_argument("--history", required=True, type=Path, help="Verified history snapshot")
    backtest.add_argument("--branch-run", required=True, type=Path, help="Saved LSTM replay")
    backtest.add_argument("--joint-run", required=True, type=Path, help="Saved joint-score replay")
    backtest.add_argument("--study", required=True, type=Path, help="Follow-up study for provenance")
    backtest.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args(argv)
    try:
        config = BacktestConfig()
        configure_cpu(config.threads)
        verified = load_verified_history(args.history)
        print(run_markov_experiment(
            verified, args.output_dir, args.branch_run, args.joint_run, args.study, config,
        ))
    except (OSError, ValueError) as error:
        print(f"ilotto: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
