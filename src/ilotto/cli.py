"""Command-line entry points for the dispersion replay and report tables."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

from ilotto.history import load_verified_history, parse_day


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ilotto", description="Romanian Lotto 6/49 experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    backtest = commands.add_parser("backtest", help="Replay two LSTM inputs on reconciled draw history")
    backtest.add_argument("--history", type=Path, default=Path("data/history.yaml"))
    backtest.add_argument(
        "--verified-history", required=True, type=Path,
        help="Archived YAML snapshot with reconciliation.json beside it",
    )
    backtest.add_argument("--through", required=True, type=parse_day, help="Final replay date, inclusive")
    backtest.add_argument("--output-dir", type=Path, default=Path("outputs"))
    backtest.add_argument("--seed", type=int, default=42)
    backtest.add_argument("--threads", type=int, default=4)
    report = commands.add_parser("report-data", help="Rebuild Excel source tables from a saved replay")
    report.add_argument("--run", required=True, type=Path)
    args = parser.parse_args(argv)

    def progress(message: str) -> None:
        print(message, flush=True)

    try:
        if args.command == "backtest":
            import torch

            from ilotto.backtest import BacktestConfig, run_backtest
            from ilotto.runs import save_run

            config = BacktestConfig(seed=args.seed, threads=args.threads)
            history = load_verified_history(args.history, args.verified_history, args.through)
            torch.set_num_threads(config.threads)
            torch.set_num_interop_threads(1)
            started = perf_counter()
            result = run_backtest(history.draws, config, progress=progress)
            print(save_run(args.output_dir, history, result, config, perf_counter() - started))
        else:
            from ilotto.reporting import save_report_data

            print(save_report_data(args.run, progress=progress))
    except (OSError, ValueError) as error:
        print(f"ilotto: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
