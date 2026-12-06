"""Command-line entry point for the joint-ticket experiment."""

import argparse
import sys
from functools import partial
from pathlib import Path

from ilotto.backtest import BacktestConfig, configure_cpu
from ilotto.history import load_verified_history
from ilotto.joint_runs import run_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ilotto", description="Romanian Lotto 6/49 experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    backtest = commands.add_parser("backtest", help="Replay the joint ticket forecast and controls")
    backtest.add_argument("--history", required=True, type=Path, help="Verified history snapshot")
    backtest.add_argument("--output-dir", type=Path, default=Path("outputs"))
    backtest.add_argument("--calibration-cache", type=Path, help="Saved pre-date calibration fits")
    backtest.add_argument("--branch-run", type=Path, help="Saved comparison-date branch fits")
    backtest.add_argument("--workers", type=int, default=1, help="Parallel CPUs for base-seed replays")
    args = parser.parse_args(argv)
    try:
        config = BacktestConfig()
        configure_cpu(config.threads)
        verified = load_verified_history(args.history)
        print(run_experiment(
            verified, args.output_dir, config, calibration_cache=args.calibration_cache,
            branch_run=args.branch_run, workers=args.workers, progress=partial(print, flush=True),
        ))
    except (OSError, ValueError) as error:
        print(f"ilotto: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
