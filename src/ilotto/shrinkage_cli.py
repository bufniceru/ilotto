"""Prepare or confirm the two overlap blends."""

import argparse
import json
import sys
from datetime import date
from functools import partial
from pathlib import Path

from ilotto.backtest import BacktestConfig, configure_cpu
from ilotto.history import load_verified_history
from ilotto.shrinkage_confirmation import run_confirmation
from ilotto.shrinkage_runs import run_shrinkage_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ilotto", description="Lotto 6/49 overlap blend experiment")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Compare and freeze the two rankings")
    for option in ("history", "calibration-cache", "branch-run", "joint-run", "markov-run", "study"):
        prepare.add_argument(f"--{option}", type=Path, required=True)
    prepare.add_argument("--freeze-date", type=date.fromisoformat, required=True,
                         help="Freeze date in Europe/Bucharest")
    confirm = commands.add_parser("backtest", help="Score the fixed fresh-data confirmation")
    confirm.add_argument("--history", type=Path, required=True, help="Extended verified history")
    confirm.add_argument("--selection", type=Path, required=True, help="Frozen selection.json")
    confirm.add_argument("--workers", type=int, default=3, help="Parallel base-seed fits")
    for command in (prepare, confirm):
        command.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args(argv)
    try:
        config = BacktestConfig()
        configure_cpu(config.threads)
        verified = load_verified_history(args.history)
        if args.command == "prepare":
            print(run_shrinkage_experiment(
                verified, args.output_dir, args.calibration_cache, args.branch_run,
                args.joint_run, args.markov_run, args.study, args.freeze_date, config,
            ))
        else:
            result = run_confirmation(
                verified, args.selection, args.output_dir, workers=args.workers,
                progress=partial(print, flush=True),
            )
            print(json.dumps(result, indent=2))
    except (OSError, ValueError) as error:
        print(f"ilotto: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
