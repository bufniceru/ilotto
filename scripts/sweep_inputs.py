"""Run the exhaustive iLotto benchmark on verified history."""

import argparse
import sys
from pathlib import Path

import torch

from ilotto.backtest import BacktestConfig
from ilotto.comparison import ComparisonProgress
from ilotto.history import load_verified_history
from ilotto.sweep import run_input_sweep


def _log_progress(progress: ComparisonProgress) -> None:
    if progress.variant_index == 1 and progress.completed_dates == 0:
        print(
            f"{progress.phase} started with {progress.variant_count} combinations "
            f"and {progress.total_dates} dates per combination.",
            flush=True,
        )
    if progress.completed_dates == progress.total_dates:
        print(f"{progress.phase} {progress.variant_index}/{progress.variant_count}  {progress.variant}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, type=Path, help="Verified history JSON or YAML snapshot")
    parser.add_argument("--output-dir", default=Path("outputs"), type=Path, help="Folder for the completed benchmark")
    args = parser.parse_args()

    try:
        config = BacktestConfig()
        torch.set_num_threads(config.threads)
        torch.set_num_interop_threads(1)
        verified = load_verified_history(args.history)
        print(run_input_sweep(verified, args.output_dir, config, progress=_log_progress), flush=True)
    except (OSError, ValueError) as error:
        print(f"iLotto input sweep failed. {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
