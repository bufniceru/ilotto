"""Compare the study's freshness encodings on verified draw history."""

import argparse
import sys
from pathlib import Path

import torch

from ilotto.backtest import BacktestConfig
from ilotto.comparison import ComparisonProgress
from ilotto.freshness_study import run_freshness_study
from ilotto.history import load_verified_history


def _log_progress(progress: ComparisonProgress) -> None:
    if progress.variant_index == 1 and progress.completed_dates == 0:
        print(f"{progress.phase} started on {progress.total_dates} dates per recipe.", flush=True)
    if progress.completed_dates == progress.total_dates:
        print(f"{progress.phase} {progress.variant_index}/{progress.variant_count}  {progress.variant}", flush=True)


def _choose_history(initial_dir: Path) -> Path | None:
    from tkinter import TclError, Tk, filedialog

    try:
        window = Tk()
        try:
            window.withdraw()
            window.attributes("-topmost", True)
            selected = filedialog.askopenfilename(
                parent=window,
                title="Choose verified iLotto history",
                initialdir=initial_dir,
                filetypes=(("Verified history", ("*.json", "*.yaml", "*.yml")),),
            )
        finally:
            window.destroy()
    except TclError as error:
        raise OSError("Could not open the history picker. Start the executable with --history PATH.") from error
    return Path(selected) if selected else None


def main() -> int:
    portable = getattr(sys, "frozen", False)
    interactive = portable and len(sys.argv) == 1
    base = Path(sys.executable).resolve().parent if portable else Path()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=not interactive, type=Path, help="Verified history JSON or YAML snapshot")
    parser.add_argument("--output-dir", default=base / "outputs", type=Path, help="Folder for the completed study")
    args = parser.parse_args()

    try:
        history = args.history
        if interactive:
            history = _choose_history(args.output_dir if args.output_dir.is_dir() else base)
            if history is None:
                return 0
        config = BacktestConfig()
        torch.set_num_threads(config.threads)
        torch.set_num_interop_threads(1)
        verified = load_verified_history(history)
        result = run_freshness_study(verified, args.output_dir, config, progress=_log_progress)
        print(result / "report.md" if interactive else result, flush=True)
    except (OSError, ValueError) as error:
        print(f"iLotto freshness study failed. {error}", file=sys.stderr)
        status = 2
    else:
        status = 0
    if interactive:
        try:
            input("Press Enter to close.")
        except EOFError:
            pass
    return status


if __name__ == "__main__":
    raise SystemExit(main())
