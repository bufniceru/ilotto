"""Command-line entry points for iLotto's research workflow."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

from ilotto.history import load_history, load_verified_history, parse_day, save_history_bundle
from ilotto.reconcile import reconcile_history


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ilotto", description="Romanian Lotto 6/49 experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    history = commands.add_parser("history", help="Verify draw history")
    history_commands = history.add_subparsers(dest="history_command", required=True)
    reconcile = history_commands.add_parser("reconcile", help="Compare with the official archive")
    reconcile.add_argument("--history", type=Path, default=Path("data/history.yaml"))
    reconcile.add_argument("--from", type=parse_day, dest="start")
    reconcile.add_argument("--through", type=parse_day, required=True)
    reconcile.add_argument("--output-dir", type=Path, default=Path("outputs"))
    bundle = history_commands.add_parser("bundle", help="Copy verified draws and their evidence into one JSON file")
    bundle.add_argument("--history", type=Path, required=True, help="Verified input snapshot")
    bundle.add_argument("--output-dir", type=Path, default=Path("outputs"))

    backtest = commands.add_parser("backtest", help="Replay a verified history on CPU")
    backtest.add_argument("--history", type=Path, required=True, help="Verified history snapshot")
    backtest.add_argument("--output-dir", type=Path, default=Path("outputs"))
    backtest.add_argument("--seed", type=int, default=42)
    backtest.add_argument("--threads", type=int, default=4)

    report = commands.add_parser("report-data", help="Build Excel source tables from a saved replay")
    report.add_argument("--run", type=Path, required=True)

    gui = commands.add_parser("gui", help="Open the Windows feature comparison GUI")
    gui.add_argument("--output-dir", type=Path, default=Path("outputs"))

    args = parser.parse_args(argv)
    try:
        if args.command == "history":
            if args.history_command == "bundle":
                print(save_history_bundle(args.output_dir, load_verified_history(args.history)))
            else:
                if load_history(args.history).synthetic:
                    raise ValueError("Official history reconciliation requires historical draws")
                print(reconcile_history(args.history, args.through, args.output_dir, start=args.start))
        elif args.command == "backtest":
            import torch

            from ilotto.backtest import BacktestConfig, run_backtest
            from ilotto.runs import save_run

            verified = load_verified_history(args.history)
            config = BacktestConfig(seed=args.seed, threads=args.threads)
            torch.set_num_threads(config.threads)
            torch.set_num_interop_threads(1)
            started = perf_counter()
            result = run_backtest(verified, config, progress=lambda message: print(message, flush=True))
            print(save_run(args.output_dir, verified, result, config, perf_counter() - started))
        elif args.command == "report-data":
            from ilotto.reporting import save_report_data

            print(save_report_data(args.run, progress=lambda message: print(message, flush=True)))
        else:
            from ilotto.desktop import launch_gui

            launch_gui(args.output_dir)
    except (OSError, ValueError) as error:
        print(f"ilotto: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
