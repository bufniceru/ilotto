"""Entry point for the windowed iLotto executable."""

import argparse
import ctypes
import sys
from pathlib import Path


def main() -> int:
    base = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path.cwd()
    parser = argparse.ArgumentParser(prog="iLotto")
    parser.add_argument("--output-dir", type=Path, default=base / "outputs")
    args = parser.parse_args()
    try:
        from ilotto.desktop import launch_gui

        launch_gui(args.output_dir)
    except Exception as error:
        ctypes.windll.user32.MessageBoxW(None, f"iLotto could not start.\n\n{error}", "iLotto", 0x10)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
