"""Local Windows host and bridge for the feature comparison GUI."""

import logging
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Event, Lock, Thread
from time import perf_counter
from typing import Any

import torch

from ilotto.backtest import BacktestConfig
from ilotto.comparison import (
    ALL_INPUTS,
    OCCURRENCE_ONLY,
    ComparisonCancelled,
    ComparisonProgress,
    FeatureVariant,
    SelectionMetric,
    comparison_candidates,
    parse_selection_metric,
    run_feature_comparison,
)
from ilotto.comparison_runs import COMPARISON_PREFIX, load_comparison, read_comparison_manifest, save_comparison
from ilotto.features import feature_catalog
from ilotto.history import RECONCILIATION_JSON, VERIFIED_JSON, VERIFIED_YAML, VerifiedHistory, load_verified_history

_ACTIVE_STATES = {"running", "cancelling", "saving"}


@dataclass(slots=True)
class _Job:
    state: str = "idle"
    progress: ComparisonProgress | None = None
    run_id: str | None = None
    error: str | None = None


def _success(value: object) -> dict[str, object]:
    return {"ok": True, "value": value}


def _failure(error: str) -> dict[str, object]:
    return {"ok": False, "error": error}


def _history_info(verified: VerifiedHistory) -> dict[str, object]:
    history = verified.history
    return {
        "filename": history.path.name,
        "first_draw": history.draws[0].day.isoformat(),
        "last_draw": history.draws[-1].day.isoformat(),
        "draw_count": len(history.draws),
        "sha256": history.sha256,
        "synthetic": history.synthetic,
    }


class DesktopApi:
    """Expose only typed setup, replay, and saved comparison operations."""

    def __init__(
        self, output_dir: Path, pick_history: Callable[[], Path | None], config: BacktestConfig = BacktestConfig(),
    ) -> None:
        self._output_dir = output_dir.resolve()
        self._pick_history = pick_history
        self._config = config
        self._history: VerifiedHistory | None = None
        self._job = _Job()
        self._lock = Lock()
        self._cancel = Event()
        self._worker: Thread | None = None
        self._closing = False

    def get_setup(self) -> dict[str, object]:
        return {
            "features": [asdict(feature) for feature in feature_catalog(self._config.windows)],
            "initial_variant": asdict(OCCURRENCE_ONLY),
            "full_variant": asdict(ALL_INPUTS),
        }

    def choose_history(self) -> dict[str, object]:
        try:
            path = self._pick_history()
            if path is None:
                return _success(None)
            return self._use_history(load_verified_history(path))
        except (OSError, ValueError) as error:
            return _failure(str(error))
        except (KeyError, TypeError):
            return _failure("The reconciliation evidence is incomplete")

    def _use_history(self, verified: VerifiedHistory) -> dict[str, object]:
        with self._lock:
            if self._closing or self._job.state in _ACTIVE_STATES:
                return _failure("Wait for the current comparison to finish before changing history")
            self._history = verified
        return _success(_history_info(verified))

    def start_comparison(self, rows: list[dict[str, Any]], metric: str) -> dict[str, object]:
        try:
            if not isinstance(rows, list) or not all(
                isinstance(row, dict) and isinstance(row.get("feature_ids"), list) for row in rows
            ):
                raise ValueError("Invalid variant list")
            variants = tuple(FeatureVariant(row.get("name"), tuple(row["feature_ids"])) for row in rows)
            comparison_candidates(variants, disjoint_groups=True)
            selection_metric = parse_selection_metric(metric)
        except ValueError as error:
            return _failure(str(error))

        with self._lock:
            if self._closing or self._job.state in _ACTIVE_STATES:
                return _failure("A comparison is already running")
            if self._history is None:
                return _failure("Select a verified history snapshot first")
            self._cancel.clear()
            self._job = _Job("running")
            worker = Thread(
                target=self._compare, args=(self._history, variants, selection_metric), name="ilotto-comparison",
            )
            try:
                worker.start()
            except RuntimeError as error:
                self._job = _Job()
                return _failure(f"Could not start the comparison worker. {error}")
            self._worker = worker
            return _success(asdict(self._job))

    def get_status(self) -> dict[str, object]:
        with self._lock:
            return asdict(self._job)

    def cancel_comparison(self) -> dict[str, object]:
        with self._lock:
            if self._job.state == "running":
                self._cancel.set()
                self._job.state = "cancelling"
            return asdict(self._job)

    def _update_progress(self, progress: ComparisonProgress) -> None:
        with self._lock:
            self._job.progress = progress

    def _compare(
        self, selected_history: VerifiedHistory, variants: tuple[FeatureVariant, ...], metric: SelectionMetric,
    ) -> None:
        try:
            started = perf_counter()
            verified = load_verified_history(selected_history.history.path)
            if verified.history.sha256 != selected_history.history.sha256:
                raise ValueError("Verified history changed. Select the snapshot again")
            result = run_feature_comparison(
                verified, variants, metric, self._config, disjoint_groups=True, progress=self._update_progress,
                cancelled=self._cancel.is_set,
            )
            with self._lock:
                if self._cancel.is_set():
                    raise ComparisonCancelled()
                self._job.state = "saving"
            run = save_comparison(self._output_dir, verified, result, perf_counter() - started)
        except ComparisonCancelled:
            with self._lock:
                self._job.state = "cancelled"
        except (OSError, ValueError) as error:
            with self._lock:
                self._job = _Job("failed", error=str(error))
        except Exception:
            logging.getLogger(__name__).exception("Feature comparison failed")
            message = "The comparison failed."
            if not getattr(sys, "frozen", False) and sys.stderr is not None:
                message += " See the iLotto console for details."
            with self._lock:
                self._job = _Job("failed", error=message)
        else:
            with self._lock:
                self._job = _Job("complete", run_id=run.name)

    def _run_directory(self, run_id: str) -> Path:
        if not isinstance(run_id, str) or not run_id.startswith(f"{COMPARISON_PREFIX}-"):
            raise ValueError("Select a saved comparison")
        directory = self._output_dir / run_id
        if directory.name != run_id or directory.resolve().parent != self._output_dir or directory.is_symlink():
            raise ValueError("Select a saved comparison from the configured output folder")
        for filename in ("manifest.json", VERIFIED_YAML, VERIFIED_JSON, RECONCILIATION_JSON, "forecasts.json"):
            if (directory / filename).resolve().parent != directory:
                raise ValueError("A saved comparison file points outside its folder")
        return directory

    def list_comparisons(self) -> dict[str, object]:
        runs = []
        try:
            directories = sorted(self._output_dir.glob(f"{COMPARISON_PREFIX}-*"), reverse=True)
            for directory in directories:
                try:
                    run = read_comparison_manifest(self._run_directory(directory.name))
                    runs.append({key: run[key] for key in (
                        "run_id", "selected", "metric", "first_draw", "last_draw", "synthetic",
                    )})
                except (OSError, ValueError, KeyError):
                    continue
        except OSError as error:
            return _failure(str(error))
        return _success(runs)

    def open_comparison(self, run_id: str) -> dict[str, object]:
        try:
            _, manifest = load_comparison(self._run_directory(run_id))
            return _success(manifest)
        except (OSError, ValueError) as error:
            return _failure(str(error))
        except (KeyError, TypeError):
            return _failure("The saved comparison is incomplete")

    def use_comparison_history(self, run_id: str) -> dict[str, object]:
        try:
            verified, _ = load_comparison(self._run_directory(run_id))
            return self._use_history(verified)
        except (OSError, ValueError) as error:
            return _failure(str(error))
        except (KeyError, TypeError):
            return _failure("The saved comparison is incomplete")

    def _shutdown(self) -> None:
        with self._lock:
            self._closing = True
            if self._job.state == "running":
                self._cancel.set()
            worker = self._worker
        if worker is not None:
            worker.join()


def launch_gui(output_dir: Path) -> None:
    if sys.platform != "win32":
        raise ValueError("The desktop GUI requires Windows and Microsoft Edge WebView2")
    try:
        import webview
    except ImportError as error:
        raise ValueError("Install the desktop dependencies with 'uv sync --locked --extra gui'") from error

    assets = Path(__file__).with_name("gui_assets")
    if not all((assets / name).is_file() for name in ("index.html", "app.js", "app.css")):
        raise ValueError("Build the desktop frontend with 'bun run --cwd frontend build'")

    config = BacktestConfig()
    torch.set_num_threads(config.threads)
    torch.set_num_interop_threads(1)

    def pick_history() -> Path | None:
        selected = window.create_file_dialog(
            webview.FileDialog.OPEN, directory=str(output_dir.resolve()),
            file_types=("Verified history (*.json;*.yaml;*.yml)",),
        )
        return Path(selected[0]) if selected else None

    api = DesktopApi(output_dir, pick_history, config)
    webview.settings["ALLOW_DOWNLOADS"] = False
    webview.settings["ALLOW_FILE_URLS"] = False
    window = webview.create_window(
        "iLotto Feature Comparisons", str(assets / "index.html"), js_api=api,
        width=1240, height=920, min_size=(620, 560), background_color="#f5f6f2", text_select=True,
    )
    try:
        webview.start(gui="edgechromium", private_mode=True)
    except webview.WebViewException as error:
        raise ValueError(f"Could not start the WebView2 window. {error}") from error
    finally:
        api._shutdown()
