"""Local Windows host and bridge for the feature comparison GUI."""

import json
import logging
import math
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
from ilotto.features import comparison_feature_catalog
from ilotto.freshness_study import FRESHNESS_STUDY_PREFIX, run_freshness_study
from ilotto.history import RECONCILIATION_JSON, VERIFIED_JSON, VERIFIED_YAML, VerifiedHistory, load_verified_history

_ACTIVE_STATES = {"running", "cancelling", "saving"}
_RUN_PREFIXES = (f"{COMPARISON_PREFIX}-", f"{FRESHNESS_STUDY_PREFIX}-")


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


def _study_results(directory: Path, manifest: dict[str, Any]) -> dict[str, object]:
    path = directory / "study.json"
    if path.resolve().parent != directory:
        raise ValueError("A saved freshness study file points outside its folder")
    study = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(study, dict) or study.get("schema_version") != 1:
        raise ValueError("Unsupported freshness study summary")
    blocks, pairs = study.get("holdout_block_dates"), study.get("paired_holdout_against_current")
    if type(blocks) is not int or blocks < 1 or not isinstance(pairs, dict):
        raise ValueError("The saved freshness study is incomplete")

    variants = {row["name"] for row in manifest["ranked"]}
    for candidate, pair in pairs.items():
        if candidate not in variants or not isinstance(pair, dict) or pair.get("control") not in variants:
            raise ValueError("The saved freshness study has an unknown comparison")
        for metric in ("mean_hits", "brier"):
            interval = pair["gains"][metric]
            if (
                not isinstance(interval, list) or len(interval) != 3 or interval[0] is None
                or any(value is not None and (type(value) not in (int, float) or not math.isfinite(value))
                       for value in interval)
            ):
                raise ValueError("The saved freshness study has an invalid interval")
    return {"block_dates": blocks, "matched_gains": pairs}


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
            "features": [asdict(feature) for feature in comparison_feature_catalog(self._config.windows)],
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
        return self._start_replay(lambda verified: self._compare(verified, variants, selection_metric))

    def start_freshness_study(self) -> dict[str, object]:
        return self._start_replay(
            lambda verified: run_freshness_study(
                verified, self._output_dir, self._config, progress=self._update_progress,
                cancelled=self._cancel.is_set, before_publish=self._begin_saving,
            ),
        )

    def _start_replay(self, replay: Callable[[VerifiedHistory], Path]) -> dict[str, object]:
        with self._lock:
            if self._closing or self._job.state in _ACTIVE_STATES:
                return _failure("A comparison is already running")
            if self._history is None:
                return _failure("Select a verified history snapshot first")
            self._cancel.clear()
            self._job = _Job("running")
            worker = Thread(
                target=self._replay, args=(self._history, replay), name="ilotto-comparison",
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

    def _begin_saving(self) -> None:
        with self._lock:
            if self._cancel.is_set():
                raise ComparisonCancelled()
            self._job.state = "saving"

    def _compare(
        self, verified: VerifiedHistory, variants: tuple[FeatureVariant, ...], metric: SelectionMetric,
    ) -> Path:
        started = perf_counter()
        result = run_feature_comparison(
            verified, variants, metric, self._config, disjoint_groups=True, progress=self._update_progress,
            cancelled=self._cancel.is_set,
        )
        self._begin_saving()
        return save_comparison(self._output_dir, verified, result, perf_counter() - started)

    def _replay(self, selected_history: VerifiedHistory, replay: Callable[[VerifiedHistory], Path]) -> None:
        try:
            verified = load_verified_history(selected_history.history.path)
            if verified.history.sha256 != selected_history.history.sha256:
                raise ValueError("Verified history changed. Select the snapshot again")
            run = replay(verified)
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

    def _run_directories(self, run_id: str) -> tuple[Path, Path]:
        if not isinstance(run_id, str) or not run_id.startswith(_RUN_PREFIXES):
            raise ValueError("Select a saved comparison")
        run = self._output_dir / run_id
        if run.name != run_id or run.resolve().parent != self._output_dir or run.is_symlink():
            raise ValueError("Select a saved comparison from the configured output folder")
        directory = run
        if run_id.startswith(f"{FRESHNESS_STUDY_PREFIX}-"):
            comparisons = tuple(run.glob(f"{COMPARISON_PREFIX}-*"))
            if len(comparisons) != 1:
                raise ValueError("The saved freshness study is incomplete")
            directory = comparisons[0]
            if directory.resolve().parent != run or directory.is_symlink():
                raise ValueError("A saved freshness comparison points outside its folder")
        for filename in ("manifest.json", VERIFIED_YAML, VERIFIED_JSON, RECONCILIATION_JSON, "forecasts.json"):
            if (directory / filename).resolve().parent != directory:
                raise ValueError("A saved comparison file points outside its folder")
        return run, directory

    def list_comparisons(self) -> dict[str, object]:
        runs = []
        try:
            directories = sorted(
                (directory for prefix in _RUN_PREFIXES for directory in self._output_dir.glob(f"{prefix}*")),
                key=lambda directory: directory.name.rsplit("-", 2)[-2], reverse=True,
            )
            for directory in directories:
                try:
                    run, comparison = self._run_directories(directory.name)
                    manifest = read_comparison_manifest(comparison)
                    summary = {key: manifest[key] for key in ("selected", "metric", "first_draw", "last_draw", "synthetic")}
                    runs.append({**summary, "run_id": run.name, "study": run != comparison})
                except (OSError, ValueError, KeyError):
                    continue
        except OSError as error:
            return _failure(str(error))
        return _success(runs)

    def open_comparison(self, run_id: str) -> dict[str, object]:
        try:
            run, comparison = self._run_directories(run_id)
            _, manifest = load_comparison(comparison)
            if run != comparison:
                manifest.update(run_id=run.name, study=True, study_details=_study_results(run, manifest))
            return _success(manifest)
        except (OSError, ValueError) as error:
            return _failure(str(error))
        except (KeyError, TypeError, OverflowError):
            return _failure("The saved comparison is incomplete")

    def use_comparison_history(self, run_id: str) -> dict[str, object]:
        try:
            _, comparison = self._run_directories(run_id)
            verified, _ = load_comparison(comparison)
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
