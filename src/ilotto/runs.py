"""Persist and reopen a replay independently of Excel export."""

import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from ilotto.artifacts import staged_run, write_json
from ilotto.backtest import (
    MODEL_NAME,
    TICKET_RANK_WEIGHT,
    BacktestConfig,
    BacktestResult,
    DateForecast,
    DrawScore,
    prepare_replay,
)
from ilotto.features import FEATURE_COUNT, HALF_LIFE
from ilotto.history import (
    VERIFIED_JSON,
    VERIFIED_YAML,
    VerifiedHistory,
    copy_verified_snapshot,
    load_verified_history,
    parse_day,
)

RUN_VERSION = 3
JSON_HISTORY_VERSION = 4
FEATURES_BY_VERSION = {
    1: {"Occurrence": 49, "Frequency": 147, "Age": 245, "EWMA": 294},
    2: {MODEL_NAME: 294},
    RUN_VERSION: {MODEL_NAME: FEATURE_COUNT},
    JSON_HISTORY_VERSION: {MODEL_NAME: FEATURE_COUNT},
}


def _validate_forecasts(result: BacktestResult, config: BacktestConfig) -> None:
    eligible = tuple(
        target for target in result.inputs.dates
        if target.window_start is not None and target.train_count >= config.min_train_targets
    )
    if (
        not eligible
        or result.selected != MODEL_NAME
        or tuple(forecast.date for forecast in result.forecasts) != eligible
        or any(forecast.variant != MODEL_NAME for forecast in result.forecasts)
    ):
        raise ValueError("A full-input replay requires one freshness LSTM forecast per eligible date")


def save_run(
    parent: Path, verified: VerifiedHistory, result: BacktestResult,
    config: BacktestConfig, elapsed: float,
) -> Path:
    _validate_forecasts(result, config)
    if result.inputs.features.values.shape[1] != FEATURE_COUNT:
        raise ValueError(f"New runs require {FEATURE_COUNT} input values per draw")
    with staged_run(parent, "freshness") as (staging, destination):
        snapshot = copy_verified_snapshot(staging, verified)
        version = JSON_HISTORY_VERSION if snapshot.name == VERIFIED_JSON else RUN_VERSION

        forecasts = []
        for forecast in result.forecasts:
            row = asdict(forecast)
            row["date"] = forecast.date.day.isoformat()
            forecasts.append(row)
        results_file = staging / "forecasts.json"
        write_json(results_file, forecasts)
        write_json(staging / "manifest.json", {
            "schema_version": version,
            "run_id": destination.name,
            "history_sha256": verified.history.sha256,
            "original_sha256": verified.reconciliation["original_sha256"],
            "forecasts_sha256": hashlib.sha256(results_file.read_bytes()).hexdigest(),
            "synthetic": verified.history.synthetic,
            "first_draw": verified.history.draws[0].day.isoformat(),
            "last_draw": verified.history.draws[-1].day.isoformat(),
            "draw_count": len(verified.history.draws),
            "selected": result.selected,
            "first_forecast": result.forecasts[0].date.day.isoformat(),
            "holdout_start": result.holdout_start.isoformat(),
            "date_cutoff": "start of the target date in Europe/Bucharest",
            "features": FEATURES_BY_VERSION[version],
            "half_life_draws": HALF_LIFE,
            "model": "LottoLSTM",
            "training_objective": "Binary cross-entropy plus top-six ranking loss",
            "ticket_rank_weight": TICKET_RANK_WEIGHT,
            "config": asdict(config),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "replay_seconds": elapsed,
        }, pretty=True)
    return destination


def load_run(
    directory: Path,
) -> tuple[VerifiedHistory, BacktestConfig, BacktestResult, dict[str, Any]]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    version = manifest.get("schema_version")
    features = FEATURES_BY_VERSION.get(version) if type(version) is int else None
    if features is None or manifest.get("features") != features:
        raise ValueError("Unsupported replay artifact schema")
    snapshot = directory / (VERIFIED_JSON if version == JSON_HISTORY_VERSION else VERIFIED_YAML)
    verified = load_verified_history(snapshot)
    payload = (directory / "forecasts.json").read_bytes()
    if (
        verified.history.sha256 != manifest["history_sha256"]
        or hashlib.sha256(payload).hexdigest() != manifest["forecasts_sha256"]
    ):
        raise ValueError("Saved history or forecasts disagree with the run fingerprint")
    settings = {**manifest["config"], "windows": tuple(manifest["config"]["windows"])}
    config = BacktestConfig(**settings)
    inputs = prepare_replay(verified.history.draws, config, include_full_history_frequency=version >= 3)
    dates = {entry.day: entry for entry in inputs.dates}
    forecasts = []
    for row in json.loads(payload):
        scores = tuple(
            DrawScore(**{**score, "matches": tuple(score["matches"])}) for score in row["scores"]
        )
        forecasts.append(DateForecast(
            dates[parse_day(row["date"])], row["variant"], row["phase"],
            tuple(row["probabilities"]), tuple(row["ticket"]), tuple(row["uniform_ticket"]),
            row["seed"], row["fit_seconds"], scores,
        ))
    result = BacktestResult(
        inputs, parse_day(manifest["holdout_start"]), manifest["selected"], tuple(forecasts)
    )
    if version >= 2:
        _validate_forecasts(result, config)
    return verified, config, result, manifest
