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
    BacktestConfig,
    BacktestResult,
    DateForecast,
    DrawScore,
    prepare_replay,
)
from ilotto.features import FEATURE_SETS, HALF_LIFE
from ilotto.history import VerifiedHistory, load_verified_history, parse_day

RUN_VERSION = 1


def save_run(
    parent: Path, verified: VerifiedHistory, result: BacktestResult,
    config: BacktestConfig, elapsed: float,
) -> Path:
    with staged_run(parent, "freshness") as (staging, destination):
        snapshot = staging / "verified_history.yaml"
        snapshot.write_bytes(verified.history.path.read_bytes())
        write_json(staging / "reconciliation.json", verified.reconciliation, pretty=True)
        load_verified_history(snapshot)

        forecasts = []
        for forecast in result.forecasts:
            row = asdict(forecast)
            row["date"] = forecast.date.day.isoformat()
            forecasts.append(row)
        results_file = staging / "forecasts.json"
        write_json(results_file, forecasts)
        write_json(staging / "manifest.json", {
            "schema_version": RUN_VERSION,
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
            "features": FEATURE_SETS,
            "half_life_draws": HALF_LIFE,
            "model": "LottoLSTM",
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
    if manifest.get("schema_version") != RUN_VERSION or manifest.get("features") != FEATURE_SETS:
        raise ValueError("Unsupported replay artifact schema")
    verified = load_verified_history(directory / "verified_history.yaml")
    payload = (directory / "forecasts.json").read_bytes()
    if (
        verified.history.sha256 != manifest["history_sha256"]
        or hashlib.sha256(payload).hexdigest() != manifest["forecasts_sha256"]
    ):
        raise ValueError("Saved history or forecasts disagree with the run fingerprint")
    settings = {**manifest["config"], "windows": tuple(manifest["config"]["windows"])}
    config = BacktestConfig(**settings)
    inputs = prepare_replay(verified.history.draws, config)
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
    return verified, config, result, manifest
