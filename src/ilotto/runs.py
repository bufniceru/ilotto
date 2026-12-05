"""Persist and reopen a dispersion replay independently of Excel export."""

import hashlib
import json
import math
import platform
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from ilotto.artifacts import staged_run, write_json
from ilotto.backtest import (
    DEVELOPMENT,
    HOLDOUT,
    SCORED,
    BacktestConfig,
    BacktestResult,
    DateForecast,
    DrawScore,
    holdout_boundary,
    prepare_replay,
    score_date,
    top_ticket,
    uniform_ticket,
)
from ilotto.features import DISPERSION_COLUMNS, FEATURE_SETS, OCCURRENCE_COLUMNS
from ilotto.geometry import RADII
from ilotto.history import DRAW_SIZE, NUMBERS, VerifiedHistory, load_verified_history, parse_day

RUN_VERSION = 1
EXPERIMENT = "dispersion"
CUTOFF = "Start of target date in Europe/Bucharest"
REPLAY_HISTORY = "replay_history.json"
FORECASTS = "forecasts.json"
MANIFEST = "manifest.json"


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _snapshot(history: VerifiedHistory) -> dict[str, Any]:
    return {
        "schema_version": RUN_VERSION,
        "synthetic": history.source.synthetic,
        "draws": [
            {
                "date": draw.day.isoformat(), "draw_id": draw.draw_id, "draw_key": draw.key,
                "role": draw.role, "numbers": list(draw.numbers),
                "original_key": row.get("original_key"), "archive_added": row["added"],
            }
            for draw, row in zip(history.draws, history.rows, strict=True)
        ],
    }


def save_run(
    parent: Path, history: VerifiedHistory, result: BacktestResult,
    config: BacktestConfig, elapsed: float,
) -> Path:
    """Publish a complete run with byte-identical copies of the validated inputs."""
    with staged_run(parent, EXPERIMENT) as (staging, destination):
        copies = (
            ("source_history.yaml", history.source.path, history.source.sha256),
            ("verified_history.yaml", history.archive.path, history.archive.sha256),
            ("reconciliation.json", history.evidence_path, history.evidence_sha256),
        )
        hashes = {}
        for name, source, expected_sha256 in copies:
            target = staging / name
            shutil.copyfile(source, target)
            hashes[name] = digest(target)
            if hashes[name] != expected_sha256:
                raise ValueError(f"{name} changed after validation; rerun with a consistent input snapshot")

        write_json(staging / REPLAY_HISTORY, _snapshot(history))
        forecasts = []
        for forecast in result.forecasts:
            row = asdict(forecast)
            row["date"] = forecast.date.day.isoformat()
            forecasts.append(row)
        write_json(staging / FORECASTS, forecasts)
        hashes.update({name: digest(staging / name) for name in (REPLAY_HISTORY, FORECASTS)})
        write_json(staging / MANIFEST, {
            "schema_version": RUN_VERSION,
            "experiment": EXPERIMENT,
            "run_id": destination.name,
            "files_sha256": hashes,
            "source_name": history.source.path.name,
            "source_lf_sha256": history.source.lf_sha256,
            "archive_name": history.archive.path.name,
            "archive_lf_sha256": history.archive.lf_sha256,
            "archive_from": history.reconciliation["from"],
            "archive_through": history.reconciliation["through"],
            "replay_through": history.through.isoformat(),
            "synthetic": history.source.synthetic,
            "first_draw": history.draws[0].day.isoformat(),
            "last_draw": history.draws[-1].day.isoformat(),
            "draw_count": len(history.draws),
            "date_count": len(result.inputs.dates),
            "first_forecast": result.forecasts[0].date.day.isoformat(),
            "holdout_start": result.holdout_start.isoformat(),
            "fit_count": len(result.forecasts),
            "date_cutoff": CUTOFF,
            "features": FEATURE_SETS,
            "feature_columns": [*OCCURRENCE_COLUMNS, *DISPERSION_COLUMNS],
            "radii_and_thresholds": list(RADII),
            "model": "LottoLSTM",
            "config": asdict(config),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "replay_seconds": elapsed,
        }, pretty=True)
    return destination


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_run(directory: Path) -> tuple[VerifiedHistory, BacktestConfig, BacktestResult, dict[str, Any]]:
    """Validate the saved inputs, identities, forecasts, tickets, and scores."""
    manifest = _read_json(directory / MANIFEST)
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != RUN_VERSION
        or manifest.get("experiment") != EXPERIMENT
        or manifest.get("features") != FEATURE_SETS
        or manifest.get("feature_columns") != [*OCCURRENCE_COLUMNS, *DISPERSION_COLUMNS]
        or manifest.get("radii_and_thresholds") != list(RADII)
    ):
        raise ValueError("Unsupported dispersion replay schema")
    file_names = (
        "source_history.yaml", "verified_history.yaml", "reconciliation.json", REPLAY_HISTORY, FORECASTS,
    )
    hashes = manifest.get("files_sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(file_names):
        raise ValueError("Saved replay fingerprints are incomplete")
    for name in file_names:
        if digest(directory / name) != hashes[name]:
            raise ValueError(f"{name} disagrees with the saved replay fingerprint")
    history = load_verified_history(
        directory / "source_history.yaml", directory / "verified_history.yaml",
        parse_day(manifest.get("replay_through")),
    )
    if _read_json(directory / REPLAY_HISTORY) != _snapshot(history):
        raise ValueError("Saved replay draws disagree with the reconciliation")
    settings = manifest.get("config")
    if not isinstance(settings, dict) or set(settings) != set(asdict(BacktestConfig())):
        raise ValueError("Invalid saved replay configuration")
    config = BacktestConfig(**settings)
    inputs = prepare_replay(history.draws, config)
    eligible = [target for target in inputs.dates if target.status(config) == SCORED]
    holdout_start = holdout_boundary(inputs, config)
    expected = [(target, variant) for target in eligible for variant in FEATURE_SETS]
    if (
        not eligible or not eligible[0].day < holdout_start <= eligible[-1].day
        or manifest.get("holdout_start") != holdout_start.isoformat()
        or manifest.get("first_forecast") != eligible[0].day.isoformat()
        or manifest.get("draw_count") != len(history.draws)
        or manifest.get("date_count") != len(inputs.dates)
        or manifest.get("fit_count") != len(expected)
        or manifest.get("synthetic") is not history.source.synthetic
    ):
        raise ValueError("Saved replay boundaries disagree with the validated draws")

    saved = _read_json(directory / FORECASTS)
    if not isinstance(saved, list) or len(saved) != len(expected):
        raise ValueError("Saved forecast count disagrees with the eligible cutoffs")
    forecasts = []
    for row, (target, variant) in zip(saved, expected, strict=True):
        phase = DEVELOPMENT if target.day < holdout_start else HOLDOUT
        context = f"{target.day} {variant}"
        if (
            not isinstance(row, dict) or row.get("variant") != variant
            or row.get("date") != target.day.isoformat() or row.get("phase") != phase
            or row.get("seed") != config.seed + target.day.toordinal()
        ):
            raise ValueError(f"Saved forecast identity disagrees at {context}")
        values = row.get("probabilities")
        if (
            not isinstance(values, list) or len(values) != NUMBERS
            or any(type(value) not in (float, int) or not 0 < value < 1 for value in values)
            or not math.isclose(sum(values), DRAW_SIZE, rel_tol=0, abs_tol=1e-10)
        ):
            raise ValueError(f"Invalid saved marginal estimates at {context}")
        probabilities = tuple(values)
        ticket = top_ticket(probabilities)
        uniform, uniform_seed = uniform_ticket(config.seed, target.day)
        seconds = row.get("fit_seconds")
        if (
            row.get("ticket") != list(ticket) or row.get("uniform_ticket") != list(uniform)
            or row.get("uniform_seed") != uniform_seed
            or type(seconds) not in (float, int) or not 0 <= seconds < math.inf
        ):
            raise ValueError(f"Invalid saved ticket, seed, or timing at {context}")
        scores = score_date(history.draws, target, probabilities, ticket, uniform)
        _validate_scores(row.get("scores"), scores, context)
        forecasts.append(DateForecast(
            target, variant, phase, probabilities, ticket, uniform, row["seed"], uniform_seed, seconds, scores,
        ))
    return history, config, BacktestResult(inputs, holdout_start, tuple(forecasts)), manifest


def _validate_scores(saved: object, scores: tuple[DrawScore, ...], context: str) -> None:
    if not isinstance(saved, list) or len(saved) != len(scores):
        raise ValueError(f"Invalid saved scores at {context}")
    for row, score in zip(saved, scores, strict=True):
        if (
            not isinstance(row, dict) or row.get("index") != score.index
            or row.get("matches") != list(score.matches) or row.get("uniform_hits") != score.uniform_hits
        ):
            raise ValueError(f"Saved ticket scores disagree at {context}")
        for name, expected in (("brier", score.brier), ("log_loss", score.log_loss)):
            value = row.get(name)
            if type(value) not in (float, int) or not math.isclose(value, expected, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Saved {name} disagrees at {context}")
