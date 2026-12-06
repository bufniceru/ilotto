"""Publish and reopen feature comparisons independently of freshness replays."""

import hashlib
import json
import platform
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from ilotto.artifacts import staged_run, write_json
from ilotto.backtest import FAIR_BRIER, FAIR_HITS, TICKET_RANK_WEIGHT, DateForecast, paired_holdout_intervals
from ilotto.comparison import FeatureComparison, replay_metrics
from ilotto.features import HALF_LIFE, comparison_feature_catalog
from ilotto.history import (
    FAIR_PROBABILITY,
    RECONCILIATION_JSON,
    VERIFIED_JSON,
    VERIFIED_YAML,
    VerifiedHistory,
    copy_verified_snapshot,
    load_verified_history,
)

COMPARISON_KIND = "feature_comparison"
COMPARISON_PREFIX = "comparison"
SCHEMA_VERSION = 1
JSON_HISTORY_VERSION = 2


def _digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _period_summary(forecasts: tuple[DateForecast, ...]) -> dict[str, Any]:
    metrics = replay_metrics(forecasts)
    return {**asdict(metrics), "first_date": metrics.first_date.isoformat(), "last_date": metrics.last_date.isoformat()}


def _ranked_summary(result: FeatureComparison) -> list[dict[str, Any]]:
    ranked = []
    for replay in result.ranked:
        intervals = []
        block_dates = None
        if len(replay.holdout) >= 2:
            block_dates = min(result.config.bootstrap_block_dates, len(replay.holdout) // 2)
            config = replace(result.config, bootstrap_block_dates=block_dates)
            intervals = [
                {"metric": name, "difference": difference, "lower": lower, "upper": upper}
                for name, difference, lower, upper in paired_holdout_intervals(replay.holdout, config)
            ]
        ranked.append({
            **asdict(replay.variant),
            "input_size": replay.variant.input_size,
            "development": _period_summary(replay.development),
            "holdout": _period_summary(replay.holdout) if replay.holdout else None,
            "holdout_intervals": intervals,
            "interval_block_dates": block_dates,
        })
    return ranked


def _write_forecasts(path: Path, verified: VerifiedHistory, result: FeatureComparison) -> None:
    draws = verified.history.draws
    with path.open("w", encoding="utf-8") as file:
        file.write("[\n")
        separator = ""
        for replay in result.ranked:
            for forecast in (*replay.development, *replay.holdout):
                row = asdict(forecast)
                row["date"]["day"] = forecast.date.day.isoformat()
                for score in row["scores"]:
                    score["draw_key"] = draws[score["index"]].key
                file.write(separator)
                json.dump(row, file, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                separator = ",\n"
        file.write("\n]\n")


def save_comparison(
    parent: Path, verified: VerifiedHistory, result: FeatureComparison, elapsed: float,
) -> Path:
    """Publish the complete replay and its provenance in a new run directory."""
    ranked = _ranked_summary(result)
    chosen = {feature_id for replay in result.ranked for feature_id in replay.variant.feature_ids}
    encoded_inputs = [
        asdict(feature) for feature in comparison_feature_catalog(result.config.windows)
        if feature.source_id is not None and feature.id in chosen
    ]
    with staged_run(parent, COMPARISON_PREFIX) as (staging, destination):
        snapshot = copy_verified_snapshot(staging, verified)
        bundled = snapshot.name == VERIFIED_JSON
        if bundled:
            history_integrity = {"history_bundle_sha256": _digest(snapshot)}
        else:
            history_integrity = {"reconciliation_sha256": _digest(staging / RECONCILIATION_JSON)}

        forecasts = staging / "forecasts.json"
        _write_forecasts(forecasts, verified, result)
        draws = verified.history.draws
        write_json(staging / "manifest.json", {
            "kind": COMPARISON_KIND,
            "schema_version": JSON_HISTORY_VERSION if bundled else SCHEMA_VERSION,
            "run_id": destination.name,
            "history_sha256": verified.history.sha256,
            "original_sha256": verified.reconciliation["original_sha256"],
            **history_integrity,
            "forecasts_sha256": _digest(forecasts),
            "synthetic": verified.history.synthetic,
            "first_draw": draws[0].day.isoformat(),
            "last_draw": draws[-1].day.isoformat(),
            "draw_count": len(draws),
            "holdout_start": result.holdout_start.isoformat(),
            "date_cutoff": "start of the target date in Europe/Bucharest",
            "metric": result.metric,
            "selected": result.selected.name,
            "ranked": ranked,
            **({"encoded_inputs": encoded_inputs} if encoded_inputs else {}),
            "fair_probability": FAIR_PROBABILITY,
            "fair_brier": FAIR_BRIER,
            "fair_hits": FAIR_HITS,
            "model": "LottoLSTM",
            "training_objective": "Binary cross-entropy plus top-six ranking loss",
            "ticket_rank_weight": TICKET_RANK_WEIGHT,
            "half_life_draws": HALF_LIFE,
            "config": asdict(result.config),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "replay_seconds": elapsed,
        }, pretty=True)
    return destination


def read_comparison_manifest(directory: Path) -> dict[str, Any]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or manifest.get("kind") != COMPARISON_KIND
        or manifest.get("schema_version") not in (SCHEMA_VERSION, JSON_HISTORY_VERSION)
        or manifest.get("run_id") != directory.name
        or not isinstance(manifest.get("ranked"), list)
        or not manifest["ranked"]
    ):
        raise ValueError("Unsupported comparison manifest")
    return manifest


def load_comparison(directory: Path) -> tuple[VerifiedHistory, dict[str, Any]]:
    """Reopen the saved summary after checking its history and forecast fingerprints."""
    manifest = read_comparison_manifest(directory)
    bundled = manifest["schema_version"] == JSON_HISTORY_VERSION
    snapshot = directory / (VERIFIED_JSON if bundled else VERIFIED_YAML)
    artifact = snapshot if bundled else directory / RECONCILIATION_JSON
    fingerprint = "history_bundle_sha256" if bundled else "reconciliation_sha256"
    verified = load_verified_history(snapshot)
    if (
        verified.history.sha256 != manifest.get("history_sha256")
        or _digest(artifact) != manifest.get(fingerprint)
        or _digest(directory / "forecasts.json") != manifest.get("forecasts_sha256")
    ):
        raise ValueError("Saved history, evidence, or forecasts disagree with the comparison fingerprints")
    return verified, manifest
