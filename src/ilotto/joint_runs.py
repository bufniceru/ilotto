"""Reproduce the joint-ticket experiment from verified history and branch fits."""

import hashlib
import json
import math
import platform
from collections.abc import Callable
from dataclasses import asdict
from datetime import date
from pathlib import Path
from time import perf_counter

import torch

from ilotto.artifacts import staged_run, write_json
from ilotto.backtest import (
    FAIR_BRIER, FAIR_HITS, BacktestConfig, ReplayDate, prepare_replay, replay_periods, run_backtest,
)
from ilotto.features import FEATURE_SETS
from ilotto.history import FAIR_PROBABILITY, VerifiedHistory, load_verified_history
from ilotto.joint import FAIR_CLASS_COUNTS, FAIR_TICKET_COUNT, SHORT_GAP, SPAN_BANDS
from ilotto.joint_evaluation import BOOTSTRAP_SEED_OFFSET, EvaluatedReplay, evaluate
from ilotto.joint_replay import (
    GATE_CONTROLS, INTERACTION_RIDGE, SHAPE_PRIOR_STRENGTH, calibrate, prepare_joint_batch,
    score_replay,
)

SOURCE_REVISIONS = {
    "affinity_implementation": "897f293b705e3739b5a3f0b8ff4ae4c381021c10",
    "freshness_implementation": "d156443870e79649817f96baa3be3556701b0d0e",
    "proximity_implementation": "601db932bb02a2d5c6ef5c211a60c60bb9b8930f",
}
BASE_SOURCES = (
    "backtest.py", "features.py", "freshness.py", "dispersion.py",
    "geometry.py", "history.py", "models/lstm.py",
)
PRIOR_REPLAY_VARIANTS = {**FEATURE_SETS, "Affinity": 378}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_replay(
    directory: Path, verified: VerifiedHistory, config: BacktestConfig,
    targets: tuple[ReplayDate, ...], *, calibration_cache: bool,
) -> tuple[dict[tuple[date, int, str], tuple[float, ...]], dict]:
    manifest_bytes = (directory / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    forecast_bytes = (directory / "forecasts.json").read_bytes()
    forecast_sha = _sha256(forecast_bytes)
    expected_period = [targets[0].day.isoformat(), targets[-1].day.isoformat()]
    recorded_period = manifest.get("period") if calibration_cache else [
        manifest.get("holdout_start"), manifest.get("holdout_end"),
    ]
    expected_variants = FEATURE_SETS if calibration_cache else PRIOR_REPLAY_VARIANTS
    expected_config = json.loads(json.dumps(asdict(config)))
    source = Path(__file__).resolve().parent
    expected_hashes = {name: _sha256((source / name).read_bytes()) for name in BASE_SOURCES}
    if not calibration_cache:
        # The previous replay used the same six input blocks and optimizer. Its
        # code also contained the first affinity model and selected one date block.
        expected_hashes.update({
            "backtest.py": "620e93ae1f49f5360da82d191e5742d198041624752cdcb9fc3bc9a51e03818a",
            "features.py": "c31132d787f2e58457a685c08f88cf0ec5a4bfdaf8fdb3455d0293d1703cb17b",
        })
    if (
        manifest.get("schema_version") != 1
        or manifest.get("history_sha256") != verified.history.sha256
        or recorded_period != expected_period
        or manifest.get("config") != expected_config
        or manifest.get("features") != expected_variants
        or manifest.get("torch") != torch.__version__
        or manifest.get("files_sha256", {}).get("forecasts.json") != forecast_sha
        or any(manifest.get("source_files_sha256", {}).get(name) != digest
               for name, digest in expected_hashes.items())
        or (not calibration_cache and manifest.get("source_revisions") != SOURCE_REVISIONS)
    ):
        raise ValueError(f"{directory.name}: replay settings, provenance, or checksum disagree")

    targets_by_day = {target.day.isoformat(): target for target in targets}
    rows = json.loads(forecast_bytes)
    count = len(targets) * len(config.seeds) * len(expected_variants)
    if not isinstance(rows, list) or len(rows) != count or manifest.get("fit_count") != count:
        raise ValueError(f"{directory.name}: unexpected number of saved forecasts")
    keys = set()
    forecasts = {}
    for row in rows:
        day = row["date"]["day"]
        target = targets_by_day.get(day)
        name, seed = row["variant"], row["base_seed"]
        key = (day, seed, name)
        if target is None or seed not in config.seeds or name not in expected_variants or key in keys:
            raise ValueError(f"{directory.name}: invalid or duplicate date, seed, or model")
        target_fields = {**asdict(target), "day": day}
        if row["date"] != target_fields or row["seed"] != seed + target.day.toordinal():
            raise ValueError(f"{directory.name}: cutoff, training prefix, or fit seed disagrees")
        keys.add(key)
        if name in FEATURE_SETS:
            forecasts[target.day, seed, name] = tuple(row["probabilities"])
    return forecasts, {
        "run_id": manifest["run_id"],
        "manifest_sha256": _sha256(manifest_bytes),
        "forecasts_sha256": forecast_sha,
        "branch_forecasts_used": len(forecasts),
    }


def _branch_probabilities(
    verified: VerifiedHistory, config: BacktestConfig, targets: tuple[ReplayDate, ...],
    cache: Path | None, *, calibration_cache: bool, workers: int,
    progress: Callable[[str], None] | None,
) -> tuple[dict[tuple[date, int, str], tuple[float, ...]], dict]:
    if cache is not None:
        return _read_replay(cache, verified, config, targets, calibration_cache=calibration_cache)
    replay = run_backtest(
        verified, config, period=(targets[0].day, targets[-1].day), workers=workers, progress=progress,
    )
    if replay.targets != targets:
        raise ValueError("Branch fits produced different date groups from the planned replay")
    probabilities = {
        (forecast.date.day, forecast.base_seed, forecast.variant): forecast.probabilities
        for forecast in replay.forecasts
    }
    return probabilities, {"branch_forecasts_used": len(probabilities), "fitted_for_run": True}


def _report(
    evaluated: EvaluatedReplay, targets: tuple[ReplayDate, ...], synthetic: bool, run_id: str,
) -> dict:
    return {
        "schema_version": 1,
        "run_id": run_id,
        "synthetic": synthetic,
        "evaluation": "Locked retrospective replay",
        "holdout_start": targets[0].day.isoformat(),
        "holdout_end": targets[-1].day.isoformat(),
        "holdout_dates": len(targets),
        "holdout_draws": sum(target.stop - target.start for target in targets),
        "adoption_gate_passed": evaluated.accepted,
        "gate_rule": "Positive observed gain and lower paired 95% bound on both scores for every required control",
        "fair_reference": {
            "ticket_count": FAIR_TICKET_COUNT,
            "joint_log_loss": math.log(FAIR_TICKET_COUNT),
            "expected_hits": FAIR_HITS,
            "per_number_probability": FAIR_PROBABILITY,
            "brier": FAIR_BRIER,
        },
        "models": {name: asdict(metrics) for name, metrics in evaluated.models.items()},
        "per_seed": {
            seed: {name: asdict(metrics) for name, metrics in values.items()}
            for seed, values in evaluated.per_seed.items()
        },
        "paired": [{**asdict(pair), "passed": pair.passed} for pair in evaluated.paired],
    }


def run_experiment(
    verified: VerifiedHistory,
    output: Path,
    config: BacktestConfig = BacktestConfig(),
    *,
    calibration_cache: Path | None = None,
    branch_run: Path | None = None,
    workers: int = 1,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Run the chronology, calibration, frozen scoring, and atomic publication."""
    started = perf_counter()
    draws = verified.history.draws
    calibrate_period, evaluation_period = replay_periods(draws, config)
    dates = prepare_replay(draws, config).dates
    calibration_targets = tuple(t for t in dates if calibrate_period[0] <= t.day <= calibrate_period[1])
    evaluation_targets = tuple(t for t in dates if evaluation_period[0] <= t.day <= evaluation_period[1])
    if any(t.window_start is None or t.train_count < config.min_train_targets
           for t in (*calibration_targets, *evaluation_targets)):
        raise ValueError("Calibration and evaluation dates require complete prior training history")
    with staged_run(output, "joint-affinity") as (staging, destination):
        branches, calibration_source = _branch_probabilities(
            verified, config, calibration_targets, calibration_cache, calibration_cache=True,
            workers=workers, progress=progress,
        )
        earlier = prepare_joint_batch(draws, calibration_targets, config.seeds, branches)
        frozen = calibrate(earlier)
        write_json(staging / "calibration.json", asdict(frozen), pretty=True)
        if progress:
            progress(f"Frozen calibration through {calibrate_period[1]} on {len(calibration_targets)} dates")
        branches, replay_source = _branch_probabilities(
            verified, config, evaluation_targets, branch_run, calibration_cache=False,
            workers=workers, progress=progress,
        )
        later = prepare_joint_batch(draws, evaluation_targets, config.seeds, branches)
        evaluated = evaluate(later, score_replay(later, frozen), config)

        snapshot = staging / "verified_history.yaml"
        snapshot.write_bytes(verified.history.path.read_bytes())
        write_json(staging / "reconciliation.json", verified.reconciliation, pretty=True)
        if load_verified_history(snapshot).history.sha256 != verified.history.sha256:
            raise ValueError("Saved history does not match the snapshot used for fitting")

        payload = []
        for forecast in evaluated.forecasts:
            row = asdict(forecast)
            row["target"]["day"] = forecast.target.day.isoformat()
            payload.append(row)
        write_json(staging / "forecasts.json", payload)
        write_json(
            staging / "report.json",
            _report(evaluated, evaluation_targets, verified.history.synthetic, destination.name),
            pretty=True,
        )
        source = Path(__file__).resolve().parent
        write_json(staging / "manifest.json", {
            "schema_version": 1,
            "run_id": destination.name,
            "experiment": "Joint ticket affinity",
            "source_revisions": SOURCE_REVISIONS,
            "experiment_package": str(source),
            "source_files_sha256": {
                path.relative_to(source).as_posix(): _sha256(path.read_bytes())
                for path in sorted(source.rglob("*.py"))
            },
            "history_sha256": verified.history.sha256,
            "original_sha256": verified.reconciliation["original_sha256"],
            "archive": verified.reconciliation["archive"],
            "files_sha256": {file.name: _sha256(file.read_bytes()) for file in sorted(staging.iterdir())},
            "synthetic": verified.history.synthetic,
            "draw_count": len(draws),
            "date_cutoff": "Start of target date in Europe/Bucharest, exclusive",
            "calibration_period": [day.isoformat() for day in calibrate_period],
            "calibration_draws": sum(t.stop - t.start for t in calibration_targets),
            "evaluation_period": [day.isoformat() for day in evaluation_period],
            "calibration_replay": calibration_source,
            "evaluation_replay": replay_source,
            "features": FEATURE_SETS,
            "controls_required": GATE_CONTROLS,
            "shape_prior_strength": SHAPE_PRIOR_STRENGTH,
            "shape_span_bands": SPAN_BANDS,
            "shape_short_gap": SHORT_GAP,
            "fair_class_counts": FAIR_CLASS_COUNTS,
            "interaction_ridge": INTERACTION_RIDGE,
            "bootstrap_seed": config.seeds[0] + BOOTSTRAP_SEED_OFFSET,
            "config": asdict(config),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "seconds": perf_counter() - started,
        }, pretty=True)
    return destination
