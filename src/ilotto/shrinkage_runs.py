"""Verify earlier runs, compare both blends, and publish the frozen selection."""

import hashlib
import json
import math
import platform
import shutil
from dataclasses import asdict
from datetime import date
from pathlib import Path
from time import perf_counter

import torch

from ilotto.artifacts import staged_run, write_json
from ilotto.backtest import FAIR_BRIER, FAIR_HITS, BacktestConfig, prepare_replay, replay_periods
from ilotto.history import FAIR_PROBABILITY, VerifiedHistory, load_verified_history
from ilotto.joint_runs import SOURCE_REVISIONS, _read_replay
from ilotto.markov_runs import (
    FREQUENCY, MARKOV, REGIME, REQUIRED_CONTROLS, DateForecast, _fit_new_forecasts, _load_joint_controls,
)
from ilotto.overlap import (
    FAIR_TICKET_COUNT, RESET_PROBABILITY, THETA_GRID, THETA_PRIOR, replay_overlap,
)
from ilotto.shrinkage_replay import (
    FRESH_DRAW_COUNT, RANKINGS, blend_name, development_comparison, evaluation_report,
    predict_variants,
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def serialize_forecasts(forecasts: tuple[DateForecast, ...]) -> list[dict]:
    records = []
    for forecast in forecasts:
        row = asdict(forecast)
        row["target"]["day"] = forecast.target.day.isoformat()
        records.append(row)
    return records


def _reproduce_prior(
    prior: Path, verified: VerifiedHistory, config: BacktestConfig,
    forecasts: tuple[DateForecast, ...], branch_source: dict, joint_source: dict,
) -> dict:
    manifest = read_json(prior / "manifest.json")
    if (
        manifest.get("history_sha256") != verified.history.sha256
        or manifest.get("config") != json.loads(json.dumps(asdict(config)))
        or manifest.get("branch_replay") != branch_source
        or manifest.get("prior_joint_replay") != joint_source
        or any(digest(prior / file) != manifest["files_sha256"][file]
               for file in ("forecasts.json", "report.json", "overlap_states.json"))
    ):
        raise ValueError("The archived Markov replay differs from the verified inputs")
    saved = read_json(prior / "forecasts.json")
    new = json.loads(json.dumps(serialize_forecasts(forecasts)))
    if new != saved:
        raise ValueError("The archived Markov replay did not reproduce exactly")
    frame = {(f.target.day, f.base_seed, f.variant): f for f in forecasts}
    old_state = {row["day"]: row for row in read_json(prior / "overlap_states.json")}
    model_hits = {name: sum(score.hits for row in forecasts if row.variant == name
                            for score in row.scores) for name in (FREQUENCY, MARKOV, REGIME)}
    observations = sum(len(row.scores) for row in forecasts if row.variant == REGIME)
    stable = 0
    eligible_forecasts = 0
    positive_frequency_hits = 0
    for row in forecasts:
        if row.variant != REGIME:
            continue
        previous_hybrid = frame[row.target.day, row.base_seed, MARKOV]
        if old_state[row.target.day.isoformat()]["reference"] is None:
            positive_frequency_hits += sum(score.hits for score in row.scores)
            continue
        eligible_forecasts += 1
        limit = set(sorted(range(len(row.probabilities)), key=lambda index: (
            -row.probabilities[index], -previous_hybrid.probabilities[index], index,
        ))[:6])
        endpoint = {number - 1 for number in previous_hybrid.ticket}
        stable += limit == endpoint
        positive_frequency_hits += sum(score.hits for score in previous_hybrid.scores)
    return {
        "run_id": manifest["run_id"],
        "manifest_sha256": digest(prior / "manifest.json"),
        "forecasts_sha256": manifest["files_sha256"]["forecasts.json"],
        "exact_forecast_match": True,
        "observations_per_model": observations,
        "model_total_hits": model_hits,
        "previous_hit_gain_over_frequency": (model_hits[MARKOV] - model_hits[FREQUENCY]) / observations,
        "eligible_date_seed_forecasts": eligible_forecasts,
        "invariant_positive_frequency_tickets": stable,
        "positive_frequency_total_hits_with_shared_fallback": (
            positive_frequency_hits if stable == eligible_forecasts else None
        ),
    }


def _archive_source(staging: Path) -> None:
    package = Path(__file__).resolve().parent
    source_root = package.parent.parent
    bundle = staging / "replay_source"
    shutil.copytree(package, bundle / "src/ilotto", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(source_root / "tests", bundle / "tests", ignore=shutil.ignore_patterns("__pycache__"))
    for file in ("pyproject.toml", "uv.lock", ".python-version"):
        shutil.copyfile(source_root / file, bundle / file)


def run_shrinkage_experiment(
    verified: VerifiedHistory, output: Path, calibration_cache: Path,
    branch_run: Path, joint_run: Path, markov_run: Path, study: Path, freeze_date: date,
    config: BacktestConfig = BacktestConfig(),
) -> Path:
    started = perf_counter()
    draws = verified.history.draws
    if verified.history.synthetic or freeze_date < draws[-1].day:
        raise ValueError("A fresh-data lock needs a real history and a freeze date after its final cutoff")
    development_period, diagnostic_period = replay_periods(draws, config)
    dates = prepare_replay(draws, config).dates
    development = tuple(target for target in dates
                        if development_period[0] <= target.day <= development_period[1])
    diagnostic = tuple(target for target in dates
                       if diagnostic_period[0] <= target.day <= diagnostic_period[1])
    branch_dev, dev_source = _read_replay(
        calibration_cache, verified, config, development, calibration_cache=True,
    )
    overlap = replay_overlap(draws)
    development_results, validation, fits, selected = development_comparison(
        draws, development, config, branch_dev, overlap,
    )

    calibration = read_json(joint_run / "calibration.json")
    scales = calibration["logit_scales"]
    if any(not math.isclose(fit.logit_scale, scales[name], rel_tol=0, abs_tol=0)
           for name, fit in fits.items()):
        raise ValueError("Refitted development logit scales disagree with the archived calibration")
    selection = {
        "schema_version": 1,
        "status": "awaiting_fresh_draws" if selected else "no_hybrid_qualified",
        "selected_ranking": selected,
        "research_choice": blend_name(selected) if selected else REGIME,
        "fit": asdict(fits[selected]) if selected else None,
        "standalone": REGIME,
        "freeze_date": freeze_date.isoformat(),
        "cutoff_timezone": "Europe/Bucharest",
        "required_fresh_draws": FRESH_DRAW_COUNT,
        "required_controls": REQUIRED_CONTROLS,
        "history_sha256": verified.history.sha256,
        "baseline_logit_scales": scales,
        "theta_grid": THETA_GRID,
        "theta_prior": THETA_PRIOR,
        "reset_probability": RESET_PROBABILITY,
        "config": asdict(config),
    }

    with staged_run(output, "affinity-shrinkage") as (staging, destination):
        # Publish only a complete run, but write the lock before diagnostic scoring.
        write_json(staging / "selection.json", selection, pretty=True)
        branch, branch_source = _read_replay(branch_run, verified, config, diagnostic, calibration_cache=False)
        archived, joint_source = _load_joint_controls(joint_run, branch_run, verified, config, diagnostic)
        prior_forecasts = _fit_new_forecasts(
            draws, diagnostic, config, archived, branch, replay_overlap(draws, reset_probability=0), overlap,
        )
        reproduction = _reproduce_prior(
            markov_run, verified, config, prior_forecasts, branch_source, joint_source,
        )
        compared = predict_variants(draws, diagnostic, config, branch, overlap, fits)
        control = {(f.target.day, f.base_seed): f for f in prior_forecasts if f.variant == REGIME}
        if any(f != control[f.target.day, f.base_seed] for f in compared if f.variant == REGIME):
            raise ValueError("The standalone overlap baseline did not reproduce in the blend replay")
        forecasts = tuple((*prior_forecasts, *(f for f in compared if f.variant != REGIME)))
        measured = evaluation_report(
            forecasts, diagnostic, config, tuple(blend_name(name) for name in RANKINGS),
            REQUIRED_CONTROLS,
        )
        report = {
            "schema_version": 1,
            "run_id": destination.name,
            "development": development_results,
            "retrospective": measured,
            "reproduction": reproduction,
            "selection": selection,
            "fair_reference": {
                "expected_hits": FAIR_HITS,
                "joint_log_loss": math.log(FAIR_TICKET_COUNT),
                "per_number_probability": FAIR_PROBABILITY,
                "brier": FAIR_BRIER,
            },
        }
        snapshot = staging / "verified_history.yaml"
        snapshot.write_bytes(verified.history.path.read_bytes())
        write_json(staging / "reconciliation.json", verified.reconciliation, pretty=True)
        if load_verified_history(snapshot).history.sha256 != verified.history.sha256:
            raise ValueError("The frozen archive differs from the evaluated input")
        write_json(staging / "report.json", report, pretty=True)
        write_json(staging / "development_forecasts.json", serialize_forecasts(validation))
        write_json(staging / "diagnostic_forecasts.json", serialize_forecasts(forecasts))
        copied_calibration = staging / "calibration_replay"
        copied_calibration.mkdir()
        for file in ("manifest.json", "forecasts.json"):
            shutil.copyfile(calibration_cache / file, copied_calibration / file)
        _archive_source(staging)
        write_json(staging / "manifest.json", {
            "schema_version": 1,
            "run_id": destination.name,
            "source_revisions": SOURCE_REVISIONS,
            "history_sha256": verified.history.sha256,
            "study_file": study.name,
            "study_sha256": digest(study),
            "input_replays": {"development": dev_source, "branch": branch_source,
                              "joint": joint_source, "markov": reproduction},
            "prepared_periods": {"development": [day.isoformat() for day in development_period],
                                 "diagnostic": [day.isoformat() for day in diagnostic_period]},
            "date_cutoff": "Start of target date in Europe/Bucharest, exclusive",
            "files_sha256": {file.relative_to(staging).as_posix(): digest(file)
                             for file in sorted(staging.rglob("*")) if file.is_file()},
            "config": asdict(config),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "seconds": perf_counter() - started,
        }, pretty=True)
    return destination
