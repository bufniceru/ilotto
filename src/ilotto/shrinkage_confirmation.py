"""Score the fixed selection on the first complete, fresh verification period."""

import math
from collections.abc import Callable
from dataclasses import asdict
from datetime import date
from itertools import groupby
from pathlib import Path
from time import perf_counter

import torch

from ilotto.artifacts import staged_run, write_json
from ilotto.backtest import FAIR_BRIER, FAIR_HITS, BacktestConfig, ReplayDate, run_backtest
from ilotto.features import FEATURE_SETS
from ilotto.history import FAIR_PROBABILITY, NUMBERS, Draw, VerifiedHistory, load_verified_history
from ilotto.joint_replay import FAIR
from ilotto.markov_runs import REQUIRED_CONTROLS, DateForecast, _score, _uniform_ticket
from ilotto.overlap import (
    FAIR_TICKET_COUNT, RESET_PROBABILITY, THETA_GRID, THETA_PRIOR,
    OverlapTicketForecast, replay_overlap,
)
from ilotto.shrinkage import WeightFit
from ilotto.shrinkage_replay import (
    FRESH_DRAW_COUNT, RANKINGS, BlendFit, blend_name, evaluation_report,
    number_scores, predict_variants,
)
from ilotto.shrinkage_runs import digest, read_json, serialize_forecasts


def fresh_window(
    draws: tuple[Draw, ...], freeze_date: date, required_draws: int,
) -> tuple[int, tuple[date, date] | None]:
    """Include the whole draw date that crosses the registered sample size."""
    if required_draws < 1:
        raise ValueError("A fresh-data sample must contain at least one draw")
    days = [(day, sum(1 for _ in group)) for day, group in groupby(draws, key=lambda row: row.day)
            if day > freeze_date]
    available = sum(count for _, count in days)
    if available < required_draws:
        return available, None
    total = 0
    for day, count in days:
        total += count
        if total >= required_draws:
            return available, (days[0][0], day)
    raise AssertionError("The fixed fresh sample has no terminal date")


def _validate_prefix(frozen: VerifiedHistory, extended: VerifiedHistory) -> None:
    original = frozen.history.draws
    if (
        frozen.history.synthetic or extended.history.synthetic
        or extended.history.draws[:len(original)] != original
    ):
        raise ValueError("Extended history must preserve every draw in the verified frozen prefix")


def _read_lock(selection_path: Path) -> tuple[dict, VerifiedHistory]:
    root = selection_path.resolve().parent
    manifest = read_json(root / "manifest.json")
    hashes = manifest["files_sha256"]
    for path in (selection_path, root / "verified_history.yaml", root / "reconciliation.json"):
        if hashes.get(path.name) != digest(path):
            raise ValueError(f"{path.name}: artifact fingerprint disagrees with the frozen run")
    package = Path(__file__).resolve().parent
    source_prefix = "replay_source/src/ilotto/"
    for name, value in hashes.items():
        if name.startswith(source_prefix) and name.endswith(".py"):
            if digest(package / name.removeprefix(source_prefix)) != value:
                raise ValueError("Execute confirmation with the archived replay source")
    selection = read_json(selection_path)
    history = load_verified_history(root / "verified_history.yaml")
    if (
        selection["schema_version"] != 1
        or selection["history_sha256"] != history.history.sha256
        or selection["required_fresh_draws"] != FRESH_DRAW_COUNT
        or tuple(selection["required_controls"]) != REQUIRED_CONTROLS
        or tuple(selection["theta_grid"]) != THETA_GRID
        or tuple(selection["theta_prior"]) != THETA_PRIOR
        or selection["reset_probability"] != RESET_PROBABILITY
        or selection["cutoff_timezone"] != "Europe/Bucharest"
        or selection["config"] != manifest["config"]
        or manifest["torch"] != torch.__version__
        or date.fromisoformat(selection["freeze_date"]) < history.history.draws[-1].day
    ):
        raise ValueError("The selection differs from the frozen experiment settings")
    return selection, history


def evaluate_fresh_period(
    history: VerifiedHistory, period: tuple[date, date], config: BacktestConfig, fit: BlendFit,
    baseline_scales: dict[str, float], *, workers: int = 1,
    progress: Callable[[str], None] | None = None,
) -> tuple[dict, tuple[DateForecast, ...], tuple[ReplayDate, ...]]:
    """Run the same chronological refits with the frozen ranking and blend."""
    if fit.ranking not in RANKINGS or not 0 < fit.occurrence_weight.weight <= 1:
        raise ValueError("Confirmation needs a selected ranking and positive blend weight")
    if baseline_scales.keys() != FEATURE_SETS.keys():
        raise ValueError("Confirmation needs every frozen branch scale")
    replay = run_backtest(history, config, period=period, workers=workers, progress=progress)
    branch = {
        (forecast.date.day, forecast.base_seed, forecast.variant): forecast.probabilities
        for forecast in replay.forecasts
    }
    draws = history.history.draws
    overlap = replay_overlap(draws)
    candidate = predict_variants(draws, replay.targets, config, branch, overlap, {fit.ranking: fit})
    controls = []
    fair = OverlapTicketForecast.from_scores((0.0,) * NUMBERS)
    for target in replay.targets:
        for seed in config.seeds:
            uniform = _uniform_ticket(seed, target)
            for name in FEATURE_SETS:
                calibrated = number_scores(branch[target.day, seed, name], baseline_scales[name])
                forecast = OverlapTicketForecast.from_scores(calibrated)
                controls.append(_score(forecast, draws, target, seed, name, uniform))
            controls.append(_score(fair, draws, target, seed, FAIR, uniform, chosen_ticket=uniform))
    forecasts = tuple((*controls, *candidate))
    report = evaluation_report(
        forecasts, replay.targets, config, (blend_name(fit.ranking),), REQUIRED_CONTROLS,
    )
    return report, forecasts, replay.targets


def run_confirmation(
    extended: VerifiedHistory, selection_path: Path, output: Path, *, workers: int = 1,
    progress: Callable[[str], None] | None = None,
) -> dict:
    selection, prefix = _read_lock(selection_path)
    _validate_prefix(prefix, extended)
    available, period = fresh_window(
        extended.history.draws, date.fromisoformat(selection["freeze_date"]), FRESH_DRAW_COUNT,
    )
    progress_report = {
        "available_fresh_draws": available, "required_fresh_draws": FRESH_DRAW_COUNT,
    }
    if selection["status"] == "no_hybrid_qualified":
        return {**progress_report, "status": "no_hybrid_qualified"}
    if selection["status"] != "awaiting_fresh_draws":
        raise ValueError("The frozen run has an unknown selection status")
    if period is None:
        return {**progress_report, "status": "awaiting_fresh_draws"}

    raw_config = selection["config"]
    config = BacktestConfig(**{
        **raw_config, "seeds": tuple(raw_config["seeds"]), "windows": tuple(raw_config["windows"]),
    })
    data = selection["fit"]
    fit = BlendFit(
        data["ranking"], data["logit_scale"], WeightFit(**data["occurrence_weight"]),
        tuple(tuple(pair) for pair in data["scale_log_losses"]),
    )
    if fit.ranking != selection["selected_ranking"]:
        raise ValueError("Candidate ranking disagrees with the frozen selection")
    started = perf_counter()
    report, forecasts, _ = evaluate_fresh_period(
        extended, period, config, fit, selection["baseline_logit_scales"],
        workers=workers, progress=progress,
    )
    pairs = report["paired"][blend_name(fit.ranking)]
    required = {pair["control"]: pair["passed"] for pair in pairs if pair["required"]}
    accepted = required.keys() == set(REQUIRED_CONTROLS) and all(required.values())
    with staged_run(output, "affinity-shrinkage-confirmation") as (staging, destination):
        snapshot = staging / "verified_history.yaml"
        snapshot.write_bytes(extended.history.path.read_bytes())
        write_json(staging / "reconciliation.json", extended.reconciliation, pretty=True)
        if load_verified_history(snapshot).history.sha256 != extended.history.sha256:
            raise ValueError("Published extended snapshot differs from the evaluated input")
        write_json(staging / "forecasts.json", serialize_forecasts(forecasts))
        write_json(staging / "report.json", {
            "schema_version": 1, "run_id": destination.name,
            "adoption_gate_passed": accepted, "evaluation": report,
            "fair_reference": {"expected_hits": FAIR_HITS, "joint_log_loss": math.log(FAIR_TICKET_COUNT),
                               "per_number_probability": FAIR_PROBABILITY, "brier": FAIR_BRIER},
        }, pretty=True)
        write_json(staging / "manifest.json", {
            "schema_version": 1, "run_id": destination.name, "config": asdict(config),
            "selection_sha256": digest(selection_path),
            "frozen_history_sha256": prefix.history.sha256,
            "history_sha256": extended.history.sha256,
            "original_sha256": extended.reconciliation["original_sha256"],
            "archive": extended.reconciliation["archive"],
            "freeze_date": selection["freeze_date"],
            "cutoff_timezone": selection["cutoff_timezone"],
            "evaluation_period": [day.isoformat() for day in period],
            "required_fresh_draws": FRESH_DRAW_COUNT, "evaluated_draws": report["draws"],
            "files_sha256": {file.name: digest(file) for file in sorted(staging.iterdir())},
            "device": "cpu", "torch": torch.__version__, "seconds": perf_counter() - started,
        }, pretty=True)
    return {**progress_report, "status": "evaluated", "run": str(destination),
            "adoption_gate_passed": accepted}
