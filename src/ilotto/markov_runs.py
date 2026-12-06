"""Replay the frozen Markov–Bayes hybrid against the earlier forecasts."""

import hashlib
import json
import math
import platform
import random
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from statistics import fmean
from time import perf_counter

import torch

from ilotto.artifacts import staged_run, write_json
from ilotto.backtest import FAIR_BRIER, FAIR_HITS, BacktestConfig, ReplayDate, prepare_replay, replay_periods
from ilotto.features import FEATURE_SETS
from ilotto.history import DRAW_SIZE, FAIR_PROBABILITY, NUMBERS, Draw, VerifiedHistory, load_verified_history
from ilotto.joint import top_ticket
from ilotto.joint_evaluation import BOOTSTRAP_SEED_OFFSET, paired_comparisons
from ilotto.joint_replay import AFFINITY as PRIOR_AFFINITY, DISPERSION_ONLY, FAIR
from ilotto.joint_runs import SOURCE_REVISIONS, _read_replay
from ilotto.overlap import (
    FAIR_OVERLAP, FAIR_TICKET_COUNT, REPEAT_COUNTS, RESET_PROBABILITY, THETA_GRID, THETA_PRIOR,
    OverlapForecast, OverlapTicketForecast, replay_overlap,
)
from ilotto.shrinkage import BlendForecast

FREQUENCY = "Frequency"
SCALE = 1 / 16
MARKOV = "Markov–Bayes hybrid"
REGIME = "Changing-regime overlap"
STATIC = "Static Bayesian overlap"
BASELINES = (*FEATURE_SETS, PRIOR_AFFINITY, DISPERSION_ONLY, FAIR)
MODELS = (*BASELINES, STATIC, REGIME, MARKOV)
REQUIRED_CONTROLS = (*FEATURE_SETS, REGIME)
RECENT_START = date(2026, 1, 4)
RECENT_END = date(2026, 12, 3)


@dataclass(frozen=True, slots=True)
class DrawScore:
    draw_index: int
    matches: tuple[int, ...]
    brier: float
    joint_log_loss: float
    repeat_count: int | None = None
    repeat_log_loss: float | None = None
    within_repeat_log_loss: float | None = None

    @property
    def hits(self) -> int:
        return len(self.matches)


@dataclass(frozen=True, slots=True)
class DateForecast:
    target: ReplayDate
    variant: str
    base_seed: int
    ticket: tuple[int, ...]
    uniform_ticket: tuple[int, ...]
    probabilities: tuple[float, ...]
    repeat_probabilities: tuple[float, ...] | None
    scores: tuple[DrawScore, ...]


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _uniform_ticket(seed: int, target: ReplayDate) -> tuple[int, ...]:
    rng = random.Random(seed * 1_000_003 + target.day.toordinal())
    return tuple(sorted(rng.sample(range(1, NUMBERS + 1), DRAW_SIZE)))


def _rows_hash(draws: tuple[Draw, ...]) -> str:
    rows = sorted((draw.day.isoformat(), *draw.numbers) for draw in draws)
    payload = "\n".join(",".join(map(str, row)) for row in rows)
    return _digest(payload.encode("ascii"))


def _load_joint_controls(
    joint_run: Path, branch_run: Path, verified: VerifiedHistory, config: BacktestConfig,
    targets: tuple[ReplayDate, ...],
) -> tuple[dict[tuple[date, int, str], DateForecast], dict]:
    files = ("manifest.json", "calibration.json", "forecasts.json")
    raw = {name: (joint_run / name).read_bytes() for name in files}
    fingerprints = {name: _digest(payload) for name, payload in raw.items()}
    manifest = json.loads(raw["manifest.json"])
    calibration = json.loads(raw["calibration.json"])
    raw_branch_sha = _digest((branch_run / "manifest.json").read_bytes())
    if (
        manifest.get("schema_version") != 1
        or manifest.get("history_sha256") != verified.history.sha256
        or manifest.get("config") != json.loads(json.dumps(asdict(config)))
        or manifest.get("features") != FEATURE_SETS
        or manifest.get("source_revisions") != SOURCE_REVISIONS
        or manifest.get("evaluation_period") != [targets[0].day.isoformat(), targets[-1].day.isoformat()]
        or any(manifest.get("files_sha256", {}).get(name) != fingerprints[name] for name in files[1:])
        or manifest.get("evaluation_replay", {}).get("manifest_sha256") != raw_branch_sha
        or calibration.get("occurrence_model") != FREQUENCY
        or calibration.get("logit_scales", {}).get(FREQUENCY) != SCALE
    ):
        raise ValueError(f"{joint_run.name}: saved calibration, replay provenance, or scores disagree")

    targets_by_day = {target.day.isoformat(): target for target in targets}
    known_models = {*BASELINES, "Ticket affinity without interaction", "Linear probability pool"}
    expected_count = len(targets) * len(config.seeds) * len(known_models)
    rows = json.loads(raw["forecasts.json"])
    if len(rows) != expected_count:
        raise ValueError(f"{joint_run.name}: unexpected number of scores")
    forecasts = {}
    seen = set()
    for row in rows:
        day = row["target"]["day"]
        target = targets_by_day.get(day)
        name, seed = row["variant"], row["base_seed"]
        key = (day, seed, name)
        if target is None or seed not in config.seeds or name not in known_models or key in seen:
            raise ValueError(f"{joint_run.name}: invalid or duplicate date, seed, or model")
        seen.add(key)
        if row["target"] != {**asdict(target), "day": day}:
            raise ValueError(f"{joint_run.name}: different date cutoffs or training prefixes")
        if name not in BASELINES:
            continue
        indices = tuple(score["draw_index"] for score in row["scores"])
        if indices != tuple(range(target.start, target.stop)):
            raise ValueError(f"{joint_run.name}: different observed draws at {day}")
        uniform = _uniform_ticket(seed, target)
        ticket = tuple(row["ticket"])
        p = tuple(row["probabilities"])
        if (
            tuple(row["uniform_ticket"]) != uniform
            or len(ticket) != DRAW_SIZE or len(set(ticket)) != DRAW_SIZE
            or not 1 <= min(ticket) <= max(ticket) <= NUMBERS
            or len(p) != NUMBERS or not all(0 <= value <= 1 for value in p)
            or not math.isclose(math.fsum(p), DRAW_SIZE, rel_tol=0, abs_tol=1e-10)
        ):
            raise ValueError(f"{joint_run.name}: invalid ticket or marginals at {day}")
        scores = tuple(DrawScore(
            score["draw_index"], tuple(score["matches"]), score["brier"], score["joint_log_loss"],
        ) for score in row["scores"])
        if any(
            not math.isfinite(score.brier) or not math.isfinite(score.joint_log_loss)
            or score.matches != tuple(sorted(set(ticket).intersection(
                verified.history.draws[score.draw_index].numbers,
            )))
            for score in scores
        ):
            raise ValueError(f"{joint_run.name}: incompatible draw scores at {day}")
        forecasts[target.day, seed, name] = DateForecast(
            target, name, seed, ticket, uniform, p, None, scores,
        )
    return forecasts, {
        "run_id": manifest["run_id"], "files_sha256": fingerprints,
        "source_forecasts_reused": len(forecasts),
    }


def _centered_scores(probabilities: tuple[float, ...]) -> tuple[float, ...]:
    if len(probabilities) != NUMBERS or not all(0 < p < 1 for p in probabilities):
        raise ValueError("The archived Frequency logits require 49 interior probabilities")
    logits = tuple(math.log(p) - math.log1p(-p) for p in probabilities)
    mean = fmean(logits)
    return tuple(SCALE * (logit - mean) for logit in logits)


def _score(
    distribution: OverlapTicketForecast | BlendForecast, draws: tuple[Draw, ...], target: ReplayDate,
    seed: int, model: str, uniform: tuple[int, ...], *,
    chosen_ticket: tuple[int, ...] | None = None,
) -> DateForecast:
    probabilities = distribution.inclusion_probabilities()
    if not math.isclose(math.fsum(probabilities), DRAW_SIZE, rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"{target.day}: ticket marginal probabilities must sum to six")
    fair_fallback = distribution.reference is None and model in (STATIC, REGIME)
    ticket = chosen_ticket if chosen_ticket is not None else (
        uniform if fair_fallback else top_ticket(probabilities)
    )
    rows = []
    for index in range(target.start, target.stop):
        numbers = set(draws[index].numbers)
        terms = distribution.ticket_terms(draws[index].numbers)
        rows.append(DrawScore(
            index, tuple(sorted(numbers.intersection(ticket))),
            fmean((p - (number in numbers)) ** 2 for number, p in enumerate(probabilities, 1)),
            -terms.log_probability, terms.repeat_count, terms.repeat_log_loss, terms.within_repeat_log_loss,
        ))
    return DateForecast(
        target, model, seed, ticket, uniform, probabilities, distribution.repeat_probabilities, tuple(rows),
    )


def _frequency_decomposition(
    archived: DateForecast, occurrence: OverlapTicketForecast, draws: tuple[Draw, ...],
) -> DateForecast:
    recomputed = _score(
        occurrence, draws, archived.target, archived.base_seed, FREQUENCY, archived.uniform_ticket,
    )
    if archived.ticket != recomputed.ticket or any(
        not math.isclose(old.joint_log_loss, new.joint_log_loss, rel_tol=0, abs_tol=1e-12)
        for old, new in zip(archived.scores, recomputed.scores, strict=True)
    ):
        raise ValueError(f"{archived.target.day}: recovered logits changed the saved Frequency forecasts")
    scores = tuple(replace(
        old, repeat_count=new.repeat_count, repeat_log_loss=new.repeat_log_loss,
        within_repeat_log_loss=new.within_repeat_log_loss,
    ) for old, new in zip(archived.scores, recomputed.scores, strict=True))
    return replace(archived, scores=scores, repeat_probabilities=recomputed.repeat_probabilities)


def _fit_new_forecasts(
    draws: tuple[Draw, ...],
    targets: tuple[ReplayDate, ...],
    config: BacktestConfig,
    archived: dict[tuple[date, int, str], DateForecast],
    branch_probabilities: dict[tuple[date, int, str], tuple[float, ...]],
    static: dict[date, OverlapForecast],
    changing: dict[date, OverlapForecast],
) -> tuple[DateForecast, ...]:
    forecasts = []
    uniform_scores = (0.0,) * NUMBERS
    for target in targets:
        day = target.day
        regime = changing[day]
        reference = regime.reference
        overlap_only = OverlapTicketForecast.from_scores(uniform_scores, reference)
        static_model = overlap_only if reference is None else overlap_only.with_overlap(
            static[day].probabilities,
        )
        regime_model = overlap_only if reference is None else overlap_only.with_overlap(regime.probabilities)
        for seed in config.seeds:
            scorer = _centered_scores(branch_probabilities[day, seed, FREQUENCY])
            occurrence = OverlapTicketForecast.from_scores(scorer, reference)
            frequency = _frequency_decomposition(archived[day, seed, FREQUENCY], occurrence, draws)
            uniform = frequency.uniform_ticket
            forecasts.extend(frequency if model == FREQUENCY else archived[day, seed, model]
                             for model in BASELINES)
            forecasts.append(_score(static_model, draws, target, seed, STATIC, uniform))
            forecasts.append(_score(regime_model, draws, target, seed, REGIME, uniform))
            if reference is None:
                forecasts.append(replace(frequency, variant=MARKOV))
            else:
                hybrid = occurrence.with_overlap(regime.probabilities)
                forecasts.append(_score(hybrid, draws, target, seed, MARKOV, uniform))
    return tuple(forecasts)


def _metrics(scores: list[DrawScore]) -> dict:
    hits = [score.hits for score in scores]
    eligible = [score for score in scores if score.repeat_log_loss is not None]
    return {
        "mean_hits": fmean(hits),
        "hit_counts": [hits.count(count) for count in range(DRAW_SIZE + 1)],
        "brier": fmean(score.brier for score in scores),
        "joint_log_loss": fmean(score.joint_log_loss for score in scores),
        "repeat_decomposition": {
            "observations": len(eligible),
            "joint_log_loss": fmean(score.joint_log_loss for score in eligible),
            "repeat_log_loss": fmean(score.repeat_log_loss for score in eligible),
            "within_repeat_log_loss": fmean(score.within_repeat_log_loss for score in eligible),
        } if eligible else None,
    }


def _period_report(
    forecasts: tuple[DateForecast, ...], targets: tuple[ReplayDate, ...], config: BacktestConfig,
    changing: dict[date, OverlapForecast],
) -> dict:
    days = {target.day for target in targets}
    eligible = [target for target in targets if changing[target.day].reference is not None]
    aligned: dict[str, list[DrawScore]] = {name: [] for name in MODELS}
    per_seed: dict[int, dict[str, list[DrawScore]]] = {
        seed: {name: [] for name in MODELS} for seed in config.seeds
    }
    for forecast in forecasts:
        if forecast.target.day in days:
            aligned[forecast.variant].extend(forecast.scores)
            per_seed[forecast.base_seed][forecast.variant].extend(forecast.scores)
    counts = [(target.stop - target.start) * len(config.seeds) for target in targets]
    pairs = paired_comparisons(
        aligned, counts, config, candidate_name=MARKOV, required_controls=REQUIRED_CONTROLS,
    )
    return {
        "from": targets[0].day.isoformat(), "through": targets[-1].day.isoformat(),
        "dates": len(targets), "draws": sum(target.stop - target.start for target in targets),
        "overlap_eligible_draws": sum(target.stop - target.start for target in eligible),
        "models": {name: _metrics(rows) for name, rows in aligned.items()},
        "per_seed": {
            seed: {name: _metrics(rows) for name, rows in by_model.items()}
            for seed, by_model in per_seed.items()
        },
        "paired": [{**asdict(pair), "passed": pair.passed} for pair in pairs],
    }


def run_markov_experiment(
    verified: VerifiedHistory, output: Path, branch_run: Path, joint_run: Path, study: Path,
    config: BacktestConfig = BacktestConfig(),
) -> Path:
    """Evaluate the frozen model and atomically publish a retrospective run."""
    started = perf_counter()
    draws = verified.history.draws
    _, period = replay_periods(draws, config)
    targets = tuple(target for target in prepare_replay(draws, config).dates
                    if period[0] <= target.day <= period[1])
    branch, branch_source = _read_replay(branch_run, verified, config, targets, calibration_cache=False)
    archived, joint_source = _load_joint_controls(joint_run, branch_run, verified, config, targets)
    static = replay_overlap(draws, reset_probability=0)
    changing = replay_overlap(draws)
    forecasts = _fit_new_forecasts(draws, targets, config, archived, branch, static, changing)
    report = _period_report(forecasts, targets, config, changing)
    recent = tuple(target for target in targets if RECENT_START <= target.day <= RECENT_END)
    recent_report = _period_report(forecasts, recent, config, changing) if recent else None
    recent_sha = _rows_hash(tuple(draw for draw in draws if RECENT_START <= draw.day <= RECENT_END))
    required = {pair["control"]: pair["passed"] for pair in report["paired"] if pair["required"]}
    accepted = required.keys() == set(REQUIRED_CONTROLS) and all(required.values())

    with staged_run(output, "markov-bayes-affinity") as (staging, destination):
        snapshot = staging / "verified_history.yaml"
        snapshot.write_bytes(verified.history.path.read_bytes())
        write_json(staging / "reconciliation.json", verified.reconciliation, pretty=True)
        if load_verified_history(snapshot).history.sha256 != verified.history.sha256:
            raise ValueError("Published history differs from the evaluated input")
        out = []
        for forecast in forecasts:
            row = asdict(forecast)
            row["target"]["day"] = forecast.target.day.isoformat()
            out.append(row)
        write_json(staging / "forecasts.json", out)
        states = []
        for target in targets:
            day = target.day
            state = changing[day]
            states.append({
                "day": day.isoformat(),
                "reference_day": state.reference_day.isoformat() if state.reference_day else None,
                "reference": state.reference,
                "changing_repeat_probabilities": state.probabilities,
                "static_repeat_probabilities": static[day].probabilities,
                "changing_predictive_theta_probabilities": state.theta_probabilities,
                "static_predictive_theta_probabilities": static[day].theta_probabilities,
            })
        write_json(staging / "overlap_states.json", states)
        write_json(staging / "report.json", {
            "schema_version": 1,
            "run_id": destination.name,
            "synthetic": verified.history.synthetic,
            "evaluation": "Locked retrospective replay",
            "adoption_gate_passed": accepted,
            "gate_rule": "Positive observed gain and lower paired 95% bound on both scores for every required control",
            "full_replay": report,
            "study_2026_diagnostic": recent_report,
            "fair_reference": {
                "expected_hits": FAIR_HITS,
                "joint_log_loss": math.log(FAIR_TICKET_COUNT),
                "per_number_probability": FAIR_PROBABILITY,
                "brier": FAIR_BRIER,
            },
        }, pretty=True)
        package = Path(__file__).resolve().parent
        write_json(staging / "manifest.json", {
            "schema_version": 1,
            "run_id": destination.name,
            "experiment": "Markov–Bayes overlap and Frequency ticket affinity",
            "source_revisions": SOURCE_REVISIONS,
            "experiment_package": str(package),
            "source_files_sha256": {
                path.relative_to(package).as_posix(): _digest(path.read_bytes())
                for path in sorted(package.rglob("*.py"))
            },
            "files_sha256": {file.name: _digest(file.read_bytes()) for file in sorted(staging.iterdir())},
            "history_sha256": verified.history.sha256,
            "original_sha256": verified.reconciliation["original_sha256"],
            "archive": verified.reconciliation["archive"],
            "study_file": study.name,
            "study_sha256": _digest(study.read_bytes()),
            "study_2026_data_sha256": recent_sha,
            "filter_start": draws[0].day.isoformat(),
            "date_cutoff": "Start of target date in Europe/Bucharest, exclusive",
            "evaluation_period": [day.isoformat() for day in period],
            "synthetic": verified.history.synthetic,
            "draw_count": len(draws),
            "branch_replay": branch_source,
            "prior_joint_replay": joint_source,
            "occurrence_model": FREQUENCY,
            "logit_scale": SCALE,
            "theta_grid": THETA_GRID,
            "theta_prior": THETA_PRIOR,
            "reset_probability": RESET_PROBABILITY,
            "fair_repeat_counts": REPEAT_COUNTS,
            "fair_repeat_probabilities": FAIR_OVERLAP,
            "required_controls": REQUIRED_CONTROLS,
            "bootstrap_seed": config.seeds[0] + BOOTSTRAP_SEED_OFFSET,
            "config": asdict(config),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
            "seconds": perf_counter() - started,
        }, pretty=True)
    return destination
