"""Chronological fitting, selection, and paired scoring for the overlap blends."""

import math
from dataclasses import asdict, dataclass
from datetime import date
from statistics import fmean

from ilotto.backtest import BacktestConfig, ReplayDate
from ilotto.history import NUMBERS, Draw
from ilotto.joint_evaluation import paired_comparisons
from ilotto.joint_replay import LOGIT_SCALES, _log_occurrence, prepare_joint_batch
from ilotto.markov_runs import (
    FREQUENCY, REGIME, DateForecast, DrawScore, _metrics, _score, _uniform_ticket,
)
from ilotto.overlap import REPEAT_COUNTS, OverlapForecast, OverlapTicketForecast
from ilotto.shrinkage import BlendForecast, WeightFit, fit_blend_weight

OCCURRENCE = "Occurrence"
RANKINGS = (FREQUENCY, OCCURRENCE)
DEVELOPMENT_BLOCKS = 3
FRESH_DRAW_COUNT = 527

BranchProbabilities = dict[tuple[date, int, str], tuple[float, ...]]


@dataclass(frozen=True, slots=True)
class BlendFit:
    ranking: str
    logit_scale: float
    occurrence_weight: WeightFit
    scale_log_losses: tuple[tuple[float, float], ...]


def blend_name(ranking: str) -> str:
    return f"{ranking} overlap blend"


def number_scores(probabilities: tuple[float, ...], scale: float) -> tuple[float, ...]:
    if len(probabilities) != NUMBERS or not all(0 < p < 1 for p in probabilities):
        raise ValueError("The archived logits require 49 interior probabilities")
    logits = tuple(math.log(p) - math.log1p(-p) for p in probabilities)
    mean = fmean(logits)
    return tuple(scale * (value - mean) for value in logits)


def fit_rankings(
    draws: tuple[Draw, ...], targets: tuple[ReplayDate, ...], config: BacktestConfig,
    branch: BranchProbabilities, overlap: dict[date, OverlapForecast],
) -> dict[str, BlendFit]:
    """Fit the logit scale and blend only on the supplied chronology prefix."""
    days = {target.day for target in targets}
    period = prepare_joint_batch(
        draws, targets, config.seeds, {key: values for key, values in branch.items() if key[0] in days},
    )
    fits = {}
    for ranking in RANKINGS:
        logits = period.logits[ranking]
        losses = tuple((scale, -_log_occurrence(logits * scale, period).mean().item())
                       for scale in LOGIT_SCALES)
        scale, _ = min(losses, key=lambda pair: (pair[1], pair[0]))
        ratios = []
        for target in targets:
            reference = overlap[target.day].reference
            for seed in config.seeds:
                scorer = number_scores(branch[target.day, seed, ranking], scale)
                conditional = OverlapTicketForecast.from_scores(scorer, reference)
                for draw in draws[target.start:target.stop]:
                    terms = conditional.ticket_terms(draw.numbers)
                    if terms.repeat_count is None:
                        ratios.append(0.0)
                    else:
                        ratios.append(math.log(REPEAT_COUNTS[terms.repeat_count])
                                      - terms.within_repeat_log_loss)
        fits[ranking] = BlendFit(ranking, scale, fit_blend_weight(ratios), losses)
    return fits


def predict_variants(
    draws: tuple[Draw, ...], targets: tuple[ReplayDate, ...], config: BacktestConfig,
    branch: BranchProbabilities, overlap: dict[date, OverlapForecast], fits: dict[str, BlendFit],
) -> tuple[DateForecast, ...]:
    forecasts = []
    for target in targets:
        repeat = overlap[target.day]
        standalone = OverlapTicketForecast.from_scores((0.0,) * NUMBERS, repeat.reference)
        if repeat.reference is not None:
            standalone = standalone.with_overlap(repeat.probabilities)
        for seed in config.seeds:
            uniform = _uniform_ticket(seed, target)
            control = _score(standalone, draws, target, seed, REGIME, uniform)
            forecasts.append(control)
            for ranking, fit in fits.items():
                model = BlendForecast.from_scores(
                    number_scores(branch[target.day, seed, ranking], fit.logit_scale),
                    repeat, fit.occurrence_weight.weight,
                )
                chosen = uniform if repeat.reference is None else model.suggested_ticket()
                forecasts.append(_score(
                    model, draws, target, seed, blend_name(ranking), uniform, chosen_ticket=chosen,
                ))
    return tuple(forecasts)


def score_groups(
    forecasts: tuple[DateForecast, ...], targets: tuple[ReplayDate, ...], config: BacktestConfig,
) -> dict[str, list[DrawScore]]:
    """Align the same ordered draws for every model and training seed."""
    by_key = {(row.target.day, row.base_seed, row.variant): row for row in forecasts}
    names = tuple(dict.fromkeys(row.variant for row in forecasts))
    expected = {(target.day, seed, variant) for target in targets for seed in config.seeds
                for variant in names}
    if not expected or len(by_key) != len(forecasts) or by_key.keys() != expected:
        raise ValueError("Replay has missing, extra, or duplicate forecast groups")
    result: dict[str, list[DrawScore]] = {name: [] for name in names}
    for target in targets:
        for seed in config.seeds:
            for name in names:
                row = by_key[target.day, seed, name]
                if row.target != target or tuple(score.draw_index for score in row.scores) != tuple(
                    range(target.start, target.stop),
                ):
                    raise ValueError("Compared forecasts must score the same draw identities")
                result[name].extend(row.scores)
    return result


def evaluation_report(
    forecasts: tuple[DateForecast, ...], targets: tuple[ReplayDate, ...], config: BacktestConfig,
    candidates: tuple[str, ...], required: tuple[str, ...],
) -> dict:
    rows = score_groups(forecasts, targets, config)
    counts = [(target.stop - target.start) * len(config.seeds) for target in targets]
    return {
        "from": targets[0].day.isoformat(), "through": targets[-1].day.isoformat(),
        "dates": len(targets), "draws": sum(counts) // len(config.seeds),
        "observations": sum(counts),
        "models": {name: _metrics(scores) for name, scores in rows.items()},
        "paired": {
            candidate: [{**asdict(pair), "passed": pair.passed} for pair in paired_comparisons(
                rows, counts, config, candidate_name=candidate, required_controls=required,
            )]
            for candidate in candidates
        },
    }


def development_comparison(
    draws: tuple[Draw, ...], targets: tuple[ReplayDate, ...], config: BacktestConfig,
    branch: BranchProbabilities, overlap: dict[date, OverlapForecast],
) -> tuple[dict, tuple[DateForecast, ...], dict[str, BlendFit], str | None]:
    block_size, remainder = divmod(len(targets), DEVELOPMENT_BLOCKS)
    if remainder or block_size < 1:
        raise ValueError("Development requires three equal nonempty date blocks")
    candidates = tuple(blend_name(ranking) for ranking in RANKINGS)
    folds = []
    validation_forecasts = []
    for block in (1, 2):
        boundary = block * block_size
        training = targets[:boundary]
        validation = targets[boundary:boundary + block_size]
        fits = fit_rankings(draws, training, config, branch, overlap)
        forecasts = predict_variants(draws, validation, config, branch, overlap, fits)
        validation_forecasts.extend(forecasts)
        folds.append({
            "fit_through": training[-1].day.isoformat(),
            "fit_dates": len(training),
            "fit_draws": sum(target.stop - target.start for target in training),
            "fits": {ranking: asdict(fit) for ranking, fit in fits.items()},
            "validation": evaluation_report(forecasts, validation, config, candidates, (REGIME,)),
        })
    combined = evaluation_report(
        tuple(validation_forecasts), targets[block_size:], config, candidates, (REGIME,),
    )
    gains = {
        ranking: next(pair for pair in combined["paired"][blend_name(ranking)] if pair["control"] == REGIME)
        for ranking in RANKINGS
    }
    eligible = [
        ranking for ranking, pair in gains.items()
        if pair["hits"]["mean_gain"] > 0 and pair["log_loss"]["mean_gain"] > 0
    ]
    selected = min(eligible, key=lambda ranking: (
        -gains[ranking]["log_loss"]["mean_gain"], -gains[ranking]["hits"]["mean_gain"],
        RANKINGS.index(ranking),
    )) if eligible else None
    refitted = fit_rankings(draws, targets, config, branch, overlap)
    if selected is not None and refitted[selected].occurrence_weight.weight == 0:
        selected = None
    return {
        "folds": folds,
        "combined_validation": combined,
        "validation_gains": gains,
        "final_fits": {ranking: asdict(fit) for ranking, fit in refitted.items()},
        "selected_ranking": selected,
    }, tuple(validation_forecasts), refitted, selected
