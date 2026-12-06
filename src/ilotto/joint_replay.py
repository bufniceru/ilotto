"""Chronological inputs, calibration, and scoring for the joint-ticket forecast."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from itertools import groupby

import torch
from torch import Tensor

from ilotto.backtest import ReplayDate
from ilotto.features import FEATURE_SETS
from ilotto.history import NUMBERS, Draw
from ilotto.joint import (
    FAIR_CLASS_COUNTS, FAIR_CLASS_PROBABILITIES, FAIR_TICKET_COUNT, class_masses,
    joint_distribution, occurrence_log_partition, ticket_log_weight, ticket_shape,
)

FRESHNESS_VARIANTS = ("Frequency", "Age", "EWMA")
LOGIT_SCALES = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)
SHAPE_BLEND_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
CLUSTER_GRID = (-0.10, -0.05, 0.0, 0.05, 0.10)
INTERACTION_GRID = (-0.50, -0.25, 0.0, 0.25, 0.50)
INTERACTION_RIDGE = 0.001
SHAPE_PRIOR_STRENGTH = 1600
LINEAR_POOL_STEPS = 20
AFFINITY = "Ticket affinity"
ADDITIVE = "Ticket affinity without interaction"
DISPERSION_ONLY = "Class-only dispersion"
LINEAR_POOL = "Linear probability pool"
FAIR = "Fair uniform"
GATE_CONTROLS = (*FEATURE_SETS, ADDITIVE)


@dataclass(frozen=True, slots=True)
class ReplayBatch:
    targets: tuple[ReplayDate, ...]
    seeds: tuple[int, ...]
    logits: dict[str, Tensor]
    prior_shapes: Tensor
    observation_groups: Tensor
    draw_indices: tuple[int, ...]
    labels: Tensor
    classes: Tensor
    neighbors: Tensor


@dataclass(frozen=True, slots=True)
class Calibration:
    logit_scales: dict[str, float]
    occurrence_model: str
    shape_blend: float
    cluster_coefficient: float
    interaction_coefficient: float
    pool_weights: tuple[float, float, float]
    grid_losses: dict[str, list[tuple[float, float]]]
    pool_calibration_log_loss: float


@dataclass(frozen=True, slots=True)
class ReplayForecast:
    """Shape and marginal distributions per group, observed log scores per draw."""

    shape_probabilities: Tensor
    marginals: Tensor
    log_probabilities: Tensor


def dispersion_priors(draws: tuple[Draw, ...]) -> dict[date, Tensor]:
    """Use only the completed dates to compute each day's shape probabilities."""
    fair_prior = SHAPE_PRIOR_STRENGTH * torch.tensor(FAIR_CLASS_PROBABILITIES, dtype=torch.float64)
    counts = torch.zeros_like(fair_prior)
    previous_draws = 0
    priors = {}
    for day, entries in groupby(draws, key=lambda draw: draw.day):
        priors[day] = (counts + fair_prior) / (previous_draws + SHAPE_PRIOR_STRENGTH)
        for draw in entries:
            category, _ = ticket_shape(draw.numbers)
            counts[category] += 1
            previous_draws += 1
    return priors


def prepare_joint_batch(
    draws: tuple[Draw, ...],
    targets: tuple[ReplayDate, ...],
    seeds: tuple[int, ...],
    probabilities: dict[tuple[date, int, str], tuple[float, ...]],
) -> ReplayBatch:
    """Align predictions and targets on the shared day-and-seed forecast groups."""
    groups = [(target, seed) for target in targets for seed in seeds]
    expected = {(target.day, seed, name) for target, seed in groups for name in FEATURE_SETS}
    if not expected or probabilities.keys() != expected:
        raise ValueError("The branch forecasts must match every requested date, seed, and model")
    priors = dispersion_priors(draws)
    logits = {}
    for name in FEATURE_SETS:
        marginals = torch.tensor(
            [probabilities[target.day, seed, name] for target, seed in groups],
            dtype=torch.float64,
        )
        if (
            marginals.shape != (len(groups), NUMBERS)
            or not torch.isfinite(marginals).all()
            or not ((marginals > 0) & (marginals < 1)).all()
            or not torch.allclose(
                marginals.sum(-1), torch.full((len(groups),), 6.0, dtype=marginals.dtype),
                atol=1e-10, rtol=0,
            )
        ):
            raise ValueError(f"{name}: expected 49 finite marginal estimates that sum to six")
        # The common fixed-sum logit offset cancels when centered.
        score = marginals.log() - torch.log1p(-marginals)
        logits[name] = score - score.mean(-1, keepdim=True)

    indices = [
        (group, draw) for group, (target, _) in enumerate(groups)
        for draw in range(target.start, target.stop)
    ]
    observation_groups, draw_indices = zip(*indices, strict=True)
    numbers = [draws[index].numbers for index in draw_indices]
    categories, nearby = zip(*(ticket_shape(ticket) for ticket in numbers), strict=True)
    return ReplayBatch(
        targets, seeds, logits, torch.stack([priors[target.day] for target, _ in groups]),
        torch.tensor(observation_groups), draw_indices, torch.tensor(numbers) - 1,
        torch.tensor(categories), torch.tensor(nearby),
    )


def _observed_scores(scores: Tensor, replay: ReplayBatch) -> Tensor:
    return scores[replay.observation_groups[:, None], replay.labels]


def _observed_shape(shape: Tensor, replay: ReplayBatch) -> Tensor:
    return shape[replay.observation_groups, replay.classes]


def _log_occurrence(scores: Tensor, replay: ReplayBatch) -> Tensor:
    return _observed_scores(scores, replay).sum(-1) - occurrence_log_partition(scores)[
        replay.observation_groups
    ]


def _log_dispersion(replay: ReplayBatch) -> Tensor:
    counts = torch.tensor(FAIR_CLASS_COUNTS, dtype=torch.float64)
    return _observed_shape(replay.prior_shapes / counts, replay).log()


def _best_grid(
    grid: tuple[float, ...], objective: Callable[[float], float],
    losses: dict[str, list[tuple[float, float]]], name: str,
) -> tuple[float, float]:
    results = [(value, objective(value)) for value in grid]
    if any(not math.isfinite(loss) for _, loss in results):
        raise ValueError(f"{name}: nonfinite calibration loss")
    losses[name] = results
    return min(results, key=lambda item: (item[1], abs(item[0]), item[0]))


def _pool_calibration(
    joint_logs: Tensor,
) -> tuple[tuple[float, float, float], float]:
    grid = [
        (fair / LINEAR_POOL_STEPS, occurrence / LINEAR_POOL_STEPS,
         (LINEAR_POOL_STEPS - fair - occurrence) / LINEAR_POOL_STEPS)
        for fair in range(LINEAR_POOL_STEPS, -1, -1)
        for occurrence in range(LINEAR_POOL_STEPS - fair, -1, -1)
    ]
    weights = torch.tensor(grid, dtype=joint_logs.dtype)
    losses = -torch.logsumexp(joint_logs.unsqueeze(0) + weights.log().unsqueeze(1), dim=-1).mean(-1)
    chosen = losses.argmin().item()
    return grid[chosen], losses[chosen].item()


def calibrate(replay: ReplayBatch) -> Calibration:
    """Freeze model choices and coefficients using only calibration forecasts."""
    grid_losses: dict[str, list[tuple[float, float]]] = {}
    scales = {}
    calibrated_losses = {}
    for name, logits in replay.logits.items():
        scale, loss = _best_grid(
            LOGIT_SCALES, lambda scale: -_log_occurrence(logits * scale, replay).mean().item(),
            grid_losses, f"logit_scale/{name}",
        )
        scales[name] = scale
        calibrated_losses[name] = loss
    source = min(FRESHNESS_VARIANTS, key=calibrated_losses.__getitem__)
    scores = replay.logits[source] * scales[source]
    weights = class_masses(scores)
    occurrence_shape = weights / weights.sum(-1, keepdim=True)
    blend, _ = _best_grid(
        SHAPE_BLEND_GRID,
        lambda value: -_observed_shape(
            torch.lerp(occurrence_shape, replay.prior_shapes, value), replay,
        ).log().mean().item(),
        grid_losses, "shape_blend",
    )
    selected = _observed_scores(scores, replay)

    def conditional_loss(beta: float, gamma: float) -> float:
        normalizers = class_masses(scores, beta, gamma)
        log_norm = _observed_shape(normalizers, replay).log()
        return (log_norm - ticket_log_weight(selected, replay.neighbors, beta, gamma)).mean().item()

    beta, _ = _best_grid(
        CLUSTER_GRID, lambda value: conditional_loss(value, 0.0), grid_losses, "cluster_main_effect",
    )
    gamma, _ = _best_grid(
        INTERACTION_GRID, lambda value: conditional_loss(beta, value) + INTERACTION_RIDGE * value**2,
        grid_losses, "interaction",
    )
    log_pool_components = torch.stack((
        torch.full_like(replay.classes, -math.log(FAIR_TICKET_COUNT), dtype=torch.float64),
        _log_occurrence(scores, replay), _log_dispersion(replay),
    ), dim=-1)
    pool, pool_loss = _pool_calibration(log_pool_components)
    return Calibration(scales, source, blend, beta, gamma, pool, grid_losses, pool_loss)


def _score_joint(
    scores: Tensor, replay: ReplayBatch, shape: Tensor | None = None,
    beta: float = 0, gamma: float = 0,
) -> ReplayForecast:
    # Bound autograd memory across many date-and-seed groups.
    batches = [
        joint_distribution(scores[start:start + 32], None if shape is None else shape[start:start + 32],
                           beta, gamma)
        for start in range(0, len(scores), 32)
    ]
    shape_probabilities = torch.cat([batch.shape_probabilities for batch in batches])
    log_masses = torch.cat([batch.log_class_masses for batch in batches])
    log_weights = ticket_log_weight(_observed_scores(scores, replay), replay.neighbors, beta, gamma)
    joint = _observed_shape(shape_probabilities, replay).log() + log_weights - _observed_shape(
        log_masses, replay,
    )
    return ReplayForecast(shape_probabilities, torch.cat([batch.marginals for batch in batches]), joint)


def score_replay(replay: ReplayBatch, calibrated: Calibration) -> dict[str, ReplayForecast]:
    """Score the frozen model and controls over the same dates and seeds."""
    forecasts = {
        name: _score_joint(logits * calibrated.logit_scales[name], replay)
        for name, logits in replay.logits.items()
    }
    occurrence = forecasts[calibrated.occurrence_model]
    scores = replay.logits[calibrated.occurrence_model] * calibrated.logit_scales[
        calibrated.occurrence_model
    ]
    shape = torch.lerp(occurrence.shape_probabilities, replay.prior_shapes, calibrated.shape_blend)
    forecasts[ADDITIVE] = _score_joint(scores, replay, shape, calibrated.cluster_coefficient)
    forecasts[AFFINITY] = _score_joint(
        scores, replay, shape, calibrated.cluster_coefficient, calibrated.interaction_coefficient,
    )
    fair = ReplayForecast(
        replay.prior_shapes.new_tensor(FAIR_CLASS_PROBABILITIES).expand_as(replay.prior_shapes),
        torch.full_like(scores, 6 / NUMBERS),
        torch.full_like(replay.classes, -math.log(FAIR_TICKET_COUNT), dtype=scores.dtype),
    )
    # Each row has class mass one to obtain its conditional uniform marginals.
    class_count = len(FAIR_CLASS_COUNTS)
    conditional = joint_distribution(
        scores.new_zeros((class_count, NUMBERS)), torch.eye(class_count, dtype=scores.dtype),
    ).marginals
    dispersion = ReplayForecast(replay.prior_shapes, replay.prior_shapes @ conditional,
                                _log_dispersion(replay))
    forecasts[FAIR] = fair
    forecasts[DISPERSION_ONLY] = dispersion
    components = (fair, occurrence, dispersion)
    mix = calibrated.pool_weights
    forecasts[LINEAR_POOL] = ReplayForecast(
        sum(weight * forecast.shape_probabilities for weight, forecast in zip(mix, components, strict=True)),
        sum(weight * forecast.marginals for weight, forecast in zip(mix, components, strict=True)),
        torch.logsumexp(
            torch.stack([forecast.log_probabilities for forecast in components], dim=-1)
            + scores.new_tensor(mix).log(), dim=-1,
        ),
    )
    return forecasts
