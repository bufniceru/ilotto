"""Score the joint replay and evaluate its paired two-metric adoption gate."""

import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Protocol

import torch

from ilotto.backtest import BacktestConfig, ReplayDate
from ilotto.history import DRAW_SIZE, NUMBERS
from ilotto.joint import top_ticket
from ilotto.joint_replay import ADDITIVE, AFFINITY, FAIR, GATE_CONTROLS, ReplayBatch, ReplayForecast

BOOTSTRAP_SEED_OFFSET = 20_003


@dataclass(frozen=True, slots=True)
class DrawMetrics:
    draw_index: int
    category: int
    matches: tuple[int, ...]
    brier: float
    joint_log_loss: float
    shape_log_loss: float
    within_shape_log_loss: float

    @property
    def hits(self) -> int:
        return len(self.matches)


class PairedDrawScore(Protocol):
    @property
    def draw_index(self) -> int: ...

    @property
    def hits(self) -> int: ...

    @property
    def joint_log_loss(self) -> float: ...


@dataclass(frozen=True, slots=True)
class DateForecast:
    target: ReplayDate
    variant: str
    base_seed: int
    probabilities: tuple[float, ...]
    shape: tuple[float, ...]
    ticket: tuple[int, ...]
    uniform_ticket: tuple[int, ...]
    scores: tuple[DrawMetrics, ...]


@dataclass(frozen=True, slots=True)
class ModelMetrics:
    mean_hits: float
    hit_counts: tuple[int, ...]
    brier: float
    joint_log_loss: float
    shape_log_loss: float
    within_shape_log_loss: float


@dataclass(frozen=True, slots=True)
class Gain:
    mean_gain: float
    interval_95: tuple[float, float]

    @property
    def reliable(self) -> bool:
        return self.mean_gain > 0 and self.interval_95[0] > 0


@dataclass(frozen=True, slots=True)
class PairedComparison:
    control: str
    hits: Gain
    log_loss: Gain
    required: bool

    @property
    def passed(self) -> bool:
        return self.hits.reliable and self.log_loss.reliable


@dataclass(frozen=True, slots=True)
class EvaluatedReplay:
    forecasts: tuple[DateForecast, ...]
    models: dict[str, ModelMetrics]
    per_seed: dict[int, dict[str, ModelMetrics]]
    paired: tuple[PairedComparison, ...]

    @property
    def accepted(self) -> bool:
        required = {comparison.control: comparison.passed for comparison in self.paired
                    if comparison.required}
        return required.keys() == set(GATE_CONTROLS) and all(required.values())


def _metrics(scores: list[DrawMetrics]) -> ModelMetrics:
    hits = [score.hits for score in scores]
    return ModelMetrics(
        fmean(hits),
        tuple(hits.count(count) for count in range(DRAW_SIZE + 1)),
        fmean(score.brier for score in scores),
        fmean(score.joint_log_loss for score in scores),
        fmean(score.shape_log_loss for score in scores),
        fmean(score.within_shape_log_loss for score in scores),
    )


def _uniform_ticket(seed: int, target: ReplayDate) -> tuple[int, ...]:
    rng = random.Random(seed * 1_000_003 + target.day.toordinal())
    return tuple(sorted(rng.sample(range(1, NUMBERS + 1), DRAW_SIZE)))


def _bootstrap_samples(count: int, config: BacktestConfig) -> list[list[int]]:
    block_size = min(config.bootstrap_block_dates, count)
    rng = random.Random(config.seeds[0] + BOOTSTRAP_SEED_OFFSET)
    samples = []
    for _ in range(config.bootstrap_samples):
        indices = []
        while len(indices) < count:
            first = rng.randrange(count - block_size + 1)
            take = min(block_size, count - len(indices))
            indices.extend(range(first, first + take))
        samples.append(indices)
    return samples


def _percentile(ordered: list[float], fraction: float) -> float:
    index = (len(ordered) - 1) * fraction
    lower, upper = math.floor(index), math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def _paired_gain(
    date_gains: list[float], counts: list[int], samples: list[list[int]], denominators: list[int],
) -> Gain:
    distribution = sorted(
        math.fsum(date_gains[i] for i in indices) / denominator
        for indices, denominator in zip(samples, denominators, strict=True)
    )
    return Gain(
        math.fsum(date_gains) / sum(counts),
        (_percentile(distribution, 0.025), _percentile(distribution, 0.975)),
    )


def paired_comparisons(
    scores: Mapping[str, Sequence[PairedDrawScore]], counts: list[int], config: BacktestConfig,
    *, candidate_name: str = AFFINITY, required_controls: tuple[str, ...] = GATE_CONTROLS,
) -> tuple[PairedComparison, ...]:
    """Keep all draws and seeds on the same day together in paired resamples."""
    candidate = scores[candidate_name]
    spans = []
    start = 0
    for count in counts:
        spans.append((start, start + count))
        start += count
    if not counts or any(count < 1 for count in counts) or any(
        len(rows) != start for rows in scores.values()
    ):
        raise ValueError("Paired comparisons require the same nonempty draw groups for every model")
    samples = _bootstrap_samples(len(counts), config)
    denominators = [sum(counts[i] for i in indices) for indices in samples]

    result = []
    for control, rows in scores.items():
        if control == candidate_name:
            continue
        hit_gains = []
        log_gains = []
        for first, stop in spans:
            pairs = list(zip(candidate[first:stop], rows[first:stop], strict=True))
            if any(left.draw_index != right.draw_index for left, right in pairs):
                raise ValueError("Models must be compared on the same draw identities")
            hit_gains.append(sum(left.hits - right.hits for left, right in pairs))
            log_gains.append(math.fsum(
                right.joint_log_loss - left.joint_log_loss for left, right in pairs
            ))
        result.append(PairedComparison(
            control,
            _paired_gain(hit_gains, counts, samples, denominators),
            _paired_gain(log_gains, counts, samples, denominators),
            control in required_controls,
        ))
    return tuple(result)


def evaluate(
    replay: ReplayBatch, distributions: dict[str, ReplayForecast], config: BacktestConfig,
) -> EvaluatedReplay:
    groups = [(target, seed) for target in replay.targets for seed in replay.seeds]
    masks = torch.zeros((len(replay.labels), NUMBERS), dtype=torch.float64)
    masks.scatter_(1, replay.labels, 1)
    observations = [[] for _ in groups]
    for index, group in enumerate(replay.observation_groups.tolist()):
        observations[group].append(index)
    actual_numbers = (replay.labels + 1).tolist()
    categories = replay.classes.tolist()
    uniform_tickets = [_uniform_ticket(seed, target) for target, seed in groups]
    forecasts = []
    model_scores: dict[str, list[DrawMetrics]] = {}
    per_seed: dict[int, dict[str, ModelMetrics]] = {seed: {} for seed in replay.seeds}
    for name, distribution in distributions.items():
        probabilities = distribution.marginals
        shapes = distribution.shape_probabilities
        if (
            not torch.isfinite(probabilities).all() or not torch.isfinite(shapes).all()
            or not torch.isfinite(distribution.log_probabilities).all()
            or (probabilities < -1e-12).any() or (probabilities > 1 + 1e-12).any()
            or (shapes < 0).any() or (distribution.log_probabilities > 1e-12).any()
            or not torch.allclose(
                probabilities.sum(-1), torch.full_like(probabilities[:, 0], DRAW_SIZE),
                atol=1e-10, rtol=0,
            )
            or not torch.allclose(
                shapes.sum(-1), torch.ones_like(shapes[:, 0]), atol=1e-12, rtol=0,
            )
        ):
            raise ValueError(f"{name}: invalid normalized forecast")
        brier = (probabilities[replay.observation_groups] - masks).square().mean(-1).tolist()
        shape_loss = -shapes[replay.observation_groups, replay.classes].log()
        joint_loss = -distribution.log_probabilities
        within_shape = (joint_loss - shape_loss).tolist()
        shape_values, joint_values = shape_loss.tolist(), joint_loss.tolist()
        marginal_values, shape_forecasts = probabilities.tolist(), shapes.tolist()
        scores_by_seed = {seed: [] for seed in replay.seeds}
        scores = []
        for group, (target, seed) in enumerate(groups):
            marginals = tuple(marginal_values[group])
            uniform = uniform_tickets[group]
            ticket = uniform if name == FAIR else top_ticket(marginals)
            rows = tuple(DrawMetrics(
                replay.draw_indices[index], categories[index],
                tuple(sorted(set(ticket).intersection(actual_numbers[index]))),
                brier[index], joint_values[index], shape_values[index], within_shape[index],
            ) for index in observations[group])
            forecasts.append(DateForecast(target, name, seed, marginals,
                                          tuple(shape_forecasts[group]), ticket, uniform, rows))
            scores.extend(rows)
            scores_by_seed[seed].extend(rows)
        model_scores[name] = scores
        for seed, rows in scores_by_seed.items():
            per_seed[seed][name] = _metrics(rows)
    counts = [(target.stop - target.start) * len(replay.seeds) for target in replay.targets]
    return EvaluatedReplay(
        tuple(forecasts), {name: _metrics(rows) for name, rows in model_scores.items()},
        per_seed, paired_comparisons(model_scores, counts, config),
    )
