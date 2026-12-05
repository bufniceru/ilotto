"""Expanding-window LSTM replay with one exclusive cutoff per draw date."""

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from itertools import groupby, pairwise
from statistics import fmean
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from ilotto.features import DISPERSION, FEATURE_SETS, OCCURRENCE, FeatureHistory, build_features
from ilotto.history import DRAW_SIZE, FAIR_PROBABILITY, NUMBERS, Draw
from ilotto.models import LottoLSTM

FAIR_BRIER = FAIR_PROBABILITY * (1 - FAIR_PROBABILITY)
FAIR_LOG_LOSS = -FAIR_PROBABILITY * math.log(FAIR_PROBABILITY) - (
    (1 - FAIR_PROBABILITY) * math.log1p(-FAIR_PROBABILITY)
)
FAIR_HITS = DRAW_SIZE * FAIR_PROBABILITY
FAIR_HIT_DISTRIBUTION = tuple(
    math.comb(DRAW_SIZE, hits) * math.comb(NUMBERS - DRAW_SIZE, DRAW_SIZE - hits)
    / math.comb(NUMBERS, DRAW_SIZE)
    for hits in range(DRAW_SIZE + 1)
)
FEATURE_WARM_UP = "Feature warm-up"
TRAINING_WARM_UP = "Training warm-up"
SCORED = "Scored"
DEVELOPMENT = "Development"
HOLDOUT = "Holdout"


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    sequence_length: int = 20
    min_train_targets: int = 64
    holdout_fraction: float = 0.20
    hidden_size: int = 16
    num_layers: int = 1
    dropout: float = 0.1
    epochs: int = 12
    batch_size: int = 64
    learning_rate: float = 0.003
    weight_decay: float = 0.01
    seed: int = 42
    threads: int = 4
    bootstrap_samples: int = 2_000
    bootstrap_block_dates: int = 10
    audit_samples: int = 2_000

    def __post_init__(self) -> None:
        counts = (
            self.sequence_length, self.min_train_targets, self.hidden_size, self.num_layers,
            self.epochs, self.batch_size, self.threads, self.bootstrap_samples,
            self.bootstrap_block_dates, self.audit_samples,
        )
        if any(type(value) is not int or value < 1 for value in counts):
            raise ValueError("Backtest lengths and counts must be positive")
        if not 0 < self.holdout_fraction < 1:
            raise ValueError("Holdout fraction must be between zero and one")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer")
        if not 0 <= self.dropout < 1 or not 0 < self.learning_rate < math.inf:
            raise ValueError("Invalid dropout or learning rate")
        if not 0 <= self.weight_decay < math.inf:
            raise ValueError("Invalid weight decay")


@dataclass(frozen=True, slots=True)
class ReplayDate:
    day: date
    start: int
    stop: int
    train_count: int
    window_start: int | None

    def status(self, config: BacktestConfig) -> str:
        if self.window_start is None:
            return FEATURE_WARM_UP
        if self.train_count < config.min_train_targets:
            return TRAINING_WARM_UP
        return SCORED


@dataclass(frozen=True, slots=True)
class ReplayInputs:
    features: FeatureHistory
    dates: tuple[ReplayDate, ...]
    windows: Tensor
    training: dict[str, Tensor]
    labels: Tensor


@dataclass(frozen=True, slots=True)
class DrawScore:
    index: int
    matches: tuple[int, ...]
    uniform_hits: int
    brier: float
    log_loss: float

    @property
    def hits(self) -> int:
        return len(self.matches)


@dataclass(frozen=True, slots=True)
class DateForecast:
    date: ReplayDate
    variant: str
    phase: str
    probabilities: tuple[float, ...]
    ticket: tuple[int, ...]
    uniform_ticket: tuple[int, ...]
    seed: int
    uniform_seed: int
    fit_seconds: float
    scores: tuple[DrawScore, ...]


@dataclass(frozen=True, slots=True)
class BacktestResult:
    inputs: ReplayInputs
    holdout_start: date
    forecasts: tuple[DateForecast, ...]


def prepare_replay(draws: tuple[Draw, ...], config: BacktestConfig) -> ReplayInputs:
    length = config.sequence_length
    if len(draws) <= length:
        raise ValueError("History is too short for a complete feature sequence and target")
    if any((left.day, left.draw_id) >= (right.day, right.draw_id) for left, right in pairwise(draws)):
        raise ValueError("Replay draws must have unique keys in date and draw-ID order")
    features = build_features(draws)
    windows = features.values.unfold(0, length, 1).transpose(1, 2)
    dates = []
    target_indices = []
    window_indices = []
    for day, entries in groupby(enumerate(draws), key=lambda item: item[1].day):
        indices = [index for index, _ in entries]
        start, stop = indices[0], indices[-1] + 1
        window_start = start - length if start >= length else None
        dates.append(ReplayDate(day, start, stop, len(target_indices), window_start))
        if window_start is not None:
            target_indices.extend(indices)
            window_indices.extend([window_start] * len(indices))
    window_indices_tensor = torch.tensor(window_indices, dtype=torch.long)
    inputs = windows.index_select(0, window_indices_tensor)
    training = {name: inputs[:, :, :width].contiguous() for name, width in FEATURE_SETS.items()}
    labels = features.hits.index_select(0, torch.tensor(target_indices, dtype=torch.long))
    return ReplayInputs(features, tuple(dates), windows, training, labels)


def fixed_sum_marginals(logits: Tensor) -> tuple[float, ...]:
    """Shift all logits by one constant so their sigmoid values sum to six."""
    logits = logits.to(dtype=torch.float64)
    if logits.shape != (NUMBERS,) or not torch.isfinite(logits).all():
        raise ValueError("Expected 49 finite logits")
    prior_logit = math.log(FAIR_PROBABILITY / (1 - FAIR_PROBABILITY))
    low = prior_logit - logits.max().item()
    high = prior_logit - logits.min().item()
    for _ in range(50):
        offset = (low + high) / 2
        if torch.sigmoid(logits + offset).sum().item() > DRAW_SIZE:
            high = offset
        else:
            low = offset
    return tuple(torch.sigmoid(logits + (low + high) / 2).tolist())


def fit_on_date(
    inputs: ReplayInputs, target: ReplayDate, variant: str, config: BacktestConfig
) -> tuple[tuple[float, ...], int, float]:
    """Fit fresh weights against the training prefix and score the pre-date sequence."""
    if target.window_start is None or target.train_count < config.min_train_targets:
        raise ValueError(f"{target.day}: insufficient eligible history")
    started = perf_counter()
    seed = config.seed + target.day.toordinal()
    width = FEATURE_SETS[variant]
    train_x = inputs.training[variant][:target.train_count]
    train_y = inputs.labels[:target.train_count]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        shuffle = torch.Generator().manual_seed(seed)
        model = LottoLSTM(width, config.hidden_size, config.num_layers, config.dropout)
        torch.nn.init.constant_(model.output.bias, math.log(DRAW_SIZE / (NUMBERS - DRAW_SIZE)))
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        for _ in range(config.epochs):
            indices = torch.randperm(target.train_count, generator=shuffle)
            for batch in indices.split(config.batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(train_x[batch]), train_y[batch])
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.inference_mode():
            window = inputs.windows[target.window_start, :, :width].unsqueeze(0)
            probabilities = fixed_sum_marginals(model(window.contiguous())[0])
    return probabilities, seed, perf_counter() - started


def score_date(
    draws: tuple[Draw, ...],
    target: ReplayDate,
    probabilities: tuple[float, ...],
    ticket: tuple[int, ...],
    uniform: tuple[int, ...],
) -> tuple[DrawScore, ...]:
    scores = []
    for index in range(target.start, target.stop):
        actual = set(draws[index].numbers)
        labels = [number in actual for number in range(1, NUMBERS + 1)]
        brier = fmean((probability - hit) ** 2 for probability, hit in zip(probabilities, labels))
        clipped = [min(1 - 1e-12, max(1e-12, probability)) for probability in probabilities]
        log_loss = -fmean(
            math.log(probability) if hit else math.log1p(-probability)
            for probability, hit in zip(clipped, labels)
        )
        scores.append(DrawScore(
            index, tuple(sorted(actual.intersection(ticket))), len(actual.intersection(uniform)),
            brier, log_loss,
        ))
    return tuple(scores)


def top_ticket(probabilities: tuple[float, ...]) -> tuple[int, ...]:
    ranked = sorted(range(1, NUMBERS + 1), key=lambda number: (-probabilities[number - 1], number))
    return tuple(sorted(ranked[:DRAW_SIZE]))


def uniform_ticket(seed: int, day: date) -> tuple[tuple[int, ...], int]:
    uniform_seed = seed * 1_000_003 + day.toordinal()
    rng = random.Random(uniform_seed)
    return tuple(sorted(rng.sample(range(1, NUMBERS + 1), DRAW_SIZE))), uniform_seed


def holdout_boundary(inputs: ReplayInputs, config: BacktestConfig) -> date:
    split = len(inputs.dates) - math.ceil(len(inputs.dates) * config.holdout_fraction)
    return inputs.dates[split].day


def run_backtest(
    draws: tuple[Draw, ...],
    config: BacktestConfig = BacktestConfig(),
    *,
    progress: Callable[[str], None] | None = None,
) -> BacktestResult:
    """Replay two fixed model specifications with independent fits at each date."""
    inputs = prepare_replay(draws, config)
    holdout_start = holdout_boundary(inputs, config)
    eligible = [target for target in inputs.dates if target.status(config) == SCORED]
    if not eligible or not eligible[0].day < holdout_start <= eligible[-1].day:
        raise ValueError("History must contain eligible development and holdout dates")

    forecasts = []
    for index, target in enumerate(eligible, 1):
        phase = DEVELOPMENT if target.day < holdout_start else HOLDOUT
        uniform, uniform_seed = uniform_ticket(config.seed, target.day)
        for variant in FEATURE_SETS:
            probabilities, seed, seconds = fit_on_date(inputs, target, variant, config)
            ticket = top_ticket(probabilities)
            scores = score_date(draws, target, probabilities, ticket, uniform)
            forecasts.append(DateForecast(
                target, variant, phase, probabilities, ticket, uniform, seed, uniform_seed, seconds, scores,
            ))
        if progress and (index == 1 or index % 50 == 0 or index == len(eligible)):
            progress(f"Scored {index}/{len(eligible)} eligible dates through {target.day}")
    return BacktestResult(inputs, holdout_start, tuple(forecasts))


def percentile(values: list[float], fraction: float) -> float | None:
    """Linear interpolation between adjacent order statistics."""
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower, upper = math.floor(index), math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def paired_intervals(
    result: BacktestResult, config: BacktestConfig,
) -> list[tuple[str, str, float, float | None, float | None]]:
    """Bootstrap paired holdout deltas in contiguous blocks of whole dates."""
    metrics = ("Brier minus fair", "Log loss minus fair", "Hits minus sampled uniform",
               "Hits minus expected uniform")
    comparison = f"{DISPERSION} minus {OCCURRENCE}"
    names = [(comparison, metric) for metric in ("Brier", "Log loss", "Mean hits")]
    names.extend((model, metric) for model in FEATURE_SETS for metric in metrics)
    deltas = []
    holdout = (forecast for forecast in result.forecasts if forecast.phase == HOLDOUT)
    for _, forecasts in groupby(holdout, key=lambda forecast: forecast.date.day):
        control, dispersion = (forecast.scores for forecast in forecasts)
        paired = list(zip(control, dispersion, strict=True))
        row = [
            len(control),
            sum(right.brier - left.brier for left, right in paired),
            sum(right.log_loss - left.log_loss for left, right in paired),
            sum(right.hits - left.hits for left, right in paired),
        ]
        for scores in (control, dispersion):
            row.extend((
                sum(score.brier - FAIR_BRIER for score in scores),
                sum(score.log_loss - FAIR_LOG_LOSS for score in scores),
                sum(score.hits - score.uniform_hits for score in scores),
                sum(score.hits - FAIR_HITS for score in scores),
            ))
        deltas.append(row)
    count = len(deltas)
    block_length = min(config.bootstrap_block_dates, count)
    rng = random.Random(config.seed + 20_003)
    samples: list[list[float]] = [[] for _ in names]
    for _ in range(config.bootstrap_samples):
        sample = []
        while len(sample) < count:
            start = rng.randrange(count - block_length + 1)
            sample.extend(deltas[start:start + min(block_length, count - len(sample))])
        total, *columns = (sum(column) for column in zip(*sample))
        for metric, subtotal in zip(samples, columns):
            metric.append(subtotal / total)
    total, *observed = (sum(column) for column in zip(*deltas))
    return [
        (*name, value / total, percentile(sample, 0.025), percentile(sample, 0.975))
        for name, value, sample in zip(names, observed, samples, strict=True)
    ]
