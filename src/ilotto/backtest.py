"""Expanding-window LSTM replay with one exclusive cutoff per draw date."""

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from itertools import groupby
from statistics import fmean
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from ilotto.features import FEATURE_SETS, WINDOWS, FeatureHistory, build_features
from ilotto.history import DRAW_SIZE, FAIR_PROBABILITY, NUMBERS, Draw, VerifiedHistory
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


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    windows: tuple[int, int] = WINDOWS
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

    def __post_init__(self) -> None:
        counts = (
            self.sequence_length, self.min_train_targets, self.hidden_size, self.num_layers,
            self.epochs, self.batch_size, self.threads, self.bootstrap_samples, self.bootstrap_block_dates,
        )
        if any(value < 1 for value in counts):
            raise ValueError("Backtest lengths and counts must be positive")
        if not 0 < self.holdout_fraction < 1:
            raise ValueError("Holdout fraction must be between zero and one")
        if not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer")


@dataclass(frozen=True, slots=True)
class ReplayDate:
    day: date
    start: int
    stop: int
    train_count: int
    window_start: int | None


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
    fit_seconds: float
    scores: tuple[DrawScore, ...]


@dataclass(frozen=True, slots=True)
class BacktestResult:
    inputs: ReplayInputs
    holdout_start: date
    selected: str
    forecasts: tuple[DateForecast, ...]


def prepare_replay(draws: tuple[Draw, ...], config: BacktestConfig) -> ReplayInputs:
    features = build_features(draws, config.windows)
    length = config.sequence_length
    if len(draws) < config.windows[1] + length:
        raise ValueError("History is too short for a complete feature sequence and target")
    windows = features.values.unfold(0, length, 1).transpose(1, 2)
    dates = []
    target_indices = []
    window_indices = []
    for day, entries in groupby(enumerate(draws), key=lambda item: item[1].day):
        indices = [index for index, _ in entries]
        start, stop = indices[0], indices[-1] + 1
        window_start = start - length if start >= config.windows[1] + length - 1 else None
        dates.append(ReplayDate(day, start, stop, len(target_indices), window_start))
        if window_start is not None:
            target_indices.extend(indices)
            window_indices.extend([window_start] * len(indices))
    inputs = windows[window_indices]
    training = {name: inputs[:, :, :width].contiguous() for name, width in FEATURE_SETS.items()}
    return ReplayInputs(features, tuple(dates), windows, training, features.hits[target_indices])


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
            probabilities = fixed_sum_marginals(model(window)[0])
    return probabilities, seed, perf_counter() - started


def _score(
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


def run_backtest(
    verified: VerifiedHistory,
    config: BacktestConfig = BacktestConfig(),
    *,
    progress: Callable[[str], None] | None = None,
) -> BacktestResult:
    """Fit four feature sets on development dates and replay the selected set on holdout."""
    if not isinstance(verified, VerifiedHistory):
        raise ValueError("Backtesting requires a verified history snapshot")
    draws = verified.history.draws
    inputs = prepare_replay(draws, config)
    split = len(inputs.dates) - math.ceil(len(inputs.dates) * config.holdout_fraction)
    holdout_start = inputs.dates[split].day
    eligible = [
        target for target in inputs.dates
        if target.window_start is not None and target.train_count >= config.min_train_targets
    ]
    if not eligible or not eligible[0].day < holdout_start <= eligible[-1].day:
        raise ValueError("History must contain eligible development and holdout dates")

    forecasts = []
    development_brier: dict[str, list[float]] = {variant: [] for variant in FEATURE_SETS}
    selected = None
    for index, target in enumerate(eligible, 1):
        phase = "Development" if target.day < holdout_start else "Holdout"
        if phase == "Holdout" and selected is None:
            selected = min(FEATURE_SETS, key=lambda variant: (
                fmean(development_brier[variant]), FEATURE_SETS[variant],
            ))
            if progress:
                progress(f"Selected {selected} for holdout starting {holdout_start}")
        variants = (selected,) if selected is not None else tuple(FEATURE_SETS)
        uniform_rng = random.Random(config.seed * 1_000_003 + target.day.toordinal())
        uniform = tuple(sorted(uniform_rng.sample(range(1, NUMBERS + 1), DRAW_SIZE)))
        for variant in variants:
            probabilities, seed, seconds = fit_on_date(inputs, target, variant, config)
            ticket = tuple(sorted(
                range(1, NUMBERS + 1), key=lambda number: (-probabilities[number - 1], number),
            )[:DRAW_SIZE])
            scores = _score(draws, target, probabilities, ticket, uniform)
            forecasts.append(DateForecast(
                target, variant, phase, probabilities, ticket, uniform, seed, seconds, scores,
            ))
            if phase == "Development":
                development_brier[variant].extend(score.brier for score in scores)
        if progress and (index == 1 or index % 25 == 0 or index == len(eligible)):
            progress(f"Scored {index}/{len(eligible)} eligible dates through {target.day}")
    assert selected is not None
    return BacktestResult(inputs, holdout_start, selected, tuple(forecasts))


def percentile(values: list[float], fraction: float) -> float | None:
    """Linear interpolation between adjacent order statistics."""
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower, upper = math.floor(index), math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def paired_intervals(
    result: BacktestResult, config: BacktestConfig
) -> list[tuple[str, float, float | None, float | None]]:
    """Bootstrap paired holdout deltas in contiguous blocks of whole dates."""
    deltas = []
    for forecast in result.forecasts:
        if forecast.phase != "Holdout":
            continue
        scores = forecast.scores
        deltas.append((
            len(scores),
            sum(score.brier - FAIR_BRIER for score in scores),
            sum(score.log_loss - FAIR_LOG_LOSS for score in scores),
            sum(score.hits - score.uniform_hits for score in scores),
            sum(score.hits - FAIR_HITS for score in scores),
        ))
    count = len(deltas)
    block_length = min(config.bootstrap_block_dates, count)
    names = ("Brier minus fair", "Log loss minus fair", "Hits minus sampled uniform",
             "Hits minus expected uniform")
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
        (name, value / total, percentile(sample, 0.025), percentile(sample, 0.975))
        for name, value, sample in zip(names, observed, samples)
    ]
