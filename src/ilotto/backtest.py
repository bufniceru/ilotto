"""Expanding-window LSTM replay with one exclusive cutoff per draw date."""

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from itertools import groupby
from statistics import fmean
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from ilotto.features import WINDOWS, FeatureHistory, build_features
from ilotto.history import DRAW_SIZE, FAIR_PROBABILITY, NUMBERS, Draw, VerifiedHistory
from ilotto.models import LottoLSTM

MODEL_NAME = "Freshness LSTM"
TICKET_RANK_WEIGHT = 0.25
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
    training: Tensor
    labels: Tensor
    standardize_blocks: tuple[tuple[int, int], ...] = ()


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


@dataclass(frozen=True, slots=True)
class ReplaySplit:
    holdout_start: date
    development: tuple[ReplayDate, ...]
    holdout: tuple[ReplayDate, ...]


def prepare_replay(
    draws: tuple[Draw, ...], config: BacktestConfig, *, include_full_history_frequency: bool = True,
) -> ReplayInputs:
    features = build_features(
        draws, config.windows, include_full_history_frequency=include_full_history_frequency,
    )
    return prepare_replay_from_features(draws, config, features)


def prepare_replay_from_features(
    draws: tuple[Draw, ...], config: BacktestConfig, features: FeatureHistory,
) -> ReplayInputs:
    """Build causal windows and targets from draw-aligned feature rows."""
    if features.windows != config.windows or len(features.values) != len(draws):
        raise ValueError("Feature rows and replay history disagree")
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
    training = windows[window_indices].contiguous()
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


def _training_loss(logits: Tensor, labels: Tensor) -> Tensor:
    """Score marginals and penalize winners ranked below the strongest wrong picks."""
    marginal_loss = F.binary_cross_entropy_with_logits(logits, labels)
    winning = labels.bool()
    winner_scores = logits[winning].reshape(-1, DRAW_SIZE)
    competing_scores = logits.masked_fill(winning, -torch.inf).topk(DRAW_SIZE, dim=1).values
    gaps = competing_scores.unsqueeze(1) - winner_scores.unsqueeze(2)
    return marginal_loss + TICKET_RANK_WEIGHT * F.softplus(gaps).mean()


def standardize_training_prefix(
    training: Tensor, forecast: Tensor, blocks: tuple[tuple[int, int], ...],
) -> tuple[Tensor, Tensor]:
    """Fit one population mean and scale per numeric column block on training windows."""
    scaled_training, scaled_forecast = training.clone(), forecast.clone()
    for start, stop in blocks:
        train_block = training[..., start:stop]
        scale, mean = torch.std_mean(train_block.to(torch.float64), correction=0)
        if scale.item() == 0:
            scaled_training[..., start:stop].zero_()
            scaled_forecast[..., start:stop].zero_()
        else:
            scaled_training[..., start:stop] = (train_block - mean) / scale
            scaled_forecast[..., start:stop] = (forecast[..., start:stop] - mean) / scale
    return scaled_training, scaled_forecast


def fit_on_date(
    inputs: ReplayInputs, target: ReplayDate, config: BacktestConfig
) -> tuple[tuple[float, ...], int, float]:
    """Fit fresh weights against the training prefix and score the pre-date sequence."""
    if target.window_start is None or target.train_count < config.min_train_targets:
        raise ValueError(f"{target.day}: insufficient eligible history")
    started = perf_counter()
    seed = config.seed + target.day.toordinal()
    train_x = inputs.training[:target.train_count]
    train_y = inputs.labels[:target.train_count]
    window = inputs.windows[target.window_start].unsqueeze(0)
    if inputs.standardize_blocks:
        train_x, window = standardize_training_prefix(train_x, window, inputs.standardize_blocks)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        shuffle = torch.Generator().manual_seed(seed)
        model = LottoLSTM(train_x.shape[-1], config.hidden_size, config.num_layers, config.dropout)
        torch.nn.init.constant_(model.output.bias, math.log(DRAW_SIZE / (NUMBERS - DRAW_SIZE)))
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        for _ in range(config.epochs):
            indices = torch.randperm(target.train_count, generator=shuffle)
            for batch in indices.split(config.batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss = _training_loss(model(train_x[batch]), train_y[batch])
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.inference_mode():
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


def split_replay(inputs: ReplayInputs, config: BacktestConfig) -> ReplaySplit:
    """Use common target dates and warm-up for every feature set."""
    boundary = len(inputs.dates) - math.ceil(len(inputs.dates) * config.holdout_fraction)
    holdout_start = inputs.dates[boundary].day
    eligible = tuple(
        target for target in inputs.dates
        if target.window_start is not None and target.train_count >= config.min_train_targets
    )
    development = tuple(target for target in eligible if target.day < holdout_start)
    holdout = tuple(target for target in eligible if target.day >= holdout_start)
    if not development or not holdout:
        raise ValueError("History must contain eligible development and holdout dates")
    return ReplaySplit(holdout_start, development, holdout)


def replay_date(
    draws: tuple[Draw, ...], inputs: ReplayInputs, target: ReplayDate, config: BacktestConfig,
    *, variant: str, phase: str,
) -> DateForecast:
    """Issue one pre-date forecast and score each draw on that date."""
    uniform_rng = random.Random(config.seed * 1_000_003 + target.day.toordinal())
    uniform = tuple(sorted(uniform_rng.sample(range(1, NUMBERS + 1), DRAW_SIZE)))
    probabilities, seed, seconds = fit_on_date(inputs, target, config)
    ticket = tuple(sorted(
        range(1, NUMBERS + 1), key=lambda number: (-probabilities[number - 1], number),
    )[:DRAW_SIZE])
    return DateForecast(
        target, variant, phase, probabilities, ticket, uniform, seed, seconds,
        _score(draws, target, probabilities, ticket, uniform),
    )


def run_backtest(
    verified: VerifiedHistory,
    config: BacktestConfig = BacktestConfig(),
    *,
    progress: Callable[[str], None] | None = None,
) -> BacktestResult:
    """Refit the full-input model and score a single ticket per eligible date."""
    if not isinstance(verified, VerifiedHistory):
        raise ValueError("Backtesting requires a verified history snapshot")
    draws = verified.history.draws
    inputs = prepare_replay(draws, config)
    split = split_replay(inputs, config)
    eligible = split.development + split.holdout

    forecasts = []
    for index, target in enumerate(eligible, 1):
        phase = "Development" if target.day < split.holdout_start else "Holdout"
        forecasts.append(replay_date(draws, inputs, target, config, variant=MODEL_NAME, phase=phase))
        if progress and (index == 1 or index % 25 == 0 or index == len(eligible)):
            progress(f"Scored {index}/{len(eligible)} eligible dates through {target.day}")
    return BacktestResult(inputs, split.holdout_start, MODEL_NAME, tuple(forecasts))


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
    return paired_holdout_intervals(result.forecasts, config)


def paired_holdout_intervals(
    forecasts: tuple[DateForecast, ...], config: BacktestConfig,
) -> list[tuple[str, float, float | None, float | None]]:
    """Bootstrap paired holdout deltas in contiguous blocks of whole dates."""
    deltas = []
    for forecast in forecasts:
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
    names = ("Brier minus fair", "Log loss minus fair", "Hits minus sampled uniform",
             "Hits minus expected uniform")
    return moving_block_intervals(deltas, names, config)


def moving_block_intervals(
    deltas: Sequence[tuple[float, ...]], names: tuple[str, ...], config: BacktestConfig,
) -> list[tuple[str, float, float | None, float | None]]:
    """Bootstrap dated totals whose first field is the draw count for that date."""
    if not deltas:
        return []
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
        (name, value / total, percentile(sample, 0.025), percentile(sample, 0.975))
        for name, value, sample in zip(names, observed, samples)
    ]
