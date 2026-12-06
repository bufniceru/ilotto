"""Expanding-window LSTM replay with one exclusive cutoff per draw date."""

import math
import random
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from itertools import groupby, pairwise
from statistics import fmean
from time import perf_counter

import torch
from torch import Tensor
from torch.nn import functional as F

from ilotto.features import FEATURE_SETS, OCCURRENCE, build_feature_sets
from ilotto.freshness import WINDOWS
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
BASE_SEEDS = (42, 104729, 130363)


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
    seeds: tuple[int, ...] = BASE_SEEDS
    threads: int = 4
    bootstrap_samples: int = 2_000
    bootstrap_block_dates: int = 10

    def __post_init__(self) -> None:
        counts = (
            self.sequence_length, self.min_train_targets, self.hidden_size, self.num_layers,
            self.epochs, self.batch_size, self.threads, self.bootstrap_samples, self.bootstrap_block_dates,
        )
        if any(type(value) is not int or value < 1 for value in counts):
            raise ValueError("Backtest lengths and counts must be positive")
        if not 1 <= self.windows[0] < self.windows[1]:
            raise ValueError("Freshness requires two positive, increasing windows")
        if not 0 < self.holdout_fraction < 1:
            raise ValueError("Holdout fraction must be between zero and one")
        if not self.seeds or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in self.seeds):
            raise ValueError("Base seeds must be unsigned 32-bit integers")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Base seeds must be distinct")


@dataclass(frozen=True, slots=True)
class ReplayDate:
    day: date
    start: int
    stop: int
    train_count: int
    window_start: int | None


@dataclass(frozen=True, slots=True)
class ReplayInputs:
    dates: tuple[ReplayDate, ...]
    windows: dict[str, Tensor]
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
    probabilities: tuple[float, ...]
    ticket: tuple[int, ...]
    uniform_ticket: tuple[int, ...]
    base_seed: int
    seed: int
    uniform_seed: int
    fit_seconds: float
    scores: tuple[DrawScore, ...]


@dataclass(frozen=True, slots=True)
class BacktestResult:
    targets: tuple[ReplayDate, ...]
    forecasts: tuple[DateForecast, ...]


def replay_periods(
    draws: tuple[Draw, ...], config: BacktestConfig,
) -> tuple[tuple[date, date], tuple[date, date]]:
    """Reserve two consecutive equal-sized date blocks for calibration and evaluation."""
    dates = tuple(dict.fromkeys(draw.day for draw in draws))
    count = math.ceil(len(dates) * config.holdout_fraction)
    if not count or len(dates) <= 2 * count:
        raise ValueError("History requires earlier dates before calibration and evaluation")
    return (dates[-2 * count], dates[-count - 1]), (dates[-count], dates[-1])


def prepare_replay(draws: tuple[Draw, ...], config: BacktestConfig) -> ReplayInputs:
    length = config.sequence_length
    if len(draws) < config.windows[1] + length:
        raise ValueError("History is too short for a complete feature sequence and target")
    if any((left.day, left.draw_id) >= (right.day, right.draw_id) for left, right in pairwise(draws)):
        raise ValueError("Replay draws must have unique keys in date and draw-ID order")
    features = build_feature_sets(draws, config.windows)
    windows = {
        name: rows.unfold(0, length, 1).transpose(1, 2)
        for name, rows in features.items()
    }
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
    window_lookup = torch.tensor(window_indices, dtype=torch.long)
    training = {
        name: samples.index_select(0, window_lookup).contiguous()
        for name, samples in windows.items()
    }
    return ReplayInputs(tuple(dates), windows, training, features[OCCURRENCE][target_indices])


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
    inputs: ReplayInputs, target: ReplayDate, variant: str, config: BacktestConfig,
    base_seed: int,
) -> tuple[tuple[float, ...], int, float]:
    """Fit fresh weights against the training prefix and score the pre-date sequence."""
    if target.window_start is None or target.train_count < config.min_train_targets:
        raise ValueError(f"{target.day}: insufficient eligible history")
    started = perf_counter()
    seed = base_seed + target.day.toordinal()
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
            window = inputs.windows[variant][target.window_start].unsqueeze(0).contiguous()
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


def configure_cpu(threads: int) -> None:
    """Set the CPU settings in a fresh replay process."""
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def _replay_seed(
    draws: tuple[Draw, ...],
    config: BacktestConfig,
    base_seed: int,
    progress: Callable[[str], None] | None,
    period: tuple[date, date],
) -> BacktestResult:
    inputs = prepare_replay(draws, config)
    targets = tuple(target for target in inputs.dates if period[0] <= target.day <= period[1])
    if not targets or any(
        target.window_start is None or target.train_count < config.min_train_targets
        for target in targets
    ):
        raise ValueError("Each scored date requires a complete window and enough earlier targets")
    forecasts = []
    for index, target in enumerate(targets, 1):
        uniform_seed = base_seed * 1_000_003 + target.day.toordinal()
        uniform_rng = random.Random(uniform_seed)
        uniform = tuple(sorted(uniform_rng.sample(range(1, NUMBERS + 1), DRAW_SIZE)))
        for variant in FEATURE_SETS:
            probabilities, seed, seconds = fit_on_date(inputs, target, variant, config, base_seed)
            ticket = tuple(sorted(sorted(
                range(1, NUMBERS + 1), key=lambda number: (-probabilities[number - 1], number),
            )[:DRAW_SIZE]))
            scores = _score(draws, target, probabilities, ticket, uniform)
            forecasts.append(DateForecast(
                target, variant, probabilities, ticket, uniform, base_seed, seed,
                uniform_seed, seconds, scores,
            ))
        if progress and (index == 1 or index % 10 == 0 or index == len(targets)):
            progress(f"Seed {base_seed}: scored {index}/{len(targets)} dates through {target.day}")
    return BacktestResult(targets, tuple(forecasts))


def run_backtest(
    verified: VerifiedHistory,
    config: BacktestConfig = BacktestConfig(),
    *,
    period: tuple[date, date] | None = None,
    workers: int = 1,
    progress: Callable[[str], None] | None = None,
) -> BacktestResult:
    """Fit the branch controls on the chosen dates for every base seed."""
    if not isinstance(verified, VerifiedHistory):
        raise ValueError("Backtesting requires a verified history snapshot")
    if type(workers) is not int or not 1 <= workers <= len(config.seeds):
        raise ValueError("Worker count must be between one and the number of base seeds")
    draws = verified.history.draws
    if period is None:
        _, period = replay_periods(draws, config)
    if workers == 1:
        results = [_replay_seed(draws, config, seed, progress, period) for seed in config.seeds]
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=configure_cpu, initargs=(config.threads,),
        ) as executor:
            submitted = {
                executor.submit(_replay_seed, draws, config, seed, progress, period): seed
                for seed in config.seeds
            }
            finished = {submitted[future]: future.result() for future in as_completed(submitted)}
        results = [finished[seed] for seed in config.seeds]
    targets = results[0].targets
    if any(result.targets != targets for result in results):
        raise ValueError("Replay dates differ across base seeds")
    return BacktestResult(targets, tuple(forecast for result in results for forecast in result.forecasts))
