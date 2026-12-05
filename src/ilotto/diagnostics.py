"""Occurrence-study diagnostics and a joint fair-history simulation."""

import math
from bisect import bisect_right
from collections import Counter
from itertools import accumulate, groupby
from statistics import fmean

import torch
from torch import Tensor

from ilotto.artifacts import Cell, Table
from ilotto.backtest import FAIR_HIT_DISTRIBUTION, percentile
from ilotto.features import HALF_LIFE, FeatureHistory, rolling_counts
from ilotto.history import DRAW_SIZE, FAIR_PROBABILITY, NUMBERS, Draw

Q = 1 - FAIR_PROBABILITY
PAIR_PROBABILITY = DRAW_SIZE * (DRAW_SIZE - 1) / (NUMBERS * (NUMBERS - 1))
AUDIT_SIMULATIONS = 2_000
AUDIT_SEED_OFFSET = 30_007
_AGE_BANDS = ("0", "1-3", "4-7", "8-14", "15-29", "30+", "Unseen")
_AGE_BOUNDARIES = (1, 4, 8, 15, 30)


def _binomial(n: int, k: int, probability: float) -> float:
    coefficient = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return math.exp(coefficient + k * math.log(probability) + (n - k) * math.log1p(-probability))


def _tails(size: int, probability: float) -> list[tuple[float, float]]:
    mass = [_binomial(size, count, probability) for count in range(size + 1)]
    upper = list(accumulate(reversed(mass)))[::-1]
    return [(min(1.0, a), min(1.0, b)) for a, b in zip(accumulate(mass), upper)]


def gap_survival(
    completed: list[int], open_ages: list[int]
) -> list[tuple[int, int, int, int, float, float]]:
    """Estimate P(G > g), counting at-age censoring after events at g."""
    events = Counter(completed)
    censored = Counter(open_ages)
    remaining = len(completed) + len(open_ages)
    survival = 1.0
    result = [(0, remaining, 0, censored[0], survival, 1.0)]
    remaining -= censored[0]
    for age in range(1, max([*completed, *open_ages], default=0) + 1):
        hits = events[age]
        survival *= 1 - hits / remaining
        result.append((age, remaining, hits, censored[age], survival, Q**age))
        remaining -= hits + censored[age]
    return result


def _longest_streak(bits: list[int], value: int) -> int:
    return max((sum(1 for _ in run) for bit, run in groupby(bits) if bit == value), default=0)


def _number_tables(draws: tuple[Draw, ...], features: FeatureHistory) -> list[Table]:
    size = len(draws)
    last_key = draws[-1].key
    history_tails = _tails(size, FAIR_PROBABILITY)
    windows = features.windows
    counts = [row[-1].tolist() for row in features.counts]
    window_tails = [_tails(window, FAIR_PROBABILITY) for window in windows]
    number_stats: list[tuple[Cell, ...]] = []
    gaps: list[tuple[Cell, ...]] = []
    survival: list[tuple[Cell, ...]] = []
    all_completed: list[int] = []
    all_open: list[int] = []
    for index, observed in enumerate(features.hits.T.tolist()):
        bits = [int(hit) for hit in observed]
        label = index + 1
        positions = [position for position, hit in enumerate(bits) if hit]
        completed = [b - a for a, b in zip(positions, positions[1:])]
        age = size - 1 - positions[-1] if positions else None
        for a, b in zip(positions, positions[1:]):
            gaps.append((label, "Completed", draws[a].key, draws[b].key, b - a, b - a - 1, None))
        if positions:
            gaps.append((label, "Open", draws[positions[-1]].key, last_key, None, None, age))
            open_ages = [age]
            survival.extend((label, *row) for row in gap_survival(completed, open_ages))
            all_open.extend(open_ages)
        all_completed.extend(completed)

        count = len(positions)
        expected = size * FAIR_PROBABILITY
        z = (count - expected) / math.sqrt(expected * Q)
        latest = []
        for window, window_counts, tails in zip(windows, counts, window_tails):
            recent = int(window_counts[index])
            latest.extend((recent, recent / window, *tails[recent]) if size >= window
                          else (None, None, None, None))
        number_stats.append((
            label, count, count / size, FAIR_PROBABILITY, expected, z, *history_tails[count],
            *latest, age, size if age is None else None, Q**age if age is not None else None,
            2 ** (-age / HALF_LIFE) if age is not None else None, float(features.ewma[-1, index]),
            draws[positions[-1]].key if positions else None,
            len(completed), percentile(completed, 0.5), percentile(completed, 0.90),
            percentile(completed, 0.95), max(completed, default=None), age,
            _longest_streak(bits, 0), _longest_streak(bits, 1),
        ))
    survival.extend(("All numbers", *row) for row in gap_survival(all_completed, all_open))
    window_columns = tuple(
        title for window in windows for title in (
            f"Count {window}", f"Frequency {window}", f"Lower tail {window}", f"Upper tail {window}",
        )
    )
    formats = {
        **{heading: "0.00%" for heading in ("Draw frequency", "Fair frequency", "Age tail",
                                           "Last-hit freshness", "EWMA")},
        **{heading: "0.00E+00" for heading in ("Lower tail", "Upper tail") + tuple(
            col for col in window_columns if "tail" in col
        )},
        **{f"Frequency {window}": "0.00%" for window in windows},
        "Expected count": "0.00",
        "Count z-score": "0.000",
    }
    return [
        Table("Number Stats", "Occurrence statistics by number", (
            "Number", "Count", "Draw frequency", "Fair frequency", "Expected count", "Count z-score",
            "Lower tail", "Upper tail", *window_columns, "Age", "Unseen age lower bound",
            "Age tail", "Last-hit freshness", "EWMA", "Last hit draw", "Completed gaps",
            "Median gap", "90th pct gap", "95th pct gap", "Longest completed gap", "Open age",
            "Longest absence", "Longest hit streak",
        ), number_stats, formats, "Frequencies are per draw. Gap distances and ages are measured in draws."),
        Table("Gap Intervals", "Completed and open inter-hit intervals", (
            "Number", "Status", "Start draw", "End or last draw", "Completed distance",
            "Interior misses", "Open age",
        ), gaps, note="Completed distances exclude the span before each number's first recorded hit."),
        Table("Gap Survival", "Inter-hit survival with right censoring", (
            "Number", "Gap threshold", "At risk", "Completed gaps", "Censored intervals",
            "Observed survival", "Fair survival",
        ), survival, {"Observed survival": "0.00%", "Fair survival": "0.00%"},
              "Survival at threshold g estimates the chance that the next hit takes more than g draws."),
    ]


def _time_blocks(draws: tuple[Draw, ...], hits: Tensor) -> list[Table]:
    rows: list[tuple[Cell, ...]] = []
    distributions: list[tuple[Cell, ...]] = []
    for window in (20, 50):
        blocks = len(draws) // window
        counts = hits[:blocks * window].reshape(blocks, window, NUMBERS).sum(dim=1).int().tolist()
        for block, count in enumerate(counts):
            start = block * window
            rows.extend(
                (window, block + 1, draws[start].key, draws[start + window - 1].key, index + 1,
                 observed, observed / window, window * FAIR_PROBABILITY)
                for index, observed in enumerate(count)
            )
        for index in range(NUMBERS):
            observed = Counter(count[index] for count in counts)
            for tally in range(window + 1):
                expected = _binomial(window, tally, FAIR_PROBABILITY)
                distributions.append((window, index + 1, tally, observed[tally], blocks * expected, expected))
    return [
        Table("Time Blocks", "Hit frequencies in completed time blocks", (
            "Window draws", "Block", "First draw", "Last draw", "Number", "Hit count",
            "Draw frequency", "Fair count",
        ), rows, {"Draw frequency": "0.00%", "Fair count": "0.00"},
              "Blocks start at the first verified draw. Comparisons use complete blocks."),
        Table("Block Distribution", "Observed and fair block-count distributions", (
            "Window draws", "Number", "Hit count", "Observed blocks", "Expected blocks",
            "Fair probability",
        ), distributions, {"Fair probability": "0.00%", "Expected blocks": "0.000"}),
    ]


def _age_rates(draws: tuple[Draw, ...], features: FeatureHistory) -> Table:
    counts = [[[0, 0] for _ in _AGE_BANDS] for _ in range(NUMBERS)]
    ages, unseen = features.ages.tolist(), features.unseen.tolist()
    offset = 0
    for _, entries in groupby(draws, key=lambda draw: draw.day):
        targets = tuple(entries)
        if offset:
            cutoff = offset - 1
            for index, (age, unknown) in enumerate(zip(ages[cutoff], unseen[cutoff])):
                band = len(_AGE_BANDS) - 1 if unknown else bisect_right(_AGE_BOUNDARIES, age)
                entry = counts[index][band]
                entry[0] += len(targets)
                entry[1] += sum(index + 1 in draw.numbers for draw in targets)
        offset += len(targets)
    pooled = [
        (sum(number[band][0] for number in counts), sum(number[band][1] for number in counts))
        for band in range(len(_AGE_BANDS))
    ]
    rows = [
        (number, band, opportunities, hits, hits / opportunities if opportunities else None, FAIR_PROBABILITY)
        for number, number_counts in [("All numbers", pooled), *enumerate(counts, 1)]
        for band, (opportunities, hits) in zip(_AGE_BANDS, number_counts)
    ]
    return Table("Age Hit Rates", "Observed next-draw hit rates by age", (
        "Number", "Age band", "Eligible draws", "Hits", "Hit rate", "Fair hit rate",
    ), rows, {"Hit rate": "0.00%", "Fair hit rate": "0.00%"},
        "Ages are measured at the start of the target date. Both outcomes on a shared date use that age.")


def _dependence(hits: Tensor) -> Table:
    rows = []
    for number, bits in enumerate(hits.T.tolist(), 1):
        for lag in (1, 2, 5, 10):
            if lag >= len(bits):
                continue
            past, following = bits[:-lag], bits[lag:]
            mean_past, mean_following = fmean(past), fmean(following)
            left = [value - mean_past for value in past]
            right = [value - mean_following for value in following]
            variance = sum(value * value for value in left) * sum(value * value for value in right)
            correlation = sum(x*y for x, y in zip(left, right)) / math.sqrt(variance) if variance else None
            after_hit = int(sum(past))
            after_miss = len(past) - after_hit
            hit_to_hit = int(sum(x*y for x, y in zip(past, following)))
            miss_to_hit = int(sum(following)) - hit_to_hit
            rows.append((
                number, lag, correlation, 0, after_hit, hit_to_hit,
                hit_to_hit / after_hit if after_hit else None, after_miss, miss_to_hit,
                miss_to_hit / after_miss if after_miss else None, FAIR_PROBABILITY,
            ))
    return Table("Dependence", "Lagged occurrences and transition rates", (
        "Number", "Lag draws", "Correlation", "Fair correlation", "After hit draws", "After hit hits",
        "After hit rate", "After miss draws", "After miss hits", "After miss rate", "Fair rate",
    ), rows, {"Correlation": "0.000", "After hit rate": "0.00%", "After miss rate": "0.00%",
              "Fair rate": "0.00%"})


def _pairs_and_overlap(draws: tuple[Draw, ...], hits: Tensor) -> list[Table]:
    size = len(draws)
    cooccurrence = (hits.T @ hits).int().tolist()
    expected = size * PAIR_PROBABILITY
    deviation = math.sqrt(expected * (1 - PAIR_PROBABILITY))
    tails = _tails(size, PAIR_PROBABILITY)
    pairs = [
        (first + 1, second + 1, count, count / size, PAIR_PROBABILITY, expected,
         (count - expected) / deviation, *tails[count])
        for first in range(NUMBERS)
        for second, count in enumerate(cooccurrence[first])
        if first < second
    ]
    overlaps = [
        (previous.key, current.key, len(set(previous.numbers).intersection(current.numbers)))
        for previous, current in zip(draws, draws[1:])
    ]
    histogram = Counter(hits for _, _, hits in overlaps)
    overlap_distribution = [
        (count, histogram[count], probability * len(overlaps), probability)
        for count, probability in enumerate(FAIR_HIT_DISTRIBUTION)
    ]
    return [
        Table("Pair Counts", "All 1,176 number pairs", (
            "First number", "Second number", "Count", "Draw frequency", "Fair frequency",
            "Expected count", "Count z-score", "Lower tail", "Upper tail",
        ), pairs, {"Draw frequency": "0.00%", "Fair frequency": "0.00%", "Expected count": "0.00",
                   "Count z-score": "0.000", "Lower tail": "0.00E+00", "Upper tail": "0.00E+00"},
              "Exact binomial tails describe individual pairs. The Audit tab reports the joint comparison."),
        Table("Draw Overlap", "Number overlap between consecutive draws", (
            "Earlier draw", "Later draw", "Repeated numbers",
        ), overlaps),
        Table("Overlap Distribution", "Observed and fair consecutive-draw overlap", (
            "Repeated numbers", "Observed pairs of draws", "Expected pairs of draws", "Fair probability",
        ), overlap_distribution, {"Fair probability": "0.00000%", "Expected pairs of draws": "0.000000"}),
    ]


def _scan(hits: Tensor, windows: tuple[int, int], pairs: Tensor) -> Tensor:
    size = hits.shape[1]
    count_mean = size * FAIR_PROBABILITY
    maxima = [
        ((hits.sum(dim=1) - count_mean).abs() / math.sqrt(count_mean * Q)).amax(dim=1)
    ]
    for window in windows:
        counts = rolling_counts(hits, window)[:, window - 1:, :]
        expected = window * FAIR_PROBABILITY
        maxima.append(((counts - expected).abs() / math.sqrt(expected * Q)).amax(dim=(1, 2)))
    pair_counts = (hits.transpose(1, 2) @ hits)[:, pairs[0], pairs[1]]
    expected = size * PAIR_PROBABILITY
    maxima.append(
        ((pair_counts - expected).abs() / math.sqrt(expected * (1 - PAIR_PROBABILITY))).amax(dim=1)
    )
    maxima.append(torch.stack(maxima).amax(dim=0))
    return torch.stack(maxima, dim=1)


def fair_audit(
    features: FeatureHistory, seed: int, simulations: int = AUDIT_SIMULATIONS
) -> list[Table]:
    """Run the same simultaneous count scan on matched fair histories."""
    if simulations < 1:
        raise ValueError("At least one fair history is required")
    hits = features.hits
    size = len(hits)
    pairs = torch.triu_indices(NUMBERS, NUMBERS, 1)
    observed = _scan(hits.unsqueeze(0), features.windows, pairs)[0].tolist()
    generator = torch.Generator().manual_seed(seed)
    sampled = []
    for start in range(0, simulations, 16):
        batch = min(16, simulations - start)
        fair = torch.ones(batch * size, NUMBERS, dtype=torch.float32)
        chosen = torch.multinomial(fair, DRAW_SIZE, replacement=False, generator=generator)
        fair.zero_().scatter_(1, chosen, 1)
        sampled.extend(_scan(fair.reshape(batch, size, NUMBERS), features.windows, pairs).tolist())
    names = ("Full-history counts", *(f"Rolling {w}-draw counts" for w in features.windows),
             "Full-history pairs", "Joint maximum")
    overview = []
    for name, actual, simulated in zip(names, observed, zip(*sampled)):
        simulations_at_least_observed = sum(value >= actual for value in simulated)
        p_value = (1 + simulations_at_least_observed) / (simulations + 1) if name == "Joint maximum" else None
        overview.append((name, actual, percentile(list(simulated), 0.95), simulations_at_least_observed,
                         simulations, seed, p_value))
    return [
        Table("Audit", "Joint fair-history count audit", (
            "Scan", "Observed max abs z", "Fair 95th pct", "Simulations at or above observed",
            "Simulations", "Seed", "Global Monte Carlo p",
        ), overview, {"Observed max abs z": "0.000", "Fair 95th pct": "0.000",
                      "Global Monte Carlo p": "0.0000"},
              "Each fair history has the same number of draws, each with six distinct uniform numbers."),
        Table("Audit Simulations", "Maximum standardized deviations by simulation", (
            "Simulation", *names,
        ), [(index, *values) for index, values in enumerate(sampled, 1)],
              {name: "0.000" for name in names}),
    ]


def occurrence_tables(draws: tuple[Draw, ...], features: FeatureHistory, seed: int) -> list[Table]:
    return [
        *_number_tables(draws, features), _age_rates(draws, features),
        *_time_blocks(draws, features.hits), _dependence(features.hits),
        *_pairs_and_overlap(draws, features.hits), *fair_audit(features, seed + AUDIT_SEED_OFFSET),
    ]
