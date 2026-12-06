"""Causal Bayesian overlap forecasts and exact fixed-size ticket probabilities."""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import date
from itertools import groupby, pairwise

from ilotto.history import DRAW_SIZE, NUMBERS, Draw, draw_numbers

THETA_GRID = (0.0, -0.025, 0.025, -0.05, 0.05, -0.10, 0.10, -0.20, 0.20, -0.40, 0.40)
THETA_PRIOR = (0.5, *((0.05,) * 10))
RESET_PROBABILITY = 1 / 250
FAIR_TICKET_COUNT = math.comb(NUMBERS, DRAW_SIZE)
REPEAT_COUNTS = tuple(
    math.comb(DRAW_SIZE, k) * math.comb(NUMBERS - DRAW_SIZE, DRAW_SIZE - k)
    for k in range(DRAW_SIZE + 1)
)
FAIR_OVERLAP = tuple(count / FAIR_TICKET_COUNT for count in REPEAT_COUNTS)


def _log_sum_exp(values: Iterable[float]) -> float:
    items = tuple(values)
    top = max(items)
    if top == -math.inf:
        return top
    return top + math.log(math.fsum(math.exp(value - top) for value in items))


def _log_add(left: float, right: float) -> float:
    high, low = max(left, right), min(left, right)
    if high == -math.inf:
        return high
    return high + math.log1p(math.exp(low - high))


def _log_normalize(values: tuple[float, ...]) -> tuple[float, ...]:
    partition = _log_sum_exp(values)
    return tuple(value - partition for value in values)


def log_overlap_law(theta: float) -> tuple[float, ...]:
    """Log probabilities of the exact hypergeometric law tilted by theta."""
    return _log_normalize(tuple(math.log(p) + theta * k for k, p in enumerate(FAIR_OVERLAP)))


_LOG_LAWS = tuple(log_overlap_law(theta) for theta in THETA_GRID)
_LOG_PRIOR = tuple(math.log(p) for p in THETA_PRIOR)


@dataclass(frozen=True, slots=True)
class OverlapForecast:
    day: date
    reference_day: date | None
    reference: tuple[int, ...] | None
    probabilities: tuple[float, ...]
    theta_probabilities: tuple[float, ...]


def replay_overlap(
    draws: tuple[Draw, ...], reset_probability: float = RESET_PROBABILITY,
) -> dict[date, OverlapForecast]:
    """Predict at the start of each date, then update from its completed draws."""
    if not 0 <= reset_probability < 1:
        raise ValueError("The per-date reset probability must lie in [0, 1)")
    if any((a.day, a.draw_id) >= (b.day, b.draw_id) for a, b in pairwise(draws)):
        raise ValueError("Overlap replay requires distinct draws in date and draw-ID order")
    log_reset = math.log(reset_probability) if reset_probability else -math.inf
    log_retain = math.log1p(-reset_probability)
    log_state = _LOG_PRIOR
    previous_day = None
    reference = None
    forecasts = {}
    for day, entries in groupby(draws, key=lambda draw: draw.day):
        predictive = _log_normalize(tuple(
            _log_add(log_retain + state, log_reset + prior)
            for state, prior in zip(log_state, _LOG_PRIOR, strict=True)
        ))
        probabilities = FAIR_OVERLAP if reference is None else tuple(
            math.exp(_log_sum_exp(state + law[k] for state, law in zip(
                predictive, _LOG_LAWS, strict=True,
            )))
            for k in range(DRAW_SIZE + 1)
        )
        forecasts[day] = OverlapForecast(
            day, previous_day, reference, probabilities,
            tuple(math.exp(weight) for weight in predictive),
        )
        completed = tuple(entries)
        if reference is None:
            log_state = predictive
        else:
            prior_numbers = set(reference)
            repeats = [len(prior_numbers.intersection(draw.numbers)) for draw in completed]
            log_state = _log_normalize(tuple(
                state + math.fsum(law[k] for k in repeats)
                for state, law in zip(predictive, _LOG_LAWS, strict=True)
            ))
        previous_day = day
        reference = completed[0].numbers if len(completed) == 1 else None
    return forecasts


def _prefix(log_weights: Sequence[float]) -> list[tuple[float, ...]]:
    coefficients = [(0.0, *((-math.inf,) * DRAW_SIZE))]
    for weight in log_weights:
        previous = coefficients[-1]
        coefficients.append((0.0, *(
            _log_add(previous[k], weight + previous[k - 1]) for k in range(1, DRAW_SIZE + 1)
        )))
    return coefficients


def _group(log_weights: tuple[float, ...]) -> tuple[tuple[float, ...], tuple[tuple[float, ...], ...]]:
    """Return log elementary coefficients and each label's inclusion by sample size."""
    size = len(log_weights)
    if len(set(log_weights)) == 1:
        coefficient = tuple(math.log(math.comb(size, k)) + k * log_weights[0]
                            for k in range(DRAW_SIZE + 1))
        inclusion = tuple(k / size for k in range(DRAW_SIZE + 1))
        return coefficient, (inclusion,) * size
    prefix = _prefix(log_weights)
    suffix = _prefix(log_weights[::-1])[::-1]
    coefficients = prefix[-1]
    inclusions = {}
    rows = []
    for i, weight in enumerate(log_weights):
        if weight not in inclusions:
            without = tuple(_log_sum_exp(
                prefix[i][j] + suffix[i + 1][k - 1 - j] for j in range(k)
            ) for k in range(1, DRAW_SIZE + 1))
            inclusions[weight] = (0.0, *(
                math.exp(min(0.0, weight + numerator - denominator))
                for numerator, denominator in zip(without, coefficients[1:], strict=True)
            ))
        rows.append(inclusions[weight])
    return coefficients, tuple(rows)


def _validate_overlap(probabilities: Sequence[float]) -> tuple[float, ...]:
    values = tuple(probabilities)
    if (
        len(values) != DRAW_SIZE + 1
        or any(not math.isfinite(p) or p <= 0 for p in values)
        or not math.isclose(math.fsum(values), 1.0, rel_tol=0, abs_tol=1e-12)
    ):
        raise ValueError("Expected seven positive repeat probabilities summing to one")
    return values


@dataclass(frozen=True, slots=True)
class TicketTerms:
    log_probability: float
    repeat_count: int | None
    repeat_log_loss: float | None
    within_repeat_log_loss: float | None


@dataclass(frozen=True, slots=True)
class OverlapTicketForecast:
    """An exact six-number distribution, optionally conditioned on overlap classes."""

    scores: tuple[float, ...]
    reference: tuple[int, ...] | None
    repeat_probabilities: tuple[float, ...] | None
    log_normalizers: tuple[float, ...]
    conditional_marginals: tuple[tuple[float, ...], ...]

    @classmethod
    def from_scores(
        cls, scores: Sequence[float], reference: Sequence[int] | None = None,
    ) -> "OverlapTicketForecast":
        weights = tuple(scores)
        if len(weights) != NUMBERS or not all(math.isfinite(value) for value in weights):
            raise ValueError("Expected 49 finite number scores")
        # A common offset cancels within any fixed-size class.
        center = max(weights)
        weights = tuple(value - center for value in weights)
        if reference is None:
            normalizers, conditional = _group(weights)
            return cls(weights, None, None, (normalizers[DRAW_SIZE],),
                       tuple((row[DRAW_SIZE],) for row in conditional))

        anchor = draw_numbers(list(reference))
        inside = set(anchor)
        outside = tuple(number for number in range(1, NUMBERS + 1) if number not in inside)
        inner_e, inner_inclusions = _group(tuple(weights[i - 1] for i in anchor))
        outer_e, outer_inclusions = _group(tuple(weights[i - 1] for i in outside))
        normalizers = tuple(inner + outer for inner, outer in zip(inner_e, outer_e[::-1], strict=True))
        marginals = dict(zip(anchor, inner_inclusions, strict=True))
        marginals.update((i, row[::-1]) for i, row in zip(outside, outer_inclusions, strict=True))
        implied = FAIR_OVERLAP if len(set(weights)) == 1 else tuple(
            math.exp(value) for value in _log_normalize(normalizers)
        )
        return cls(weights, anchor, implied, normalizers,
                   tuple(marginals[number] for number in range(1, NUMBERS + 1)))

    def with_overlap(self, probabilities: Sequence[float]) -> "OverlapTicketForecast":
        if self.reference is None:
            raise ValueError("An overlap forecast requires a unique reference draw")
        return replace(self, repeat_probabilities=_validate_overlap(probabilities))

    def ticket_terms(self, ticket: Sequence[int]) -> TicketTerms:
        numbers = draw_numbers(list(ticket))
        log_weight = math.fsum(self.scores[number - 1] for number in numbers)
        if self.reference is None or self.repeat_probabilities is None:
            return TicketTerms(log_weight - self.log_normalizers[0], None, None, None)
        k = len(set(self.reference).intersection(numbers))
        log_class = math.log(self.repeat_probabilities[k])
        log_within = log_weight - self.log_normalizers[k]
        return TicketTerms(log_class + log_within, k, -log_class, -log_within)

    def log_probability(self, ticket: Sequence[int]) -> float:
        return self.ticket_terms(ticket).log_probability

    def inclusion_probabilities(self) -> tuple[float, ...]:
        masses = self.repeat_probabilities if self.repeat_probabilities is not None else (1.0,)
        return tuple(
            math.fsum(p * included for p, included in zip(masses, row, strict=True))
            for row in self.conditional_marginals
        )
