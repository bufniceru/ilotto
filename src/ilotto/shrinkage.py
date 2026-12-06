"""Fit and score mixtures that preserve the seven overlap masses."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from statistics import fmean

from ilotto.history import DRAW_SIZE, NUMBERS
from ilotto.joint import top_ticket
from ilotto.overlap import (
    OverlapForecast, OverlapTicketForecast, TicketTerms, _log_add,
)


@dataclass(frozen=True, slots=True)
class WeightFit:
    weight: float
    slope_at_zero: float
    mean_log_gain: float


def fit_blend_weight(log_ratios: Sequence[float]) -> WeightFit:
    """Maximize mean log gain in the one-dimensional probability mixture."""
    if not log_ratios or not all(math.isfinite(value) for value in log_ratios):
        raise ValueError("Blend fitting requires a nonempty set of finite conditional log ratios")
    offsets = tuple(math.expm1(value) for value in log_ratios)
    slope = fmean(offsets)
    if slope <= 0:
        return WeightFit(0.0, slope, 0.0)

    def derivative(weight: float) -> float:
        if weight == 1:
            return fmean(-math.expm1(-value) for value in log_ratios)
        return fmean(offset / (1 + weight * offset) for offset in offsets)

    if derivative(1) >= 0:
        return WeightFit(1.0, slope, fmean(log_ratios))
    low, high = 0.0, 1.0
    for _ in range(60):
        middle = (low + high) / 2
        if derivative(middle) > 0:
            low = middle
        else:
            high = middle
    weight = (low + high) / 2
    return WeightFit(weight, slope, fmean(math.log1p(weight * offset) for offset in offsets))


@dataclass(frozen=True, slots=True)
class BlendForecast:
    """Standalone overlap plus a calibrated conditional LSTM ranking."""

    baseline: OverlapTicketForecast
    conditional: OverlapTicketForecast
    weight: float

    @classmethod
    def from_scores(
        cls, number_scores: Sequence[float], overlap: OverlapForecast, weight: float,
    ) -> "BlendForecast":
        if not math.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError("The occurrence blend weight must be between zero and one")
        base = OverlapTicketForecast.from_scores((0.0,) * NUMBERS, overlap.reference)
        if overlap.reference is None:
            return cls(base, base, weight)
        return cls(
            base.with_overlap(overlap.probabilities),
            OverlapTicketForecast.from_scores(number_scores, overlap.reference).with_overlap(
                overlap.probabilities,
            ),
            weight,
        )

    @property
    def reference(self) -> tuple[int, ...] | None:
        return self.baseline.reference

    @property
    def repeat_probabilities(self) -> tuple[float, ...] | None:
        return self.baseline.repeat_probabilities

    def ticket_terms(self, ticket: Sequence[int]) -> TicketTerms:
        base = self.baseline.ticket_terms(ticket)
        if self.weight == 0 or self.reference is None:
            return base
        conditional = self.conditional.ticket_terms(ticket)
        if self.weight == 1:
            return conditional
        if base.repeat_log_loss is None:
            raise ValueError("A blended ticket requires an overlap class")
        log_prob = _log_add(
            math.log1p(-self.weight) + base.log_probability,
            math.log(self.weight) + conditional.log_probability,
        )
        return TicketTerms(log_prob, base.repeat_count, base.repeat_log_loss,
                           -log_prob - base.repeat_log_loss)

    def log_probability(self, ticket: Sequence[int]) -> float:
        return self.ticket_terms(ticket).log_probability

    def inclusion_probabilities(self) -> tuple[float, ...]:
        baseline = self.baseline.inclusion_probabilities()
        if self.weight == 0 or self.reference is None:
            return baseline
        conditional = self.conditional.inclusion_probabilities()
        if self.weight == 1:
            return conditional
        return tuple(
            math.fsum(((1 - self.weight) * a, self.weight * b))
            for a, b in zip(baseline, conditional, strict=True)
        )

    def suggested_ticket(self) -> tuple[int, ...]:
        if self.weight in (0, 1) or self.reference is None:
            return top_ticket(self.inclusion_probabilities())
        baseline = self.baseline.inclusion_probabilities()
        conditional = self.conditional.inclusion_probabilities()
        # Compare the exact mixture of the stored components. An arbitrarily
        # small positive weight still orders equal base marginals by the ranking.
        weight = Fraction(self.weight)
        mixture = [
            (1 - weight) * Fraction(a) + weight * Fraction(b)
            for a, b in zip(baseline, conditional, strict=True)
        ]
        ranking = sorted(range(NUMBERS), key=lambda index: (-mixture[index], index))
        return tuple(sorted(index + 1 for index in ranking[:DRAW_SIZE]))
