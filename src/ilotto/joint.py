"""Exact joint probabilities for six-number tickets with local clustering."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

import torch
from torch import Tensor
from torch.nn.functional import pad

from ilotto.geometry import choose
from ilotto.history import DRAW_SIZE, NUMBERS, draw_numbers

SHORT_GAP = 2
SPAN_BANDS = ((5, 30), (31, 40), (41, 48))
FAIR_TICKET_COUNT = math.comb(NUMBERS, DRAW_SIZE)


def _fair_class_counts() -> tuple[int, ...]:
    counts = []
    for lower, upper in SPAN_BANDS:
        spans = range(lower, upper + 1)
        total = sum((NUMBERS - span) * choose(span - 1, DRAW_SIZE - 2) for span in spans)
        long_gaps = sum(
            (NUMBERS - span) * choose(span - 1 - SHORT_GAP * (DRAW_SIZE - 1), DRAW_SIZE - 2)
            for span in spans
        )
        counts.extend((long_gaps, total - long_gaps))
    return tuple(counts)


FAIR_CLASS_COUNTS = _fair_class_counts()
FAIR_CLASS_PROBABILITIES = tuple(count / FAIR_TICKET_COUNT for count in FAIR_CLASS_COUNTS)


def ticket_shape(numbers: tuple[int, ...]) -> tuple[int, tuple[bool, ...]]:
    """Return the class and local-neighbor mask of a validated sorted ticket."""
    short = tuple(right - left <= SHORT_GAP for left, right in pairwise(numbers))
    neighbors = tuple(
        previous or following
        for previous, following in zip((False, *short), (*short, False), strict=True)
    )
    span = numbers[-1] - numbers[0]
    band = sum(span > upper for _, upper in SPAN_BANDS)
    return 2 * band + int(any(short)), neighbors


def ticket_log_weight(selected: Tensor, neighbors: Tensor, beta: float, gamma: float) -> Tensor:
    """Compute each ticket's occurrence and clustering terms on the last axis."""
    return selected.sum(-1) + beta * neighbors.sum(-1) + gamma * (selected * neighbors).sum(-1)


@lru_cache(maxsize=8)
def _span_masks(size: int, device: torch.device) -> Tensor:
    labels = torch.arange(size, device=device)
    span = labels[None, :] - labels[:, None]
    return torch.stack([(span >= lower) & (span <= upper) for lower, upper in SPAN_BANDS])


def class_masses(
    scores: Tensor, beta: float = 0, gamma: float = 0, *, offsets: Tensor | None = None,
) -> Tensor:
    """Sum exponential ticket weights by shape over one or more number-score vectors."""
    scores = scores.to(torch.float64)
    size = scores.shape[-1]
    if not DRAW_SIZE <= size <= NUMBERS:
        raise ValueError("A score vector must contain between six and 49 labels")
    weights = (scores if offsets is None else scores + offsets).exp()
    cluster = (beta + gamma * scores).exp().unsqueeze(-2)
    ending_weight = weights.unsqueeze(-2)

    # States over (first, last). Resolve the last label's cluster term
    # when the next gap is known, or when the ticket ends.
    no_short = torch.diag_embed(weights)
    earlier_short = torch.zeros_like(no_short)
    last_short = torch.zeros_like(no_short)
    first_long_gap = SHORT_GAP + 1
    for _ in range(DRAW_SIZE - 1):
        long_after_clear = no_short.cumsum(-1)[..., :-first_long_gap]
        long_after_short = (earlier_short + last_short * cluster).cumsum(-1)[..., :-first_long_gap]
        short_predecessors = (no_short + earlier_short + last_short) * cluster
        no_short = pad(long_after_clear, (first_long_gap, 0)) * ending_weight
        earlier_short = pad(long_after_short, (first_long_gap, 0)) * ending_weight
        last_short = sum(
            pad(short_predecessors[..., :-gap], (gap, 0))
            for gap in range(1, first_long_gap)
        ) * ending_weight

    masks = _span_masks(size, scores.device).flatten(1).to(scores.dtype).T
    clear_mass = no_short.flatten(-2) @ masks
    short_mass = (earlier_short + last_short * cluster).flatten(-2) @ masks
    return torch.stack((clear_mass, short_mass), dim=-1).flatten(-2)


def occurrence_log_partition(scores: Tensor) -> Tensor:
    """Return the log of the degree-six elementary symmetric coefficient."""
    scores = scores.to(torch.float64)
    coeff = scores.new_zeros((*scores.shape[:-1], DRAW_SIZE + 1))
    coeff[..., 0] = 1
    for weight in scores.exp().unbind(-1):
        coeff = coeff + pad(weight.unsqueeze(-1) * coeff[..., :-1], (1, 0))
    return coeff[..., -1].log()


@dataclass(frozen=True, slots=True)
class JointDistribution:
    shape_probabilities: Tensor
    log_class_masses: Tensor
    marginals: Tensor


def joint_distribution(
    scores: Tensor, shape: Tensor | None = None, beta: float = 0, gamma: float = 0,
) -> JointDistribution:
    """Return shape mass, log normalizers, and exact ordered marginals."""
    with torch.inference_mode(False), torch.enable_grad():
        scores = scores.detach().clone().to(torch.float64)
        offsets = torch.zeros_like(scores, requires_grad=True)
        masses = class_masses(scores, beta, gamma, offsets=offsets)
        if not torch.isfinite(masses).all() or not (masses.sum(-1) > 0).all():
            raise ValueError("Ticket normalizers require finite, nonzero weight")
        probabilities = (
            masses.detach() / masses.detach().sum(-1, keepdim=True)
            if shape is None else shape.detach().clone().to(masses)
        )
        if (
            probabilities.shape != masses.shape or not torch.isfinite(probabilities).all()
            or (probabilities < 0).any() or ((probabilities > 0) & (masses <= 0)).any()
            or not torch.allclose(
                probabilities.sum(-1), torch.ones_like(probabilities.sum(-1)), atol=1e-12, rtol=0,
            )
        ):
            raise ValueError("Shape masses must sum to one on the supported ticket classes")
        positive = masses > 0
        log_masses = masses.masked_fill(~positive, 1).log()
        (marginals,) = torch.autograd.grad((probabilities * log_masses).sum(), offsets)
    return JointDistribution(
        probabilities, log_masses.detach().masked_fill(~positive, -torch.inf), marginals,
    )


def top_ticket(marginals: Sequence[float]) -> tuple[int, ...]:
    """Maximize expected matches with deterministic tie breaking."""
    ranking = sorted(range(1, NUMBERS + 1), key=lambda number: (-marginals[number - 1], number))
    return tuple(sorted(ranking[:DRAW_SIZE]))


@dataclass(frozen=True, slots=True)
class JointForecast:
    """A normalized forecast over unordered Romanian Lotto 6/49 tickets."""

    scores: Tensor
    distribution: JointDistribution
    beta: float = 0
    gamma: float = 0

    @classmethod
    def from_scores(
        cls, scores: Tensor, shape: Tensor | None = None, beta: float = 0, gamma: float = 0,
    ) -> "JointForecast":
        if scores.shape != (NUMBERS,) or not torch.isfinite(scores).all():
            raise ValueError("Expected 49 finite number scores")
        scores = scores.detach().clone().to(torch.float64)
        return cls(scores, joint_distribution(scores, shape, beta, gamma), beta, gamma)

    def log_probability(self, ticket: Sequence[int]) -> float:
        numbers = draw_numbers(list(ticket))
        category, neighbors = ticket_shape(numbers)
        labels = [number - 1 for number in numbers]
        log_weight = ticket_log_weight(
            self.scores[labels], torch.tensor(neighbors, device=self.scores.device),
            self.beta, self.gamma,
        )
        return (
            self.distribution.shape_probabilities[category].log() + log_weight
            - self.distribution.log_class_masses[category]
        ).item()

    def inclusion_probabilities(self) -> tuple[float, ...]:
        return tuple(self.distribution.marginals.tolist())

    def suggested_ticket(self) -> tuple[int, ...]:
        return top_ticket(self.inclusion_probabilities())
