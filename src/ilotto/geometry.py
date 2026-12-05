"""Linear draw geometry and exact fair-draw reference distributions."""

import math
from dataclasses import dataclass
from functools import cache
from itertools import combinations, pairwise
from statistics import fmean, variance

from ilotto.history import DRAW_SIZE, NUMBERS, Draw

RADII = (1, 2, 3, 5)
MAX_DISTANCE = NUMBERS - 1
SET_COUNT = math.comb(NUMBERS, DRAW_SIZE)
RANK_MEANS = tuple((NUMBERS + 1) * rank / (DRAW_SIZE + 1) for rank in range(1, DRAW_SIZE + 1))
RANK_SDS = tuple(
    math.sqrt((NUMBERS + 1) * (NUMBERS - DRAW_SIZE) * rank * (DRAW_SIZE + 1 - rank)
              / ((DRAW_SIZE + 1) ** 2 * (DRAW_SIZE + 2)))
    for rank in range(1, DRAW_SIZE + 1)
)


def choose(n: int, k: int) -> int:
    return math.comb(n, k) if n >= k >= 0 else 0


def rank_probability(rank: int, value: int) -> float:
    return choose(value - 1, rank - 1) * choose(NUMBERS - value, DRAW_SIZE - rank) / SET_COUNT


def gap_probability(gap: int) -> float:
    return choose(NUMBERS - gap, DRAW_SIZE - 1) / SET_COUNT


def nearest_probability(distance: int, available_sides: int) -> float:
    """Use one adjacent gap at an endpoint and two in the interior."""
    before = choose(NUMBERS - available_sides * (distance - 1), DRAW_SIZE)
    after = choose(NUMBERS - available_sides * distance, DRAW_SIZE)
    return (before - after) / SET_COUNT


def span_probability(span: int) -> float:
    return (NUMBERS - span) * choose(span - 1, DRAW_SIZE - 2) / SET_COUNT


def close_pair_expectation(radius: int) -> float:
    possible = NUMBERS * radius - radius * (radius + 1) // 2
    return math.comb(DRAW_SIZE, 2) * possible / math.comb(NUMBERS, 2)


def cluster_probability(threshold: int, count: int) -> float:
    """Exact linear single-linkage component count via inclusion–exclusion."""
    cuts = count - 1
    gaps = DRAW_SIZE - 1
    eligible = sum(
        (-1) ** j * choose(gaps - cuts, j) * choose(NUMBERS - threshold * (cuts + j), DRAW_SIZE)
        for j in range(gaps - cuts + 1)
    )
    return choose(gaps, cuts) * eligible / SET_COUNT


def expected_clusters_given_span(threshold: int, span: int) -> float:
    interiors = DRAW_SIZE - 2
    return 1 + (DRAW_SIZE - 1) * choose(span - threshold - 1, interiors) / choose(span - 1, interiors)


@dataclass(frozen=True, slots=True)
class Component:
    members: tuple[int, ...]

    @property
    def span(self) -> int:
        return self.members[-1] - self.members[0]

    @property
    def center(self) -> float:
        return (self.members[0] + self.members[-1]) / 2


def components(numbers: tuple[int, ...], gaps: tuple[int, ...], threshold: int) -> tuple[Component, ...]:
    bounds = [0, *(index for index, gap in enumerate(gaps, 1) if gap > threshold), DRAW_SIZE]
    return tuple(Component(numbers[start:stop]) for start, stop in pairwise(bounds))


def match_components(
    previous: tuple[Component, ...], current: tuple[Component, ...],
) -> dict[int, tuple[int, float]]:
    """Maximize total member Jaccard at 1/3 or greater, then break ties by component order."""
    previous_sets = [set(component.members) for component in previous]
    current_sets = [set(component.members) for component in current]
    # Integer weights preserve exact ties for every possible union size.
    scale = math.lcm(*range(1, 2 * DRAW_SIZE + 1))
    weights = [
        [scale * len(left & right) // len(left | right) for right in current_sets]
        for left in previous_sets
    ]

    @cache
    def best(left: int, used: int) -> tuple[int, tuple[tuple[int, int], ...]]:
        if left == len(previous):
            return 0, ()
        best_score, best_pairs = best(left + 1, used)
        for right, weight in enumerate(weights[left]):
            bit = 1 << right
            if weight < scale // 3 or used & bit:
                continue
            later_score, later_pairs = best(left + 1, used | bit)
            score = weight + later_score
            pairs = ((left, right), *later_pairs)
            if score > best_score or (score == best_score and pairs < best_pairs):
                best_score, best_pairs = score, pairs
        return best_score, best_pairs

    return {right: (left, weights[left][right] / scale) for left, right in best(0, 0)[1]}


@dataclass(frozen=True, slots=True)
class DrawGeometry:
    gaps: tuple[int, ...]
    span: int
    wrap: int
    nearest: tuple[int, ...]
    mean_nearest: float
    mean_pairwise: float
    max_gap: int
    max_gap_share: float
    entropy: float
    close_pairs: tuple[int, ...]
    densest_widths: tuple[int, ...]
    sample_variance: float
    clusters: tuple[tuple[Component, ...], ...]
    cluster_residuals: tuple[float, ...]
    circular_counts: tuple[int, ...]
    rank_change: tuple[int, ...] | None
    wasserstein: float | None
    shape_wasserstein: float | None


def describe_draw(draw: Draw, previous: Draw | None = None) -> DrawGeometry:
    """Measure one validated sorted draw and its movement from an earlier observation."""
    numbers = draw.numbers
    gaps = tuple(right - left for left, right in pairwise(numbers))
    span = numbers[-1] - numbers[0]
    wrap = NUMBERS - span
    nearest = (gaps[0], *(min(a, b) for a, b in pairwise(gaps)), gaps[-1])
    distances = tuple(right - left for left, right in combinations(numbers, 2))
    shares = tuple(gap / span for gap in gaps)
    clusters = tuple(components(numbers, gaps, threshold) for threshold in RADII)
    rank_change = wasserstein = shape_wasserstein = None
    if previous is not None:
        earlier = previous.numbers
        earlier_span = earlier[-1] - earlier[0]
        rank_change = tuple(current - old for current, old in zip(numbers, earlier, strict=True))
        wasserstein = fmean(map(abs, rank_change))
        shape_wasserstein = fmean(
            abs((current - numbers[0]) / span - (old - earlier[0]) / earlier_span)
            for current, old in zip(numbers, earlier, strict=True)
        )
    return DrawGeometry(
        gaps=gaps, span=span, wrap=wrap, nearest=nearest, mean_nearest=fmean(nearest),
        mean_pairwise=fmean(distances), max_gap=max(gaps), max_gap_share=max(shares),
        entropy=-sum(share * math.log(share) for share in shares) / math.log(len(gaps)),
        close_pairs=tuple(sum(distance <= radius for distance in distances) for radius in RADII),
        densest_widths=tuple(
            min(right - left for left, right in zip(numbers, numbers[k - 1:]))
            for k in range(2, DRAW_SIZE + 1)
        ),
        sample_variance=variance(numbers), clusters=clusters,
        cluster_residuals=tuple(
            len(group) - expected_clusters_given_span(threshold, span)
            for group, threshold in zip(clusters, RADII, strict=True)
        ),
        circular_counts=tuple(max(1, sum(gap > threshold for gap in (*gaps, wrap))) for threshold in RADII),
        rank_change=rank_change, wasserstein=wasserstein, shape_wasserstein=shape_wasserstein,
    )
