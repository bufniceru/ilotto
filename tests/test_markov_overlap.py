import math
from dataclasses import replace
from datetime import date
from itertools import combinations

import pytest

from ilotto.backtest import BacktestConfig, ReplayDate
from ilotto.history import Draw
from ilotto.joint_evaluation import paired_comparisons
from ilotto.markov_runs import MARKOV, REGIME, REQUIRED_CONTROLS, DrawScore, _score, _uniform_ticket
from ilotto.overlap import (
    FAIR_OVERLAP, FAIR_TICKET_COUNT, REPEAT_COUNTS, RESET_PROBABILITY, THETA_GRID, THETA_PRIOR,
    OverlapTicketForecast, _group, log_overlap_law, replay_overlap,
)


def test_fair_overlap_endpoints_and_valid_ticket() -> None:
    assert sum(REPEAT_COUNTS) == FAIR_TICKET_COUNT == 13_983_816
    assert REPEAT_COUNTS[0] == math.comb(43, 6)
    assert REPEAT_COUNTS[-1] == 1
    assert tuple(math.exp(p) for p in log_overlap_law(0)) == pytest.approx(FAIR_OVERLAP)
    assert sum(k * p for k, p in enumerate(FAIR_OVERLAP)) == pytest.approx(36 / 49)

    reference = (1, 2, 3, 4, 5, 6)
    no_repeat = (44, 45, 46, 47, 48, 49)
    law = tuple(math.exp(p) for p in log_overlap_law(-0.2))
    distribution = OverlapTicketForecast.from_scores([0.0] * 49, reference).with_overlap(law)
    assert distribution.log_probability(reference[::-1]) == pytest.approx(math.log(law[-1]))
    assert distribution.log_probability(no_repeat) == pytest.approx(math.log(law[0] / REPEAT_COUNTS[0]))
    assert sum(distribution.inclusion_probabilities()) == pytest.approx(6)
    assert sum(distribution.inclusion_probabilities()[:6]) == pytest.approx(
        sum(k * p for k, p in enumerate(law)),
    )
    with pytest.raises(ValueError):
        distribution.log_probability((1, 1, 3, 4, 5, 6))
    with pytest.raises(ValueError):
        distribution.log_probability((1, 2, 3, 4, 5, 50))


def test_coefficient_and_leave_one_out_marginals_match_enumeration() -> None:
    scores = tuple((index - 5.5) / 9 for index in range(12))
    left, inside = _group(scores[:6])
    right, outside = _group(scores[6:])
    law = tuple((k + 1) / 28 for k in range(7))
    conditional = (*inside, *(row[::-1] for row in outside))
    normalizers = tuple(math.exp(left[k] + right[6 - k]) for k in range(7))
    direct_normalizers = [0.0] * 7
    direct_marginals = [0.0] * 12
    total = 0.0
    for ticket in combinations(range(12), 6):
        k = sum(label < 6 for label in ticket)
        mass = math.exp(sum(scores[label] for label in ticket))
        direct_normalizers[k] += mass
        p = law[k] * mass / normalizers[k]
        total += p
        for label in ticket:
            direct_marginals[label] += p
    marginals = [sum(a * b for a, b in zip(row, law, strict=True)) for row in conditional]
    assert total == pytest.approx(1, abs=1e-12)
    assert sum(marginals) == pytest.approx(6, abs=1e-12)
    assert normalizers == pytest.approx(direct_normalizers, rel=1e-12)
    assert marginals == pytest.approx(direct_marginals, abs=1e-12)


@pytest.fixture
def synthetic_draws() -> tuple[Draw, ...]:
    return (
        Draw(date(2000, 1, 1), 1, (1, 2, 3, 4, 5, 6)),
        Draw(date(2000, 1, 6), 1, (1, 2, 3, 7, 8, 9)),
        Draw(date(2000, 1, 6), 2, (11, 12, 13, 14, 15, 16)),
        Draw(date(2000, 1, 8), 1, (21, 22, 23, 24, 25, 26)),
        Draw(date(2000, 1, 9), 1, (21, 22, 23, 24, 25, 26)),
        Draw(date(2000, 1, 11), 1, (41, 42, 43, 44, 45, 46)),
    )


@pytest.mark.parametrize("reset", (0.0, RESET_PROBABILITY))
def test_filter_multidraw_likelihood_and_ambiguous_reference(
    synthetic_draws: tuple[Draw, ...], reset: float,
) -> None:
    forecasts = replay_overlap(synthetic_draws, reset)
    law = [tuple(math.exp(p) for p in log_overlap_law(theta)) for theta in THETA_GRID]
    post = [prior * tilt[0] * tilt[3] for prior, tilt in zip(THETA_PRIOR, law, strict=True)]
    post = [p / sum(post) for p in post]
    third = [(1 - reset) * p + reset * prior for p, prior in zip(post, THETA_PRIOR, strict=True)]
    fourth = [(1 - reset) * p + reset * prior for p, prior in zip(third, THETA_PRIOR, strict=True)]
    assert forecasts[date(2000, 1, 6)].theta_probabilities == pytest.approx(THETA_PRIOR)
    assert forecasts[date(2000, 1, 8)].reference is None
    assert forecasts[date(2000, 1, 8)].reference_day == date(2000, 1, 6)
    assert forecasts[date(2000, 1, 8)].probabilities == FAIR_OVERLAP
    assert forecasts[date(2000, 1, 8)].theta_probabilities == pytest.approx(third)
    assert forecasts[date(2000, 1, 9)].reference == synthetic_draws[3].numbers
    assert forecasts[date(2000, 1, 9)].theta_probabilities == pytest.approx(fourth)


def test_cutoff_isolation_and_fallback_ticket(synthetic_draws: tuple[Draw, ...]) -> None:
    edited = tuple(
        replace(draw, numbers=(44, 45, 46, 47, 48, 49)) if index > 0 else draw
        for index, draw in enumerate(synthetic_draws)
    )
    original = replay_overlap(synthetic_draws)
    changed = replay_overlap(edited)
    same_day = date(2000, 1, 6)
    assert original[same_day] == changed[same_day]
    assert original[date(2000, 1, 9)].probabilities != changed[date(2000, 1, 9)].probabilities

    target = ReplayDate(date(2000, 1, 8), 3, 4, 2, None)
    fallback = OverlapTicketForecast.from_scores([0.0] * 49)
    uniform = _uniform_ticket(42, target)
    forecast = _score(fallback, synthetic_draws, target, 42, REGIME, uniform)
    assert forecast.ticket == uniform
    assert forecast.scores[0].joint_log_loss == pytest.approx(math.log(FAIR_TICKET_COUNT))
    assert forecast.scores[0].repeat_count is None


def test_occurrence_model_recovered_with_implied_repeat_probabilities() -> None:
    scores = [(i - 24) / 60 for i in range(49)]
    weighted = OverlapTicketForecast.from_scores(scores)
    reference = (1, 2, 3, 4, 5, 6)
    conditional = OverlapTicketForecast.from_scores(scores, reference)
    for ticket in (reference, (1, 10, 11, 12, 13, 14), (44, 45, 46, 47, 48, 49)):
        assert conditional.log_probability(ticket) == pytest.approx(weighted.log_probability(ticket), abs=1e-12)
    assert conditional.inclusion_probabilities() == pytest.approx(weighted.inclusion_probabilities(), abs=1e-12)


def test_gate_requires_improvement_over_standalone_overlap() -> None:
    config = replace(BacktestConfig(), bootstrap_samples=30, bootstrap_block_dates=1)
    candidate = [DrawScore(index, (1, 2), 0.1, 15.0) for index in range(4)]
    controls = {
        model: [DrawScore(index, (1,), 0.1, 15.0 if model == REGIME else 15.01)
                for index in range(4)]
        for model in REQUIRED_CONTROLS
    }
    results = paired_comparisons(
        {**controls, MARKOV: candidate}, [2, 1, 1], config,
        candidate_name=MARKOV, required_controls=REQUIRED_CONTROLS,
    )
    by_control = {result.control: result for result in results}
    assert by_control["Frequency"].passed
    assert by_control[REGIME].required and by_control[REGIME].hits.reliable
    assert not by_control[REGIME].passed
