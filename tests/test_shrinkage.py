import math
import random
from dataclasses import replace
from datetime import date
from itertools import combinations
from pathlib import Path

import pytest
import torch

from ilotto.backtest import BacktestConfig
from ilotto.features import FEATURE_SETS
from ilotto.history import Draw, History, VerifiedHistory
from ilotto.overlap import (
    FAIR_OVERLAP, OverlapForecast, OverlapTicketForecast, _group, log_overlap_law,
)
from ilotto.shrinkage import BlendForecast, WeightFit, fit_blend_weight
from ilotto.shrinkage_confirmation import _validate_prefix, evaluate_fresh_period, fresh_window
from ilotto.shrinkage_replay import BlendFit, blend_name


def test_blend_weight_boundary_and_interior_fits() -> None:
    assert fit_blend_weight([math.log(.8), math.log(.9)]).weight == 0
    assert fit_blend_weight([0.0, 0.0]).weight == 0
    assert fit_blend_weight([math.log(1.2), math.log(1.3)]).weight == 1
    centered = fit_blend_weight([math.log(1.5), math.log(.6)])
    assert centered.weight == pytest.approx(.25)
    assert centered.slope_at_zero == pytest.approx(.05)
    assert centered.mean_log_gain > 0


def test_small_pool_blend_preserves_mass_and_exact_marginals() -> None:
    reference = (1, 2, 3, 4, 5, 6)
    repeat = tuple((1 + k) / 28 for k in range(7))
    scores = tuple((i - 5.5) / 9 for i in range(12))
    lam = .17

    def law(weights: tuple[float, ...]) -> OverlapTicketForecast:
        inside, inc = _group(weights[:6])
        outside, exc = _group(weights[6:])
        return OverlapTicketForecast(
            weights, reference, repeat,
            tuple(inside[k] + outside[6 - k] for k in range(7)),
            (*inc, *(row[::-1] for row in exc)),
        )

    blend = BlendForecast(law((0.0,) * 12), law(scores), lam)
    raw = [(ticket, sum(i <= 6 for i in ticket), math.exp(sum(scores[i - 1] for i in ticket)))
           for ticket in combinations(range(1, 13), 6)]
    class_sums = [sum(w for _, bucket, w in raw if bucket == k) for k in range(7)]
    masses = [0.0] * 7
    marginals = [0.0] * 12
    for ticket, k, weight in raw:
        probability = math.exp(blend.log_probability(ticket))
        expected = repeat[k] * ((1 - lam) / math.comb(6, k)**2 + lam * weight / class_sums[k])
        assert probability == pytest.approx(expected, abs=1e-12)
        masses[k] += probability
        for i in ticket:
            marginals[i - 1] += probability
    assert masses == pytest.approx(repeat, abs=1e-12)
    assert blend.inclusion_probabilities() == pytest.approx(marginals, abs=1e-12)
    assert sum(marginals) == pytest.approx(6)


def test_probability_endpoints_tiny_positive_order_and_fallback() -> None:
    scores = tuple(i / 50 for i in range(49))
    previous = (1, 2, 3, 4, 5, 6)
    law = tuple(math.exp(lp) for lp in log_overlap_law(-.25))
    day = date(2000, 1, 4)
    overlap = OverlapForecast(day, date(2000, 1, 1), previous, law, ())
    zero = BlendForecast.from_scores(scores, overlap, 0)
    full = BlendForecast.from_scores(scores, overlap, 1)
    tiny = BlendForecast.from_scores(scores, overlap, 1e-30)
    assert zero.suggested_ticket() == (7, 8, 9, 10, 11, 12)
    assert tiny.suggested_ticket() == full.suggested_ticket()
    assert tiny.suggested_ticket() != zero.suggested_ticket()
    for ticket in (previous, (1, 2, 44, 45, 46, 47), (44, 45, 46, 47, 48, 49)):
        assert zero.log_probability(ticket) == zero.baseline.log_probability(ticket)
        assert full.log_probability(ticket) == full.conditional.log_probability(ticket)
    fallback = BlendForecast.from_scores(scores, replace(overlap, reference=None, probabilities=FAIR_OVERLAP), .3)
    assert fallback.inclusion_probabilities() == pytest.approx([6 / 49] * 49)
    assert fallback.log_probability(previous) == pytest.approx(-math.log(math.comb(49, 6)))


@pytest.fixture
def history() -> VerifiedHistory:
    rng = random.Random(649)
    draws = tuple(
        Draw(date(2000, 1, day), draw_id, tuple(sorted(rng.sample(range(1, 50), 6))),
             "main" if draw_id == 1 else "supplementary")
        for day in range(1, 20)
        for draw_id in range(1, 3 if day == 18 else 2)
    )
    return VerifiedHistory(History(Path("synthetic-history.yaml"), "synthetic", draws, True), {})


def test_fresh_window_closes_on_whole_date_and_preserves_prefix(history: VerifiedHistory) -> None:
    draws = history.history.draws
    assert fresh_window(draws, date(2000, 1, 16), 5) == (4, None)
    assert fresh_window(draws, date(2000, 1, 16), 2) == (4, (date(2000, 1, 17), date(2000, 1, 18)))
    frozen = VerifiedHistory(replace(history.history, draws=draws[:10], synthetic=False), {})
    extended = VerifiedHistory(replace(history.history, synthetic=False), {})
    _validate_prefix(frozen, extended)
    altered = (replace(draws[0], numbers=(1, 2, 3, 4, 5, 6)), *draws[1:])
    with pytest.raises(ValueError, match="verified frozen prefix"):
        _validate_prefix(frozen, VerifiedHistory(replace(extended.history, draws=altered), {}))


def test_confirmation_fits_shared_dates_and_reports_dual_gate(history: VerifiedHistory) -> None:
    torch.set_num_threads(1)
    config = BacktestConfig(
        windows=(2, 4), sequence_length=2, min_train_targets=2,
        hidden_size=3, epochs=1, batch_size=4, threads=1, seeds=(42, 104729),
        bootstrap_samples=30, bootstrap_block_dates=1,
    )
    fit = BlendFit("Occurrence", 1 / 16, WeightFit(.25, .1, .01), ())
    result, forecasts, dates = evaluate_fresh_period(
        history, (date(2000, 1, 17), date(2000, 1, 18)), config, fit,
        dict.fromkeys(FEATURE_SETS, 1 / 16),
    )
    assert len(dates) == result["dates"] == 2 and result["draws"] == 3
    assert len(forecasts) == 2 * len(config.seeds) * 9
    assert all(len(row.scores) == row.target.stop - row.target.start for row in forecasts)
    required = [row for row in result["paired"][blend_name(fit.ranking)] if row["required"]]
    assert len(required) == 7
    assert all({"hits", "log_loss", "passed"} <= row.keys() for row in required)
