import math
import random
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest
import torch

from ilotto.backtest import (
    MODEL_NAME,
    BacktestConfig,
    _training_loss,
    fit_on_date,
    fixed_sum_marginals,
    prepare_replay,
    run_backtest,
)
from ilotto.diagnostics import fair_audit, gap_survival
from ilotto.features import FEATURE_COUNT, build_features
from ilotto.history import DRAW_SIZE, FAIR_PROBABILITY, NUMBERS, Draw, History, VerifiedHistory


def _synthetic_draws() -> tuple[Draw, ...]:
    randomizer = random.Random(42)
    return tuple(
        Draw(date(2000, 1, 1) + timedelta(days=offset), draw_id,
             tuple(sorted(randomizer.sample(range(1, 50), 6))),
             "main" if draw_id == 1 else "supplementary")
        for offset in range(16)
        for draw_id in range(1, 3 if offset == 8 else 2)
    )


def _test_config() -> BacktestConfig:
    return BacktestConfig(windows=(2, 4), sequence_length=3, min_train_targets=2,
                          epochs=1, batch_size=4, threads=1, bootstrap_samples=20)


def test_features_handle_unseen_numbers_and_full_history() -> None:
    first = Draw(date(2000, 1, 1), 1, (1, 2, 3, 4, 5, 6))
    draws = (
        first,
        Draw(date(2000, 1, 2), 1, (2, 3, 4, 5, 6, 7)),
        Draw(date(2000, 1, 3), 1, (1, 2, 3, 4, 5, 6)),
    )
    features = build_features(draws, (1, 2))
    assert features.hits.sum(dim=1).tolist() == [6, 6, 6]
    assert features.ages[:, 0].tolist() == [0, 1, 0]
    assert features.unseen[:, 6].tolist() == [True, False, False]
    assert features.counts[0][:, 0].tolist() == [1, 0, 1]
    assert features.counts[1][:, 0].tolist() == [1, 1, 1]
    cumulative = features.full_history_frequency
    assert cumulative is not None
    assert cumulative[:, 0].tolist() == pytest.approx([1.0, 0.5, 2 / 3])
    assert cumulative[:, -1].tolist() == [0.0, 0.0, 0.0]
    torch.testing.assert_close(features.values[:, -NUMBERS:], cumulative)
    previous = build_features(draws, (1, 2), include_full_history_frequency=False)
    assert previous.full_history_frequency is None
    torch.testing.assert_close(previous.values, features.values[:, :-NUMBERS])
    alpha = 1 - 2**(-1/10)
    first_ewma = alpha + (1 - alpha) * FAIR_PROBABILITY
    assert features.ewma[1, 0].item() == pytest.approx((1 - alpha) * first_ewma)


def test_same_date_and_future_results_cannot_change_a_past_forecast() -> None:
    torch.set_num_threads(1)
    config = _test_config()
    draws = _synthetic_draws()
    before = prepare_replay(draws, config)
    assert before.training.shape[1:] == (config.sequence_length, FEATURE_COUNT)
    assert before.dates[5].window_start is None
    assert before.dates[6].window_start == 3
    target = before.dates[8]
    assert target.stop - target.start == 2
    edited = list(draws)
    edited[target.start] = replace(draws[target.start], numbers=(1, 2, 3, 4, 5, 6))
    edited.append(replace(draws[-1], day=draws[-1].day + timedelta(days=1)))
    after = prepare_replay(tuple(edited), config)
    torch.testing.assert_close(before.features.values[:target.start], after.features.values[:target.start])
    torch.testing.assert_close(before.training[:target.train_count],
                               after.training[:target.train_count])
    assert fit_on_date(before, target, config)[0] == fit_on_date(
        after, after.dates[8], config
    )[0]
    later_sequences = before.training[target.train_count:target.train_count + 2]
    torch.testing.assert_close(later_sequences[0], later_sequences[1])


def test_synthetic_replay_scores_one_full_input_forecast_per_date() -> None:
    torch.set_num_threads(1)
    draws = _synthetic_draws()
    history = History(Path("synthetic-history.yaml"), "synthetic", draws, True)
    config = _test_config()
    with pytest.raises(ValueError, match="verified history"):
        run_backtest(history, config)
    result = run_backtest(VerifiedHistory(history, {}), config)
    double = [f for f in result.forecasts if f.date.day == date(2000, 1, 9)]
    assert len(double) == 1 and len(double[0].scores) == 2
    assert [f.date for f in result.forecasts] == [
        target for target in result.inputs.dates
        if target.window_start is not None and target.train_count >= config.min_train_targets
    ]
    assert {f.phase for f in result.forecasts} == {"Development", "Holdout"}
    assert result.selected == MODEL_NAME and {f.variant for f in result.forecasts} == {MODEL_NAME}
    assert all(len(set(f.ticket)) == 6 and math.isclose(sum(f.probabilities), 6) for f in result.forecasts)
    assert all(0 <= score.brier <= 1 for f in result.forecasts for score in f.scores)


def test_ticket_loss_emphasizes_the_strongest_wrong_picks() -> None:
    logits = torch.linspace(-2, 2, NUMBERS).unsqueeze(0).requires_grad_()
    labels = torch.zeros_like(logits)
    labels[:, :DRAW_SIZE] = 1
    marginal_loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
    marginal_gradient, = torch.autograd.grad(marginal_loss, logits)
    ticket_gradient, = torch.autograd.grad(_training_loss(logits, labels), logits)
    extra = ticket_gradient - marginal_gradient
    assert (extra[:, :DRAW_SIZE] < 0).all()
    assert (extra[:, -DRAW_SIZE:] > 0).all()
    torch.testing.assert_close(extra[:, DRAW_SIZE:-DRAW_SIZE], torch.zeros_like(extra[:, DRAW_SIZE:-DRAW_SIZE]))


def test_marginals_and_censored_gap_survival() -> None:
    uniform = fixed_sum_marginals(torch.zeros(49))
    assert uniform == pytest.approx([FAIR_PROBABILITY] * 49)
    logits = fixed_sum_marginals(torch.linspace(-2, 2, 49))
    assert list(logits) == sorted(logits) and sum(logits) == pytest.approx(6)
    curve = gap_survival([1, 3], [0, 2])
    assert curve[1][:4] == (1, 3, 1, 0)
    assert curve[2][:4] == (2, 2, 0, 1)
    assert curve[2][4] == pytest.approx(2/3)
    assert curve[3][4] == 0


def test_fair_history_scan_is_seeded_and_returns_one_joint_pvalue() -> None:
    torch.set_num_threads(1)
    features = build_features(_synthetic_draws(), (2, 4))
    summary, samples = fair_audit(features, 42, simulations=20)
    assert samples.rows == fair_audit(features, 42, simulations=20)[1].rows
    assert len(samples.rows) == 20
    assert all(row[-1] is None for row in summary.rows[:-1])
    joint = summary.rows[-1]
    assert joint[-1] == (1 + joint[3]) / 21
