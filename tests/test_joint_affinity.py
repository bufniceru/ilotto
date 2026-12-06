import hashlib
import json
import math
import random
from dataclasses import replace
from datetime import date
from itertools import combinations
from pathlib import Path

import pytest
import torch
import yaml

from ilotto.backtest import BacktestConfig, fit_on_date, prepare_replay
from ilotto.joint import (
    FAIR_CLASS_COUNTS, FAIR_TICKET_COUNT, JointForecast, class_masses,
    joint_distribution, occurrence_log_partition,
)
from ilotto.joint_evaluation import DrawMetrics, paired_comparisons
from ilotto.joint_replay import ADDITIVE, AFFINITY, dispersion_priors
from ilotto.joint_runs import run_experiment
from ilotto.history import Draw, load_verified_history

SYNTHETIC_CONFIG = BacktestConfig(
    windows=(2, 4), sequence_length=3, min_train_targets=2, hidden_size=3,
    epochs=1, batch_size=4, threads=1, seeds=(42, 104729),
    bootstrap_samples=40, bootstrap_block_dates=2,
)


@pytest.fixture(scope="module", autouse=True)
def limit_threads() -> None:
    torch.set_num_threads(1)


@pytest.fixture
def synthetic_draws() -> tuple[Draw, ...]:
    randomizer = random.Random(649)
    return tuple(
        Draw(date(2000, 1, day), draw_id, tuple(sorted(randomizer.sample(range(1, 50), 6))),
             "main" if draw_id == 1 else "supplementary")
        for day in range(1, 23)
        for draw_id in range(1, 3 if day in (8, 16, 20) else 2)
    )


def test_joint_class_masses_and_inclusion_match_enumeration() -> None:
    size = 16
    score = torch.linspace(-0.3, 0.3, size, dtype=torch.float64)
    beta, gamma = -0.07, 0.4
    class_mass = [0.0, 0.0]
    included = [[0.0] * size for _ in class_mass]
    for ticket in combinations(range(size), 6):
        coupled = [i for i in ticket if any(0 < abs(i - j) <= 2 for j in ticket)]
        weight = math.exp(
            sum(score[i].item() for i in ticket) + beta * len(coupled)
            + gamma * sum(score[i].item() for i in coupled)
        )
        category = int(bool(coupled))
        class_mass[category] += weight
        for i in ticket:
            included[category][i] += weight
    observed_shape = (0.32, 0.68)
    marginals = [
        sum(q * values[i] / total for q, values, total in zip(
            observed_shape, included, class_mass, strict=True,
        ))
        for i in range(size)
    ]
    shape = torch.tensor([*observed_shape, 0, 0, 0, 0], dtype=torch.float64)
    forecast = joint_distribution(score, shape, beta, gamma)
    assert class_masses(score, beta, gamma).tolist() == pytest.approx([*class_mass, 0, 0, 0, 0])
    assert forecast.marginals.tolist() == pytest.approx(marginals, abs=1e-12)
    assert forecast.marginals.sum().item() == pytest.approx(6)


def test_fair_weights_and_zero_terms_recover_occurrence() -> None:
    fair = torch.zeros(49, dtype=torch.float64)
    assert class_masses(fair).tolist() == list(FAIR_CLASS_COUNTS)
    assert FAIR_TICKET_COUNT == 13_983_816
    unweighted = JointForecast.from_scores(fair)
    assert unweighted.inclusion_probabilities() == pytest.approx([6 / 49] * 49)
    assert unweighted.log_probability((49, 5, 6, 2, 9, 8)) == pytest.approx(
        -math.log(FAIR_TICKET_COUNT),
    )
    with pytest.raises(ValueError):
        unweighted.log_probability((1, 1, 4, 17, 22, 39))
    with pytest.raises(ValueError):
        unweighted.log_probability((1, 3, 4, 17, 22, 50))

    scores = torch.linspace(-.30, .30, 49, dtype=torch.float64)
    masses = class_masses(scores)
    restored = JointForecast.from_scores(scores, masses / masses.sum(), beta=0, gamma=0)
    for ticket in ((1, 2, 3, 8, 21, 31), (1, 6, 15, 23, 31, 44), (1, 2, 22, 26, 30, 49)):
        selected = sum(scores[number - 1].item() for number in ticket)
        assert restored.log_probability(ticket) == pytest.approx(
            selected - occurrence_log_partition(scores).item(), abs=1e-12,
        )
    assert restored.suggested_ticket() == (44, 45, 46, 47, 48, 49)


def test_same_day_and_future_outcomes_are_excluded(synthetic_draws: tuple[Draw, ...]) -> None:
    config = SYNTHETIC_CONFIG
    target_day = date(2000, 1, 16)
    before = prepare_replay(synthetic_draws, config)
    target = next(item for item in before.dates if item.day == target_day)
    assert target.stop - target.start == 2
    altered = tuple(
        replace(draw, numbers=(44, 45, 46, 47, 48, 49)) if draw.day >= target_day else draw
        for draw in synthetic_draws
    )
    after = prepare_replay(altered, config)
    variant = "Frequency"
    first, second = before.training[variant], after.training[variant]
    torch.testing.assert_close(first[:target.train_count], second[:target.train_count])
    assert torch.equal(first[target.train_count], first[target.train_count + 1])
    torch.testing.assert_close(
        dispersion_priors(synthetic_draws)[target_day], dispersion_priors(altered)[target_day],
    )
    seed = config.seeds[0]
    assert fit_on_date(before, target, variant, config, seed)[0] == fit_on_date(
        after, target, variant, config, seed,
    )[0]


def test_gate_requires_both_metrics() -> None:
    def row(draw: int, hits: int, loss: float) -> DrawMetrics:
        return DrawMetrics(draw, 1, tuple(range(1, hits + 1)), 0.1, loss, 1, loss - 1)

    candidate = [row(i, 2, 15.0) for i in range(4)]
    inputs = {
        AFFINITY: candidate,
        "Frequency": [row(i, 1, 15.1) for i in range(4)],
        "Age": [row(i, 2, 15.1) for i in range(4)],
        "EWMA": [row(i, 1, 15.0) for i in range(4)],
        ADDITIVE: [row(i, 3 if i == 0 else 1, 15.0) for i in range(4)],
    }
    results = {pair.control: pair for pair in paired_comparisons(inputs, [2, 1, 1], SYNTHETIC_CONFIG)}
    assert results["Frequency"].passed
    assert not results["Age"].passed and results["Age"].log_loss.reliable
    assert not results["EWMA"].passed and results["EWMA"].hits.reliable
    assert not results[ADDITIVE].passed


def test_small_synthetic_run(tmp_path: Path, synthetic_draws: tuple[Draw, ...]) -> None:
    history = tmp_path / "synthetic_verified_history.yaml"
    history.write_text(yaml.safe_dump({"lotto_results": {
        "synthetic": True,
        "draws": [
            {"date": draw.day.isoformat(), "draw_id": draw.draw_id, "numbers": list(draw.numbers),
             "role": draw.role}
            for draw in synthetic_draws
        ],
    }}), encoding="utf-8")
    digest = hashlib.sha256(history.read_bytes()).hexdigest()
    history.with_name("reconciliation.json").write_text(json.dumps({
        "schema_version": 1,
        "archive": "synthetic test fixture",
        "verified_sha256": digest,
        "original_sha256": digest,
        "draw_count": len(synthetic_draws),
        "synthetic": True,
        "unresolved": [],
        "from": "2000-01-01",
        "through": "2000-01-22",
        "months": [{"month": "2000-01", "draw_count": len(synthetic_draws)}],
        "rows": [
            {"official_key": draw.key, "numbers": list(draw.numbers)} for draw in synthetic_draws
        ],
    }), encoding="utf-8")
    run = run_experiment(load_verified_history(history), tmp_path / "outputs", SYNTHETIC_CONFIG)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"] and report["synthetic"]
    assert manifest["calibration_period"] == ["2000-01-13", "2000-01-17"]
    assert report["holdout_dates"] == 5 and report["holdout_draws"] == 6
    assert len(report["models"]) == 11
    assert sum(pair["required"] for pair in report["paired"]) == 7
    assert all(
        hashlib.sha256((run / name).read_bytes()).hexdigest() == sha
        for name, sha in manifest["files_sha256"].items()
    )
