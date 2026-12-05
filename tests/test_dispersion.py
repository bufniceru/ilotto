import hashlib
import json
import random
from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
import torch
import yaml

from ilotto.backtest import BacktestConfig, fit_on_date, prepare_replay, run_backtest
from ilotto.features import DISPERSION, DISPERSION_COLUMNS, FEATURE_SETS, build_features
from ilotto.geometry import (
    RADII,
    cluster_probability,
    describe_draw,
    expected_clusters_given_span,
    gap_probability,
    match_components,
    span_probability,
)
from ilotto.history import Draw, draw_numbers, load_verified_history
from ilotto.reporting import save_report_data
from ilotto.runs import load_run, save_run

SYNTHETIC_CONFIG = BacktestConfig(
    sequence_length=2, min_train_targets=2, hidden_size=3, epochs=1,
    batch_size=4, threads=1, bootstrap_samples=20, audit_samples=20,
)


@pytest.fixture
def synthetic_draws() -> tuple[Draw, ...]:
    rng = random.Random(949)
    return tuple(
        Draw(date(2024, 1, day), offset + 1, tuple(sorted(rng.sample(range(1, 50), 6))),
             "main" if offset == 0 else "supplementary")
        for day in range(1, 15) for offset in range(2 if day in (2, 6, 13) else 1)
    )


def test_study_examples() -> None:
    first = Draw(date(2024, 1, 1), 1, (3, 5, 6, 19, 21, 45))
    shifted = Draw(date(2024, 1, 2), 1, (4, 6, 7, 20, 22, 46))
    geometry = describe_draw(first)
    assert geometry.gaps == (2, 1, 13, 2, 24)
    assert geometry.nearest == (2, 1, 1, 2, 2, 24)
    assert (geometry.span, geometry.wrap) == (42, 7)
    assert geometry.mean_nearest == pytest.approx(32 / 6)
    assert len(geometry.clusters[0]) == 5
    assert [group.members for group in geometry.clusters[1]] == [(3, 5, 6), (19, 21), (45,)]
    moved = describe_draw(shifted, first)
    assert moved.rank_change == (1,) * 6
    assert moved.wasserstein == 1
    assert moved.shape_wasserstein == 0
    edge = describe_draw(Draw(date(2024, 1, 3), 1, (1, 2, 10, 30, 48, 49)))
    assert len(edge.clusters[1]) == 4
    assert edge.circular_counts[1] == 3
    overlap = describe_draw(Draw(date(2024, 1, 4), 1, (3, 5, 7, 20, 21, 46)))
    assert match_components(geometry.clusters[1], overlap.clusters[1]) == {
        0: (0, 0.5), 1: (1, 1 / 3),
    }


def test_exact_cluster_and_spacing_probabilities() -> None:
    assert sum(gap_probability(i) for i in range(1, 49)) == pytest.approx(1)
    assert sum(span_probability(i) for i in range(5, 49)) == pytest.approx(1)
    assert sum(i * span_probability(i) for i in range(5, 49)) == pytest.approx(250 / 7)
    for radius in RADII:
        assert sum(cluster_probability(radius, k) for k in range(1, 7)) == pytest.approx(1)
        assert expected_clusters_given_span(radius, 5) == 1


@pytest.mark.parametrize("numbers", [(1, 1, 3, 4, 5, 6), (0, 2, 3, 4, 5, 6), (True, 2, 3, 4, 5, 6)])
def test_invalid_winning_numbers(numbers: tuple) -> None:
    with pytest.raises(ValueError):
        draw_numbers(numbers)


def test_feature_order_and_same_day_windows(synthetic_draws: tuple[Draw, ...]) -> None:
    features = build_features(synthetic_draws)
    assert features.values.shape == (len(synthetic_draws), 84)
    assert torch.equal(features.values[:, :49], features.hits)
    assert all(features.hits[0, number - 1] == 1 for number in synthetic_draws[0].numbers)
    assert DISPERSION_COLUMNS[6] == "Gap 1 scaled"
    assert features.values[0, 55].item() == pytest.approx(features.geometry[0].gaps[0] / 48)
    assert features.values[0, -9:].tolist() == [0] * 9
    assert features.values[1, -1].item() == 1

    replay = prepare_replay(synthetic_draws, SYNTHETIC_CONFIG)
    assert [target.status(SYNTHETIC_CONFIG) for target in replay.dates[:5]] == [
        "Feature warm-up", "Feature warm-up", "Training warm-up", "Training warm-up", "Scored",
    ]
    date_with_two = replay.dates[5]
    assert date_with_two.stop - date_with_two.start == 2
    assert date_with_two.window_start == date_with_two.start - SYNTHETIC_CONFIG.sequence_length
    x = replay.training[DISPERSION]
    assert torch.equal(x[date_with_two.train_count], x[date_with_two.train_count + 1])
    assert not torch.equal(
        replay.labels[date_with_two.train_count], replay.labels[date_with_two.train_count + 1],
    )


def test_target_and_future_do_not_change_forecast(synthetic_draws: tuple[Draw, ...]) -> None:
    torch.set_num_threads(1)
    original = prepare_replay(synthetic_draws, SYNTHETIC_CONFIG)
    target = original.dates[5]
    edited = tuple(
        replace(draw, numbers=(44, 45, 46, 47, 48, 49)) if draw.day >= target.day else draw
        for draw in synthetic_draws
    ) + (Draw(date(2024, 1, 15), 1, (1, 2, 3, 4, 5, 49)),)
    updated = prepare_replay(edited, SYNTHETIC_CONFIG)
    assert torch.equal(original.labels[:target.train_count], updated.labels[:target.train_count])
    for model in FEATURE_SETS:
        assert torch.equal(
            original.training[model][:target.train_count], updated.training[model][:target.train_count],
        )
        earlier, _, _ = fit_on_date(original, target, model, SYNTHETIC_CONFIG)
        later, _, _ = fit_on_date(updated, updated.dates[5], model, SYNTHETIC_CONFIG)
        assert earlier == later
        assert sum(earlier) == pytest.approx(6)


def _write_history(path: Path, draws: tuple[Draw, ...], *, crlf: bool = False) -> str:
    rows = [
        {"date": draw.day.isoformat(), "draw_id": draw.draw_id, "numbers": list(draw.numbers), "role": draw.role}
        for draw in draws
    ]
    contents = yaml.safe_dump({"lotto_results": {"synthetic": True, "draws": rows}}).encode()
    path.write_bytes(contents.replace(b"\n", b"\r\n") if crlf else contents)
    return hashlib.sha256(contents).hexdigest()


def test_synthetic_reconciliation_replay_and_report(tmp_path: Path, synthetic_draws: tuple[Draw, ...]) -> None:
    torch.set_num_threads(1)
    source = tmp_path / "source.yaml"
    archive = tmp_path / "verified.yaml"
    original = {draw.key: draw for i, draw in enumerate(synthetic_draws[:-1]) if i != 4}
    original_sha = _write_history(source, tuple(original.values()), crlf=True)
    verified_sha = _write_history(archive, synthetic_draws)
    (tmp_path / "reconciliation.json").write_text(json.dumps({
        "schema_version": 1, "from": "2024-01-01", "through": "2024-01-14",
        "original_sha256": original_sha, "verified_sha256": verified_sha, "unresolved": 0,
        "original_draw_count": len(original), "draw_count": len(synthetic_draws), "synthetic": True,
        "months": [{"month": "2024-01", "draw_count": len(synthetic_draws)}],
        "rows": [
            {"official_key": draw.key, "original_key": draw.key if draw.key in original else None,
             "added": draw.key not in original, "date": draw.day.isoformat(), "role": draw.role,
             "numbers": list(draw.numbers), "date_changed": False, "draw_id_changed": False}
            for draw in synthetic_draws
        ],
    }), encoding="utf-8")
    history = load_verified_history(source, archive, date(2024, 1, 13))
    assert history.source.sha256 != history.source.lf_sha256 == original_sha
    assert history.draws == synthetic_draws[:-1]
    assert sum(row["added"] for row in history.rows) == 1
    result = run_backtest(history.draws, SYNTHETIC_CONFIG)
    run = save_run(tmp_path / "runs", history, result, SYNTHETIC_CONFIG, 0.0)
    _, _, reopened, manifest = load_run(run)
    assert reopened.forecasts == result.forecasts
    assert manifest["synthetic"]
    report_path = save_report_data(run)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert sum(report["status_counts"].values()) == len(history.draws)
    tables = {table["name"]: table for table in report["tables"]}
    assert len(tables["Draw History"]["rows"]) == len(history.draws)
    assert len(tables["Forecasts"]["rows"]) == report["status_counts"]["Scored"] * 2
    assert save_report_data(run) == report_path
    (run / "forecasts.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="saved replay fingerprint"):
        load_run(run)
