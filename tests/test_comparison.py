import json
import random
from dataclasses import replace
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path
from threading import Event
from time import monotonic, sleep

import pytest
import torch
import yaml

import ilotto.backtest as backtest
import ilotto.comparison as comparison
from ilotto.artifacts import write_json
from ilotto.backtest import BacktestConfig, run_backtest
from ilotto.comparison import ALL_INPUTS, OCCURRENCE_ONLY, FeatureVariant, comparison_candidates, run_feature_comparison
from ilotto.comparison_runs import load_comparison, save_comparison
from ilotto.desktop import DesktopApi
from ilotto.features import FEATURE_COUNT, build_features, encode_freshness_rows, feature_catalog, feature_columns
from ilotto.freshness_study import (
    freshness_recipes,
    prepare_freshness_variant,
    run_freshness_study,
)
from ilotto.history import (
    DRAW_SIZE,
    FAIR_PROBABILITY,
    NUMBERS,
    VERIFIED_JSON,
    Draw,
    VerifiedHistory,
    load_history,
    load_verified_history,
    save_history_bundle,
)
from ilotto.runs import load_run, save_run
from ilotto.sweep import input_subsets, run_input_sweep

CONFIG = BacktestConfig(
    windows=(2, 4), sequence_length=3, min_train_targets=2, epochs=1,
    batch_size=4, threads=1, bootstrap_samples=20, bootstrap_block_dates=2,
)


def _synthetic_verified(directory: Path) -> VerifiedHistory:
    directory.mkdir()
    rng = random.Random(42)
    draws = [
        Draw(date(2000, 1, 1) + timedelta(days=index), draw_id, tuple(sorted(rng.sample(range(1, 50), 6))),
             "main" if draw_id == 1 else "supplementary")
        for index in range(16)
        for draw_id in range(1, 3 if index == 8 else 2)
    ]
    snapshot = directory / "verified_history.yaml"
    snapshot.write_text(yaml.safe_dump({"lotto_results": {"synthetic": True, "draws": [
        {"date": draw.day.isoformat(), "draw_id": draw.draw_id, "numbers": list(draw.numbers), "role": draw.role}
        for draw in draws
    ]}}), encoding="utf-8")
    history = load_history(snapshot)
    write_json(directory / "reconciliation.json", {
        "schema_version": 1,
        "synthetic": True,
        "verified_sha256": history.sha256,
        "original_sha256": history.sha256,
        "from": "2000-01-01",
        "through": "2000-01-16",
        "unresolved": [],
        "draw_count": len(draws),
        "months": [{"month": "2000-01", "draw_count": len(draws)}],
        "rows": [{"official_key": draw.key, "numbers": list(draw.numbers)} for draw in draws],
    })
    return load_verified_history(snapshot)


@pytest.fixture
def verified(tmp_path: Path) -> VerifiedHistory:
    torch.set_num_threads(1)
    return _synthetic_verified(tmp_path / "synthetic-source")


def test_catalog_columns_match_training_and_forecast_inputs(verified: VerifiedHistory, monkeypatch) -> None:
    variant = FeatureVariant("Recent frequency and age", ("age", "short_frequency"))
    assert variant.feature_ids == ("short_frequency", "age")
    assert variant.input_size == 147
    assert [feature.width for feature in feature_catalog()] == [49, 49, 49, 98, 49, 49]
    assert feature_columns(variant.feature_ids) == (*range(49, 98), *range(147, 245))
    original = backtest.prepare_replay(verified.history.draws, CONFIG)
    features = build_features(verified.history.draws, CONFIG.windows)
    torch.testing.assert_close(features.values[:, 147:196], features.ages / (features.ages + 10))
    torch.testing.assert_close(features.values[:, 196:245], features.unseen.float())
    torch.testing.assert_close(features.values[:, 49:98], features.counts[0] / CONFIG.windows[0])
    widths = set()

    def inspect_fit(inputs, target, config):
        width = inputs.training.shape[-1]
        widths.add(width)
        columns = list(range(FEATURE_COUNT)) if width == FEATURE_COUNT else list(feature_columns(variant.feature_ids))
        torch.testing.assert_close(inputs.training[:target.train_count], original.training[:target.train_count, :, columns])
        torch.testing.assert_close(inputs.windows[target.window_start], original.windows[target.window_start, :, columns])
        return (FAIR_PROBABILITY,) * NUMBERS, config.seed + target.day.toordinal(), 0.0

    monkeypatch.setattr(backtest, "fit_on_date", inspect_fit)
    result = run_feature_comparison(verified, (variant,), "brier", CONFIG)
    assert widths == {147, FEATURE_COUNT}
    assert result.selected == variant


def test_variant_validation_rejects_empty_duplicate_and_unknown_selections() -> None:
    with pytest.raises(ValueError, match="at least one feature"):
        FeatureVariant("Empty", ())
    with pytest.raises(ValueError, match="known feature"):
        FeatureVariant("Unknown", ("unknown",))
    with pytest.raises(ValueError, match="different feature selection"):
        comparison_candidates((OCCURRENCE_ONLY, FeatureVariant("Same", ("occurrence",))))
    with pytest.raises(ValueError, match="different feature selection"):
        comparison_candidates((FeatureVariant("First", ALL_INPUTS.feature_ids),
                               FeatureVariant("Second", ALL_INPUTS.feature_ids)))
    with pytest.raises(ValueError, match="unique name"):
        comparison_candidates((FeatureVariant(" all INPUTS ", ("occurrence",)),))


def test_desktop_candidates_accept_each_nonempty_feature_combination() -> None:
    features = ALL_INPUTS.feature_ids
    variants = tuple(
        FeatureVariant(", ".join(selection), selection)
        for size in range(1, len(features) + 1)
        for selection in combinations(features, size)
    )
    assert len(variants) == 63
    assert comparison_candidates(variants, include_full_control=False) == variants
    for variant in variants:
        assert comparison_candidates((variant,), disjoint_groups=True) == (variant,)


@pytest.mark.parametrize("variants", [(), (FeatureVariant("Occurrence only", ALL_INPUTS.feature_ids),)])
def test_full_inputs_run_once_without_another_model(verified: VerifiedHistory, variants) -> None:
    result = run_feature_comparison(verified, variants, "brier", CONFIG)
    assert result.selected == ALL_INPUTS
    assert len(result.ranked) == 1
    replay = result.ranked[0]
    forecasts = replay.development + replay.holdout
    assert replay.development and replay.holdout
    assert len({forecast.date.day for forecast in forecasts}) == len(forecasts)


@pytest.mark.parametrize("metric,winner", [("brier", "Occurrence only"), ("ticket_hits", "Late weighting")])
@pytest.mark.parametrize("disjoint_groups,score_all_on_holdout", [(False, False), (True, False), (False, True)])
def test_ranking_uses_only_development_scores(
    verified: VerifiedHistory, monkeypatch, metric, winner, disjoint_groups, score_all_on_holdout,
) -> None:
    other = FeatureVariant("Late weighting", ("ewma",))
    calls = []

    def scripted_replay(draws, inputs, target, config, *, variant, phase):
        calls.append((phase, variant, target.day))
        errors, matches = {
            "Occurrence only": (.07, 0), "Late weighting": (.08, 3), "All inputs": (.09, 1),
        }[variant] if phase == "Development" else (.11 if variant != "All inputs" else .01, 1)
        ticket = (1, 2, 3, 4, 5, 6)
        scores = tuple(backtest.DrawScore(index, ticket[:matches], 1, errors, 0.5)
                       for index in range(target.start, target.stop))
        return backtest.DateForecast(target, variant, phase, (FAIR_PROBABILITY,) * NUMBERS, ticket, ticket,
                                     config.seed + target.day.toordinal(), 0.0, scores)

    monkeypatch.setattr(comparison, "replay_date", scripted_replay)
    result = run_feature_comparison(
        verified, (OCCURRENCE_ONLY, other), metric, CONFIG, disjoint_groups=disjoint_groups,
        include_full_control=not score_all_on_holdout, score_all_on_holdout=score_all_on_holdout,
    )
    assert result.selected.name == winner
    expected_groups = (
        {"Occurrence only", "Late weighting"} if disjoint_groups or score_all_on_holdout else {winner, "All inputs"}
    )
    assert {replay.variant.name for replay in result.ranked if replay.holdout} == expected_groups
    first_holdout = next(index for index, call in enumerate(calls) if call[0] == "Holdout")
    assert all(phase == "Development" and day < result.holdout_start for phase, _, day in calls[:first_holdout])
    assert all(phase == "Holdout" and day >= result.holdout_start for phase, _, day in calls[first_holdout:])
    expected_dates = [row.date.day for row in result.ranked[0].development]
    assert all([row.date.day for row in variant.development] == expected_dates for variant in result.ranked)


def test_input_sweep_publishes_all_subsets_on_shared_dates(verified: VerifiedHistory, tmp_path: Path, monkeypatch) -> None:
    def fixed_fit(inputs, target, config):
        return (FAIR_PROBABILITY,) * NUMBERS, config.seed + target.day.toordinal(), 0.25

    monkeypatch.setattr(backtest, "fit_on_date", fixed_fit)
    run = run_input_sweep(verified, tmp_path / "sweep", CONFIG)
    comparison, = run.glob("comparison-*")
    saved, manifest = load_comparison(comparison)
    variants = input_subsets(CONFIG.windows)
    assert [sum(len(variant.feature_ids) == size for variant in variants) for size in range(1, 7)] == [
        6, 15, 20, 15, 6, 1,
    ]
    assert saved.history.sha256 == verified.history.sha256
    assert manifest["synthetic"] and manifest["metric"] == "ticket_hits"
    assert len(manifest["ranked"]) == len(variants) == 63
    assert {tuple(row["feature_ids"]) for row in manifest["ranked"]} == {variant.feature_ids for variant in variants}
    assert {row["name"]: row["input_size"] for row in manifest["ranked"]}["Last-hit age"] == 2 * NUMBERS
    assert all(row["holdout"] for row in manifest["ranked"])

    forecasts = json.loads((comparison / "forecasts.json").read_text(encoding="utf-8"))
    expected_replay = backtest.split_replay(backtest.prepare_replay(verified.history.draws, CONFIG), CONFIG)
    for phase, targets in (("Development", expected_replay.development), ("Holdout", expected_replay.holdout)):
        grouped = {
            variant.name: [(row["date"]["day"], row["uniform_ticket"]) for row in forecasts
                           if row["phase"] == phase and row["variant"] == variant.name]
            for variant in variants
        }
        reference = grouped[variants[0].name]
        assert [day for day, _ in reference] == [target.day.isoformat() for target in targets]
        assert all(rows == reference for rows in grouped.values())
    double_draw = [row for row in forecasts if row["date"]["day"] == "2000-01-09"]
    assert len(double_draw) == 63 and all(len(row["scores"]) == 2 for row in double_draw)
    report = (run / "report.md").read_text(encoding="utf-8")
    assert "Highest observed holdout score" in report
    assert len([line for line in report.splitlines() if line.startswith("| ")]) == 65


def test_study_inputs_transform_age_and_center_only_study_frequencies() -> None:
    draws = (
        Draw(date(2000, 1, 1), 1, (1, 2, 3, 4, 5, 6), "main"),
        Draw(date(2000, 1, 2), 1, (7, 8, 9, 10, 11, 12), "main"),
        Draw(date(2000, 1, 3), 1, (1, 2, 3, 4, 5, 12), "main"),
    )
    existing = build_features(draws, (1, 2))
    log_age = encode_freshness_rows(existing, "log_age")
    study = encode_freshness_rows(existing, "study_scaling")
    age = feature_columns(("age",))
    expected_ages = torch.tensor([[0, 1, 1], [1, 0, 2], [0, 1, 3]], dtype=torch.float32)
    torch.testing.assert_close(log_age.values[:, [age[0], age[6], age[48]]], expected_ages.log1p())
    torch.testing.assert_close(study.values[:, age], log_age.values[:, age])
    torch.testing.assert_close(log_age.values[:, age[NUMBERS:]], existing.unseen.float())
    for feature_id in ("long_frequency", "ewma"):
        columns = feature_columns((feature_id,))
        torch.testing.assert_close(study.values[:, columns], existing.values[:, columns] - FAIR_PROBABILITY)
        torch.testing.assert_close(log_age.values[:, columns], existing.values[:, columns])
    kept = feature_columns(("occurrence", "short_frequency", "full_history_frequency"))
    torch.testing.assert_close(study.values[:, kept], existing.values[:, kept])


def test_study_scaling_pools_training_values_and_zeroes_constant_columns() -> None:
    training = torch.tensor([[[1., 3., 2., 1.], [5., 7., 2., 0.]],
                             [[9., 11., 2., 0.], [13., 15., 2., 1.]]])
    forecast = torch.tensor([[[17., 19., 8., 1.], [21., 23., 9., 0.]]])
    scaled_training, scaled_forecast = backtest.standardize_training_prefix(training, forecast, ((0, 2), (2, 3)))
    torch.testing.assert_close(scaled_training[..., :2], (training[..., :2] - 8) / 21 ** 0.5)
    torch.testing.assert_close(scaled_forecast[..., :2], (forecast[..., :2] - 8) / 21 ** 0.5)
    torch.testing.assert_close(scaled_training[..., 2], torch.zeros_like(training[..., 2]))
    torch.testing.assert_close(scaled_forecast[..., 2], torch.zeros_like(forecast[..., 2]))
    torch.testing.assert_close(scaled_training[..., 3], training[..., 3])
    torch.testing.assert_close(scaled_forecast[..., 3], forecast[..., 3])
    assert training[0, 0].tolist() == [1, 3, 2, 1]
    assert forecast[0, 0].tolist() == [17, 19, 8, 1]


def test_study_scaler_and_forecast_use_history_before_the_whole_target_date(
    verified: VerifiedHistory, monkeypatch,
) -> None:
    original_scaler = backtest.standardize_training_prefix
    scaled = []

    def observe_scaler(training, forecast, blocks):
        transformed = original_scaler(training, forecast, blocks)
        scaled.append(transformed)
        return transformed

    monkeypatch.setattr(backtest, "standardize_training_prefix", observe_scaler)
    recipe = next(recipe for recipe in freshness_recipes(CONFIG)
                  if recipe.input_set == "Study inputs" and recipe.encoding == "study_scaling")

    def forecast_on_double_draw(draws):
        features = encode_freshness_rows(build_features(draws, CONFIG.windows), recipe.encoding)
        prepared = prepare_freshness_variant(backtest.prepare_replay_from_features(draws, CONFIG, features), recipe)
        assert prepared.standardize_blocks == ((0, 49), (49, 98), (147, 196))
        target = next(item for item in prepared.dates if item.stop - item.start == 2)
        return backtest.replay_date(draws, prepared, target, CONFIG, variant=recipe.variant.name, phase="Development")

    original = forecast_on_double_draw(verified.history.draws)
    altered = list(verified.history.draws)
    for index in (original.date.start, original.date.start + 1, len(altered) - 1):
        altered[index] = replace(altered[index], numbers=(1, 2, 3, 4, 5, 6))
    changed = forecast_on_double_draw(tuple(altered))
    assert len(original.scores) == len(changed.scores) == 2
    assert original.probabilities == changed.probabilities
    assert original.ticket == changed.ticket
    for before, after in zip(*scaled, strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)


def test_freshness_study_publishes_nine_matched_replays(verified: VerifiedHistory, tmp_path: Path, monkeypatch) -> None:
    def fixed_fit(inputs, target, config):
        return (FAIR_PROBABILITY,) * NUMBERS, config.seed + target.day.toordinal(), 0.5

    monkeypatch.setattr(backtest, "fit_on_date", fixed_fit)
    run = run_freshness_study(verified, tmp_path / "study", CONFIG)
    comparison, = run.glob("comparison-*")
    _, manifest = load_comparison(comparison)
    study = json.loads((run / "study.json").read_text(encoding="utf-8"))
    assert manifest["metric"] == "ticket_hits" and manifest["synthetic"]
    assert manifest["selected"] == "2-draw frequency + last-hit age (Current)"
    assert len(manifest["ranked"]) == len(study["recipes"]) == 9
    assert len(study["paired_holdout_against_current"]) == 6
    for paired in study["paired_holdout_against_current"].values():
        assert paired["control"].endswith("(Current)")
        assert paired["gains"] == {"mean_hits": [0, 0, 0], "brier": [0, 0, 0]}
    forecasts = json.loads((comparison / "forecasts.json").read_text(encoding="utf-8"))
    for phase in ("Development", "Holdout"):
        targets = [
            [(row["date"]["day"], row["uniform_ticket"], [score["draw_key"] for score in row["scores"]])
             for row in forecasts if row["phase"] == phase and row["variant"] == recipe["variant"]["name"]]
            for recipe in study["recipes"]
        ]
        assert targets[0] and all(rows == targets[0] for rows in targets)
    assert "Paired diagnostic holdout gains" in (run / "report.md").read_text(encoding="utf-8")


def test_seeded_replay_snapshot_and_legacy_full_control(verified: VerifiedHistory, tmp_path: Path) -> None:
    result = run_feature_comparison(verified, (OCCURRENCE_ONLY,), "brier", CONFIG)
    legacy = run_backtest(verified, CONFIG)
    control = next(replay for replay in result.ranked if replay.variant == ALL_INPUTS)
    assert legacy.holdout_start == result.holdout_start
    for actual, expected in zip((*control.development, *control.holdout), legacy.forecasts, strict=True):
        assert replace(actual, variant=expected.variant, fit_seconds=expected.fit_seconds) == expected
    custom = next(replay for replay in result.ranked if replay.variant == OCCURRENCE_ONLY)
    assert all((first.date, first.seed, first.uniform_ticket) == (second.date, second.seed, second.uniform_ticket)
               for first, second in zip(custom.development, control.development, strict=True))
    assert all(len(set(row.ticket)) == DRAW_SIZE and sum(row.probabilities) == pytest.approx(DRAW_SIZE)
               for row in custom.development)
    same_day = next(row for row in custom.development if len(row.scores) == 2)
    altered_draws = list(verified.history.draws)
    altered_draws[same_day.date.start] = replace(altered_draws[same_day.date.start], numbers=(1, 2, 3, 4, 5, 6))
    altered_draws[-1] = replace(altered_draws[-1], numbers=(1, 2, 3, 4, 5, 6))
    changed = replace(verified, history=replace(verified.history, draws=tuple(altered_draws)))
    rerun = run_feature_comparison(changed, (OCCURRENCE_ONLY,), "brier", CONFIG)
    changed_custom = next(replay for replay in rerun.ranked if replay.variant == OCCURRENCE_ONLY)
    earlier = next(row for row in changed_custom.development if row.date == same_day.date)
    assert earlier.probabilities == same_day.probabilities
    assert earlier.ticket == same_day.ticket

    saved = save_comparison(tmp_path, verified, result, 0.5)
    recorded, manifest = load_comparison(saved)
    assert recorded.history.sha256 == verified.history.sha256
    assert manifest["synthetic"] and manifest["selected"] == result.selected.name
    assert manifest["config"]["seed"] == CONFIG.seed
    assert manifest["ranked"][0]["holdout_intervals"]
    forecast_file = saved / "forecasts.json"
    payload = json.loads(forecast_file.read_text(encoding="utf-8"))
    assert {row["variant"] for row in payload} == {"Occurrence only", "All inputs"}
    assert any([score["draw_key"] for score in row["scores"]] == ["2000-01-09:1", "2000-01-09:2"] for row in payload)
    forecast_file.write_bytes(forecast_file.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="fingerprints"):
        load_comparison(saved)

    legacy_saved = save_run(tmp_path, verified, legacy, CONFIG, 0.5)
    _, _, reopened, legacy_manifest = load_run(legacy_saved)
    assert legacy_manifest["schema_version"] == 3
    assert reopened.forecasts == legacy.forecasts


def _wait_for_job(api: DesktopApi) -> dict:
    end = monotonic() + 10
    while monotonic() < end:
        status = api.get_status()
        if status["state"] in {"complete", "cancelled", "failed"}:
            return status
        sleep(0.01)
    pytest.fail("Desktop comparison job did not finish")


def test_json_bundle_preserves_draws_and_rejects_an_edited_snapshot(verified: VerifiedHistory, tmp_path: Path) -> None:
    bundle = save_history_bundle(tmp_path / "bundle", verified)
    assert list(bundle.parent.iterdir()) == [bundle]
    reopened = load_verified_history(bundle)
    assert reopened.history.draws == verified.history.draws
    assert reopened.history.synthetic
    assert reopened.reconciliation["rows"] == verified.reconciliation["rows"]
    assert reopened.reconciliation["source_snapshot_sha256"] == verified.history.sha256

    document = json.loads(bundle.read_text(encoding="utf-8"))
    document["lotto_results"]["draws"][0]["numbers"] = [1, 2, 3, 4, 5, 6]
    write_json(bundle, document)
    with pytest.raises(ValueError, match="fingerprint"):
        load_verified_history(bundle)


def test_json_bundle_works_in_desktop_and_saved_replays(verified: VerifiedHistory, tmp_path: Path) -> None:
    bundle = save_history_bundle(tmp_path / "bundle", verified)
    output = tmp_path / "outputs"
    api = DesktopApi(output, lambda: bundle, CONFIG)
    try:
        chosen = api.choose_history()
        assert chosen["ok"] and chosen["value"]["filename"] == bundle.name
        assert not api.start_comparison([], "brier")["ok"]
        history_group = {"name": "Full-history frequency", "feature_ids": ["full_history_frequency"]}
        rejected = api.start_comparison([
            history_group,
            {"name": "Shared input", "feature_ids": ["ewma", "full_history_frequency"]},
        ], "brier")
        assert not rejected["ok"] and "Assign each input to one group" in rejected["error"]
        assert api.get_status()["state"] == "idle"
        groups = [history_group, {"name": "Age and EWMA", "feature_ids": ["age", "ewma"]}]
        assert api.start_comparison(groups, "brier")["ok"]
        complete = _wait_for_job(api)
        assert complete["state"] == "complete", complete
        directory = output / complete["run_id"]
        assert {file.name for file in directory.iterdir()} == {VERIFIED_JSON, "manifest.json", "forecasts.json"}
        rebound, manifest = load_comparison(directory)
        assert manifest["schema_version"] == 2
        assert rebound.history.draws == verified.history.draws
        assert {variant["name"]: variant["input_size"] for variant in manifest["ranked"]} == {
            "Full-history frequency": 49, "Age and EWMA": 147,
        }
        forecasts = json.loads((directory / "forecasts.json").read_text(encoding="utf-8"))
        for phase in ("Development", "Holdout"):
            dates_and_uniform_tickets = [
                [(row["date"]["day"], row["uniform_ticket"]) for row in forecasts
                 if row["phase"] == phase and row["variant"] == group["name"]]
                for group in groups
            ]
            assert dates_and_uniform_tickets[0] == dates_and_uniform_tickets[1]
            assert dates_and_uniform_tickets[0]
        assert all(variant["holdout"] for variant in manifest["ranked"])
        assert api.open_comparison(complete["run_id"])["ok"]
        assert api.use_comparison_history(complete["run_id"])["ok"]

        snapshot = directory / VERIFIED_JSON
        snapshot.write_bytes(snapshot.read_bytes() + b"\n")
        with pytest.raises(ValueError, match="fingerprints"):
            load_comparison(directory)
    finally:
        api._shutdown()

    imported = load_verified_history(bundle)
    result = run_backtest(imported, CONFIG)
    saved = save_run(output, imported, result, CONFIG, 0.5)
    assert {file.name for file in saved.iterdir()} == {VERIFIED_JSON, "manifest.json", "forecasts.json"}
    restored, _, replay, run_manifest = load_run(saved)
    assert run_manifest["schema_version"] == 4
    assert restored.history.draws == verified.history.draws
    assert replay.forecasts == result.forecasts


def test_desktop_jobs_cancel_fail_retry_and_reopen(verified: VerifiedHistory, tmp_path: Path, monkeypatch) -> None:
    api = DesktopApi(tmp_path / "outputs", lambda: verified.history.path, CONFIG)
    entered, release = Event(), Event()
    real_replay = comparison.replay_date
    variants = [{"name": "Occurrence only", "feature_ids": ["occurrence"]}]

    def waiting_replay(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return real_replay(*args, **kwargs)

    try:
        assert api.choose_history()["ok"]
        assert api.open_comparison("comparison-../outside")["ok"] is False
        monkeypatch.setattr(comparison, "replay_date", waiting_replay)
        assert api.start_comparison(variants, "brier")["ok"]
        assert entered.wait(5)
        assert not api.start_comparison(variants, "brier")["ok"]
        assert api.cancel_comparison()["state"] == "cancelling"
        release.set()
        assert _wait_for_job(api)["state"] == "cancelled"
        assert api.list_comparisons()["value"] == []

        monkeypatch.setattr(comparison, "replay_date", real_replay)
        assert api.start_comparison(variants, "ticket_hits")["ok"]
        complete = _wait_for_job(api)
        assert complete["state"] == "complete", complete
        saved = api.list_comparisons()["value"]
        assert len(saved) == 1 and saved[0]["metric"] == "ticket_hits"
        assert api.open_comparison(complete["run_id"])["ok"]
        assert api.use_comparison_history(complete["run_id"])["ok"]

        def failing_replay(*args, **kwargs):
            raise ValueError("Synthetic fit failure")

        monkeypatch.setattr(comparison, "replay_date", failing_replay)
        assert api.start_comparison(variants, "brier")["ok"]
        failed = _wait_for_job(api)
        assert (failed["state"], failed["error"]) == ("failed", "Synthetic fit failure")
        assert api.list_comparisons()["value"] == saved
    finally:
        release.set()
        api._shutdown()


def test_desktop_freshness_study_cancels_and_reopens(
    verified: VerifiedHistory, tmp_path: Path, monkeypatch,
) -> None:
    output = tmp_path / "outputs"
    api = DesktopApi(output, lambda: verified.history.path, CONFIG)
    entered, release = Event(), Event()

    def fixed_fit(inputs, target, config):
        entered.set()
        assert release.wait(5)
        return (FAIR_PROBABILITY,) * NUMBERS, config.seed + target.day.toordinal(), 0.1

    monkeypatch.setattr(backtest, "fit_on_date", fixed_fit)
    try:
        assert not api.start_freshness_study()["ok"]
        assert api.choose_history()["ok"]
        assert api.start_freshness_study()["ok"]
        assert entered.wait(5)
        assert api.get_status()["progress"]["variant_count"] == 9
        concurrent = api.start_comparison([{"name": "Occurrence", "feature_ids": ["occurrence"]}], "brier")
        assert not concurrent["ok"] and concurrent["error"] == "A comparison is already running"
        assert api.cancel_comparison()["state"] == "cancelling"
        release.set()
        assert _wait_for_job(api)["state"] == "cancelled"
        assert api.list_comparisons()["value"] == []

        assert api.start_freshness_study()["ok"]
        finished = _wait_for_job(api)
        assert finished["state"] == "complete", finished
        run_id = finished["run_id"]
        assert run_id.startswith("freshness-input-study-")
        study = api.open_comparison(run_id)["value"]
        assert study["study"] and study["run_id"] == run_id
        assert len(study["ranked"]) == 9 and all(row["holdout"] for row in study["ranked"])
        matched = study["study_details"]["matched_gains"]
        assert len(matched) == 6 and all(item["gains"]["mean_hits"] == [0, 0, 0] for item in matched.values())
        assert api.list_comparisons()["value"][0]["study"]
        assert api.use_comparison_history(run_id)["value"]["sha256"] == verified.history.sha256
        assert not api.open_comparison(f"{run_id}/../{run_id}")["ok"]
        assert (output / run_id / "report.md").is_file()
    finally:
        release.set()
        api._shutdown()


def test_desktop_custom_groups_train_and_save_selectable_study_inputs(
    verified: VerifiedHistory, tmp_path: Path, monkeypatch,
) -> None:
    output = tmp_path / "outputs"
    api = DesktopApi(output, lambda: verified.history.path, CONFIG)
    draws = verified.history.draws
    raw = build_features(draws, CONFIG.windows)
    expected_cases = {
        ("Full freshness", "log_age"),
        ("Study inputs", "study_scaling"),
    }
    expected = {}
    for recipe in freshness_recipes(CONFIG):
        if (recipe.input_set, recipe.encoding) in expected_cases:
            features = encode_freshness_rows(raw, recipe.encoding)
            prepared = backtest.prepare_replay_from_features(draws, CONFIG, features)
            expected[recipe.variant.input_size] = prepare_freshness_variant(prepared, recipe)
    tested = set()

    def inspect_fit(inputs, target, config):
        width = inputs.training.shape[-1]
        reference = expected[width]
        torch.testing.assert_close(inputs.training[:target.train_count], reference.training[:target.train_count],
                                   rtol=0, atol=0)
        torch.testing.assert_close(inputs.windows[target.window_start], reference.windows[target.window_start],
                                   rtol=0, atol=0)
        assert inputs.standardize_blocks == reference.standardize_blocks
        tested.add(width)
        return (FAIR_PROBABILITY,) * NUMBERS, config.seed + target.day.toordinal(), 0.1

    monkeypatch.setattr(backtest, "fit_on_date", inspect_fit)
    new_ids = {"log_age", "study_age", "study_long_frequency", "study_ewma"}
    full_log_age = tuple("log_age" if feature == "age" else feature for feature in ALL_INPUTS.feature_ids)
    try:
        catalog = api.get_setup()["features"]
        assert {feature["id"] for feature in catalog if feature["source_id"]} == new_ids
        assert api.choose_history()["ok"]
        assert not api.start_comparison([
            {"name": "First", "feature_ids": ["log_age"]},
            {"name": "Second", "feature_ids": ["log_age"]},
        ], "ticket_hits")["ok"]
        assert api.start_comparison([
            {"name": "Full with log age", "feature_ids": list(full_log_age)},
            {"name": "Study scaled", "feature_ids": ["study_ewma", "study_age", "study_long_frequency"]},
        ], "ticket_hits")["ok"]
        finished = _wait_for_job(api)
        assert finished["state"] == "complete", finished
        manifest = api.open_comparison(finished["run_id"])["value"]
        assert tested == {343, 196}
        assert all(row["holdout"] for row in manifest["ranked"])
        assert {feature["id"] for feature in manifest["encoded_inputs"]} == new_ids
        assert {tuple(row["feature_ids"]) for row in manifest["ranked"]} == {
            full_log_age, ("study_long_frequency", "study_age", "study_ewma"),
        }
        assert api.use_comparison_history(finished["run_id"])["ok"]
    finally:
        api._shutdown()
