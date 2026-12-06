"""Replay the study's input encodings with matched freshness LSTM controls."""

from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from math import fsum
from pathlib import Path
from time import perf_counter
from typing import Any

from ilotto.artifacts import staged_run, write_json
from ilotto.backtest import (
    BacktestConfig,
    DateForecast,
    ReplayInputs,
    moving_block_intervals,
    prepare_replay_from_features,
    split_replay,
)
from ilotto.comparison import (
    ComparisonCancelled,
    ComparisonProgress,
    FeatureVariant,
    compare_prepared_variants,
    project_replay_inputs,
)
from ilotto.comparison_runs import load_comparison, save_comparison
from ilotto.features import FEATURE_IDS, InputEncoding, build_features, encode_freshness_rows, feature_catalog
from ilotto.history import NUMBERS, VerifiedHistory

FRESHNESS_STUDY_PREFIX = "freshness-input-study"
ENCODINGS: dict[InputEncoding, str] = {
    "current": "Current",
    "log_age": "Log age",
    "study_scaling": "Study scaling",
}
STUDY_NUMERIC_BLOCKS = {"long_frequency", "age", "ewma"}


@dataclass(frozen=True, slots=True)
class FreshnessRecipe:
    input_set: str
    encoding: InputEncoding
    variant: FeatureVariant


def freshness_recipes(config: BacktestConfig) -> tuple[FreshnessRecipe, ...]:
    short, _ = config.windows
    input_sets = (
        ("Full freshness", FEATURE_IDS),
        (f"{short}-draw frequency + last-hit age", ("short_frequency", "age")),
        ("Study inputs", ("long_frequency", "age", "ewma")),
    )
    return tuple(
        FreshnessRecipe(name, encoding, FeatureVariant(f"{name} ({label})", feature_ids))
        for name, feature_ids in input_sets
        for encoding, label in ENCODINGS.items()
    )


def prepare_freshness_variant(inputs: ReplayInputs, recipe: FreshnessRecipe) -> ReplayInputs:
    """Project a recipe and locate its numeric blocks in the projected order."""
    projected = project_replay_inputs(inputs, recipe.variant)
    if recipe.encoding != "study_scaling":
        return projected
    offset = 0
    blocks = []
    for feature in feature_catalog(inputs.features.windows):
        if feature.id in recipe.variant.feature_ids:
            if feature.id in STUDY_NUMERIC_BLOCKS:
                blocks.append((offset, offset + NUMBERS))
            offset += feature.width
    return replace(projected, standardize_blocks=tuple(blocks))


def paired_freshness_gains(
    candidate: tuple[DateForecast, ...], current: tuple[DateForecast, ...], config: BacktestConfig,
) -> dict[str, tuple[float, float | None, float | None]]:
    """Measure positive hit and Brier gains over the current encoding on the same draws."""
    deltas = []
    for forecast, reference in zip(candidate, current, strict=True):
        if forecast.date != reference.date or forecast.uniform_ticket != reference.uniform_ticket:
            raise ValueError("Freshness comparison requires the same target dates and uniform tickets")
        hit_gain = 0
        brier_gain = 0.0
        for score, prior in zip(forecast.scores, reference.scores, strict=True):
            if score.index != prior.index:
                raise ValueError("Freshness comparison requires identical target draw IDs")
            hit_gain += score.hits - prior.hits
            brier_gain += prior.brier - score.brier
        deltas.append((len(forecast.scores), hit_gain, brier_gain))

    names = ("mean_hits", "brier")
    if len(deltas) == 1:
        count, *gains = deltas[0]
        return {name: (gain / count, None, None) for name, gain in zip(names, gains, strict=True)}
    return {name: (gain, lower, upper)
            for name, gain, lower, upper in moving_block_intervals(deltas, names, config)}


def _gain_text(interval: tuple[float, float | None, float | None], digits: int) -> str:
    difference, lower, upper = interval
    point = f"{difference:+.{digits}f}"
    if lower is None or upper is None:
        return point
    return f"{point} ({lower:+.{digits}f} to {upper:+.{digits}f})"


def _uniform_interval(
    row: dict[str, Any], metric: str, difference: float, sign: int = 1,
) -> tuple[float, float | None, float | None]:
    interval = next((item for item in row["holdout_intervals"] if item["metric"] == metric), None)
    if interval is None:
        return difference, None, None
    if sign == -1:
        return -interval["difference"], -interval["upper"], -interval["lower"]
    return interval["difference"], interval["lower"], interval["upper"]


def _report(comparison_id: str, manifest: dict[str, Any], study: dict[str, Any]) -> str:
    ranked = manifest["ranked"]
    selected = ranked[0]
    development, holdout = selected["development"], selected["holdout"]
    high = max(row["holdout"]["mean_hits"] for row in ranked)
    leaders = [row["name"] for row in ranked if row["holdout"]["mean_hits"] == high]
    recipe_by_name = {row["variant"]["name"]: row for row in study["recipes"]}
    rows_by_name = {row["name"]: row for row in ranked}
    lines = [
        "# Freshness input encoding study",
        "",
        f"**Development leader** — {selected['name']} at {development['mean_hits']:.3f} mean hits per draw. "
        f"Its diagnostic holdout score was {holdout['mean_hits']:.3f}.",
        "",
        f"**Highest observed diagnostic holdout score** — {high:.3f} mean hits per draw.",
        "",
        *(f"- {name}" for name in leaders),
        "",
        f"Development covers {development['draw_count']} draws from {development['first_date']} "
        f"through {development['last_date']}. The diagnostic holdout covers {holdout['draw_count']} draws "
        f"from {holdout['first_date']} through {holdout['last_date']}. "
        f"History is {'synthetic' if manifest['synthetic'] else 'historical'}.",
        "",
        f"The fair draw expectation is {manifest['fair_hits']:.3f} hits per draw and "
        f"{manifest['fair_brier']:.8f} for per-number Brier score. The shared sampled uniform tickets averaged "
        f"{development['uniform_mean_hits']:.3f} hits on development and {holdout['uniform_mean_hits']:.3f} on holdout.",
        "",
        "Treat the holdout scores as diagnostics. Use later untouched draws for an adoption decision.",
        "",
        "## Results",
        "",
        "| Dev rank | Input set | Encoding | Dev hits | Dev Brier | Dev fit (s) | "
        "Holdout hits | Holdout Brier | Holdout fit (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for index, row in enumerate(ranked, start=1):
        recipe = recipe_by_name[row["name"]]
        fit = recipe["fit_seconds"]
        dev, later = row["development"], row["holdout"]
        lines.append(
            f"| {index} | {recipe['input_set']} | {ENCODINGS[recipe['encoding']]} | "
            f"{dev['mean_hits']:.3f} | {dev['brier']:.8f} | {fit['development']:.1f} | "
            f"{later['mean_hits']:.3f} | {later['brier']:.8f} | {fit['holdout']:.1f} |"
        )
    lines.extend((
        "",
        "## Paired diagnostic holdout gains",
        "",
        f"Positive gains favor the candidate. Parentheses show paired 95% intervals from "
        f"{manifest['config']['bootstrap_samples']:,} resamples of "
        f"{study['holdout_block_dates']}-date blocks when available.",
        "",
        "| Candidate | Compared with | Mean hits gain | Per-number Brier gain |",
        "| --- | --- | ---: | ---: |",
    ))
    for name, paired in study["paired_holdout_against_current"].items():
        row = rows_by_name[name]
        later = row["holdout"]
        gains = paired["gains"]
        fair_hits = _uniform_interval(row, "Hits minus expected uniform", later["mean_hits"] - manifest["fair_hits"])
        fair_brier = _uniform_interval(row, "Brier minus fair", manifest["fair_brier"] - later["brier"], sign=-1)
        sampled_hits = _uniform_interval(
            row, "Hits minus sampled uniform", later["mean_hits"] - later["uniform_mean_hits"],
        )
        lines.extend((
            f"| {name} | {paired['control']} | {_gain_text(gains['mean_hits'], 3)} | {_gain_text(gains['brier'], 8)} |",
            f"| {name} | Fair draw | {_gain_text(fair_hits, 3)} | {_gain_text(fair_brier, 8)} |",
            f"| {name} | Sampled uniform tickets | {_gain_text(sampled_hits, 3)} | — |",
        ))
    lines.extend((
        "",
        f"Seed {manifest['config']['seed']} with {manifest['config']['threads']} CPU threads. "
        f"Replay took {manifest['replay_seconds'] / 60:.1f} minutes.",
        "",
        f"[Recipes](study.json) · [Run manifest]({comparison_id}/manifest.json) · "
        f"[Per-date forecasts]({comparison_id}/forecasts.json)",
    ))
    return "\n".join(lines) + "\n"


def run_freshness_study(
    verified: VerifiedHistory, parent: Path, config: BacktestConfig = BacktestConfig(),
    *,
    progress: Callable[[ComparisonProgress], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    before_publish: Callable[[], None] | None = None,
) -> Path:
    """Replay the nine study cases and publish the comparison with recipe provenance."""
    if not isinstance(verified, VerifiedHistory):
        raise ValueError("The freshness study requires a verified history snapshot")
    started = perf_counter()
    draws = verified.history.draws
    features = build_features(draws, config.windows)
    prepared = {
        encoding: prepare_replay_from_features(draws, config, encode_freshness_rows(features, encoding))
        for encoding in ENCODINGS
    }
    recipes = {recipe.variant: recipe for recipe in freshness_recipes(config)}

    def prepare_variant(variant: FeatureVariant) -> ReplayInputs:
        recipe = recipes[variant]
        return prepare_freshness_variant(prepared[recipe.encoding], recipe)

    result = compare_prepared_variants(
        draws, tuple(recipes), split_replay(prepared["current"], config), "ticket_hits", config,
        prepare_variant, score_all_on_holdout=True, progress=progress, cancelled=cancelled,
    )
    elapsed = perf_counter() - started
    block_dates = min(config.bootstrap_block_dates, max(1, len(result.ranked[0].holdout) // 2))
    interval_config = replace(config, bootstrap_block_dates=block_dates)
    controls = {
        recipes[row.variant].input_set: row for row in result.ranked if recipes[row.variant].encoding == "current"
    }
    paired = {}
    for row in result.ranked:
        recipe = recipes[row.variant]
        if recipe.encoding != "current":
            control = controls[recipe.input_set]
            paired[row.variant.name] = {
                "control": control.variant.name,
                "gains": paired_freshness_gains(row.holdout, control.holdout, interval_config),
            }
    study = {
        "schema_version": 1,
        "study": "studies/Lotto_649_Uniform_Mixture_Model_Study.md",
        "holdout_use": "historical diagnostic",
        "holdout_block_dates": block_dates,
        "encodings": {
            "current": "Existing feature rows",
            "log_age": "log1p of last-hit age or the observed draw count for an unseen number, with the binary flag",
            "study_scaling": (
                "Log age and binary flag. Subtract 6/49 from long-window frequency and EWMA where present. "
                "Use the population mean and standard deviation pooled over each numeric block's training windows, "
                "time steps, and numbers. Map constant blocks to zero. Apply each cutoff's fitted scaling to its "
                "forecast window."
            ),
        },
        "recipes": [
            {
                **asdict(recipes[row.variant]),
                "fit_seconds": {
                    "development": fsum(forecast.fit_seconds for forecast in row.development),
                    "holdout": fsum(forecast.fit_seconds for forecast in row.holdout),
                },
            }
            for row in result.ranked
        ],
        "paired_holdout_against_current": paired,
    }
    if before_publish is not None:
        before_publish()
    elif cancelled is not None and cancelled():
        raise ComparisonCancelled()
    with staged_run(parent, FRESHNESS_STUDY_PREFIX) as (staging, destination):
        comparison = save_comparison(staging, verified, result, elapsed)
        _, manifest = load_comparison(comparison)
        write_json(staging / "study.json", study, pretty=True)
        (staging / "report.md").write_text(_report(comparison.name, manifest, study), encoding="utf-8")
    return destination
