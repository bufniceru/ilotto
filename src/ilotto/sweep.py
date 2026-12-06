"""Replay every nonempty subset of the LSTM input catalog."""

from collections.abc import Callable
from itertools import combinations
from math import fsum
from pathlib import Path
from time import perf_counter
from typing import Any

from ilotto.artifacts import staged_run
from ilotto.backtest import FAIR_BRIER, FAIR_HITS, BacktestConfig, DateForecast
from ilotto.comparison import ComparisonProgress, FeatureComparison, FeatureVariant, run_feature_comparison
from ilotto.comparison_runs import load_comparison, save_comparison
from ilotto.features import WINDOWS, feature_catalog
from ilotto.history import VerifiedHistory


def input_subsets(windows: tuple[int, int] = WINDOWS) -> tuple[FeatureVariant, ...]:
    """Use one selectable catalog entry per input, including age with its unseen flag."""
    catalog = feature_catalog(windows)
    return tuple(
        FeatureVariant(" + ".join(feature.name for feature in subset), tuple(feature.id for feature in subset))
        for size in range(1, len(catalog) + 1)
        for subset in combinations(catalog, size)
    )


def _validate_replays(result: FeatureComparison, candidates: tuple[FeatureVariant, ...]) -> None:
    if len(result.ranked) != len(candidates) or {row.variant for row in result.ranked} != set(candidates):
        raise ValueError("The sweep did not score every input combination exactly once")

    reference = result.ranked[0]
    for phase, dates in (("Development", reference.development), ("Holdout", reference.holdout)):
        if not dates:
            raise ValueError(f"{phase} has no scored dates")
        expected = tuple((forecast.date, forecast.uniform_ticket) for forecast in dates)
        for replay in result.ranked:
            forecasts = replay.development if phase == "Development" else replay.holdout
            actual = tuple((forecast.date, forecast.uniform_ticket) for forecast in forecasts)
            if actual != expected:
                raise ValueError(f"{phase} targets or uniform tickets differ for {replay.variant.name}")


def _total_hits(forecasts: tuple[DateForecast, ...]) -> int:
    return sum(score.hits for forecast in forecasts for score in forecast.scores)


def _render_report(result: FeatureComparison, manifest: dict[str, Any], comparison_id: str) -> str:
    selected = manifest["ranked"][0]
    development = selected["development"]
    holdout = selected["holdout"]
    holdout_hits = {row.variant: _total_hits(row.holdout) for row in result.ranked}
    holdout_rank: dict[int, int] = {}
    for rank, hits in enumerate(sorted(holdout_hits.values(), reverse=True), start=1):
        holdout_rank.setdefault(hits, rank)
    highest_hits = max(holdout_hits.values())
    leaders = [variant.name for variant, hits in holdout_hits.items() if hits == highest_hits]
    draw_count = holdout["draw_count"]

    lines = [
        "# Lotto 6/49 input combination sweep",
        "",
        f"**Development winner** — {result.selected.name} averaged **{development['mean_hits']:.3f}** "
        f"hits per draw on development and **{holdout['mean_hits']:.3f}** on holdout.",
        "",
        f"**Highest observed holdout score** — **{highest_hits / draw_count:.3f}** "
        f"({highest_hits} hits across {draw_count} draws).",
        "",
        *(f"- {name}" for name in leaders),
        "",
        "The holdout leaderboard is exploratory because it compares all combinations on the same later draws.",
        "",
        "## Baselines and uncertainty",
        "",
        f"The fair-draw benchmarks are 6/49 per number, {FAIR_BRIER:.8f} for Brier score, "
        f"and 36/49 ({FAIR_HITS:.3f}) hits per ticket. The shared sampled uniform tickets averaged "
        f"{development['uniform_mean_hits']:.3f} hits on development and "
        f"{holdout['uniform_mean_hits']:.3f} on holdout.",
        "",
    ]
    for interval in selected["holdout_intervals"]:
        if interval["metric"].startswith("Hits"):
            lines.append(
                f"- Development winner on holdout, {interval['metric'].lower()} — "
                f"{interval['difference']:+.3f} hits per draw "
                f"(95% interval {interval['lower']:+.3f} to {interval['upper']:+.3f})."
            )
    lines.extend((
        "",
        "## Evaluation",
        "",
        f"- History SHA-256 `{manifest['history_sha256']}` with {manifest['draw_count']} draws from "
        f"{manifest['first_draw']} through {manifest['last_draw']}. "
        f"History type is {'synthetic' if manifest['synthetic'] else 'historical'}.",
        f"- Development runs from {development['first_date']} through {development['last_date']} "
        f"across {development['draw_count']} draws on {development['date_count']} dates.",
        f"- Holdout runs from {holdout['first_date']} through {holdout['last_date']} "
        f"across {draw_count} draws on {holdout['date_count']} dates.",
        f"- The cutoff is the {manifest['date_cutoff']}. Seed {result.config.seed} and "
        f"{result.config.threads} CPU threads. Replay took {manifest['replay_seconds'] / 60:.1f} minutes.",
        "- Development rank uses mean ticket hits, then fewer model inputs, then the feature ID tuple. "
        "Holdout rank uses mean hits and gives equal scores equal rank.",
        "- Fit time sums the elapsed seconds for model fitting and inference on CPU. "
        "The Brier score averages squared error across the 49 per-number estimates.",
        f"- [Run manifest]({comparison_id}/manifest.json) and "
        f"[per-date forecasts]({comparison_id}/forecasts.json).",
        "",
        "## All input combinations",
        "",
        "| Dev rank | Holdout rank | Inputs | Columns | Dev hits | Dev mean | Dev Brier | Dev fit (s) | "
        "Holdout hits | Holdout mean | Holdout Brier | Holdout fit (s) |",
        "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ))
    for rank, (replay, row) in enumerate(zip(result.ranked, manifest["ranked"], strict=True), start=1):
        dev_metrics, holdout_metrics = row["development"], row["holdout"]
        total = holdout_hits[replay.variant]
        lines.append(
            f"| {rank} | {holdout_rank[total]} | {replay.variant.name} | {row['input_size']} | "
            f"{_total_hits(replay.development)} | {dev_metrics['mean_hits']:.3f} | {dev_metrics['brier']:.8f} | "
            f"{fsum(forecast.fit_seconds for forecast in replay.development):.1f} | "
            f"{total} | {holdout_metrics['mean_hits']:.3f} | {holdout_metrics['brier']:.8f} | "
            f"{fsum(forecast.fit_seconds for forecast in replay.holdout):.1f} |"
        )
    return "\n".join(lines) + "\n"


def run_input_sweep(
    verified: VerifiedHistory,
    parent: Path,
    config: BacktestConfig = BacktestConfig(),
    *,
    progress: Callable[[ComparisonProgress], None] | None = None,
) -> Path:
    """Train every subset and publish a leaderboard with the verified replay artifacts."""
    candidates = input_subsets(config.windows)
    started = perf_counter()
    result = run_feature_comparison(
        verified, candidates, "ticket_hits", config,
        include_full_control=False, score_all_on_holdout=True, progress=progress,
    )
    elapsed = perf_counter() - started
    _validate_replays(result, candidates)

    with staged_run(parent, "input-sweep") as (staging, destination):
        comparison = save_comparison(staging, verified, result, elapsed)
        _, manifest = load_comparison(comparison)
        (staging / "report.md").write_text(_render_report(result, manifest, comparison.name), encoding="utf-8")
    return destination
