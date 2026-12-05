"""Rebuild typed Excel source tables from a validated, saved replay."""

import math
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

import torch

from ilotto.artifacts import Cell, Table, publish_json
from ilotto.backtest import (
    DEVELOPMENT,
    FAIR_BRIER,
    FAIR_HIT_DISTRIBUTION,
    FAIR_HITS,
    FAIR_LOG_LOSS,
    HOLDOUT,
    SCORED,
    BacktestConfig,
    BacktestResult,
    DateForecast,
    DrawScore,
    paired_intervals,
)
from ilotto.diagnostics import (
    DATE,
    DECIMAL,
    PERCENT,
    cluster_tables,
    component_tables,
    feature_tables,
    geometry_summary,
    pair_curve,
    rolling_tables,
    spacing_distributions,
)
from ilotto.features import DISPERSION, FEATURE_SETS, OCCURRENCE
from ilotto.history import DRAW_SIZE, FAIR_PROBABILITY, NUMBERS, Draw, VerifiedHistory
from ilotto.runs import load_run

REPORT_VERSION = 1
TICKET_NUMBERS = tuple(f"N{number}" for number in range(1, DRAW_SIZE + 1))
MARGINAL_NAMES = tuple(f"P{number:02d}" for number in range(1, NUMBERS + 1))
SCORE = "0.000000"


@dataclass(frozen=True, slots=True)
class ScoredDraw:
    forecast: DateForecast
    score: DrawScore


def _selection(numbers: Iterable[int]) -> str:
    return " ".join(f"{number:02d}" for number in numbers)


def _window_keys(draws: tuple[Draw, ...], forecast: DateForecast) -> tuple[str, str]:
    start = forecast.date.window_start
    assert start is not None
    return draws[start].key, draws[forecast.date.start - 1].key


def _draw_tables(
    history: VerifiedHistory, result: BacktestResult, config: BacktestConfig,
) -> tuple[Table, Table, Counter[str], Counter[str]]:
    draws = history.draws
    by_draw: dict[tuple[int, str], ScoredDraw] = {}
    detail_rows = []
    for forecast in result.forecasts:
        first_key, last_key = _window_keys(draws, forecast)
        for score in forecast.scores:
            draw = draws[score.index]
            matching_uniform = sorted(set(draw.numbers).intersection(forecast.uniform_ticket))
            detail_rows.append((
                draw.day.isoformat(), draw.draw_id, draw.key, forecast.phase, forecast.variant,
                forecast.date.day.isoformat(), first_key, last_key, forecast.date.train_count,
                forecast.seed, forecast.uniform_seed, forecast.fit_seconds,
                _selection(forecast.ticket), _selection(score.matches) or None, score.hits,
                _selection(forecast.uniform_ticket), _selection(matching_uniform) or None, score.uniform_hits,
                score.brier, score.log_loss, *forecast.probabilities,
            ))
            by_draw[score.index, forecast.variant] = ScoredDraw(forecast, score)
    forecast_columns = (
        "Date", "Draw ID", "Draw key", "Phase", "Model", "Cutoff date", "Window first draw", "Window last draw",
        "Training targets", "Fit seed", "Uniform seed", "Fit seconds", "Predicted ticket", "Matched numbers",
        "Hits", "Uniform ticket", "Uniform matched", "Uniform hits", "Brier", "Log loss", *MARGINAL_NAMES,
    )
    forecast_formats = {
        "Date": DATE, "Cutoff date": DATE, "Fit seconds": DECIMAL, "Brier": SCORE, "Log loss": SCORE,
        **dict.fromkeys(MARGINAL_NAMES, PERCENT),
    }
    forecasts = Table(
        "Forecasts", "Per-draw predictions and scores for both models", forecast_columns, detail_rows,
        forecast_formats,
        "P01 to P49 are marginal estimates. Each date and model shares one fit across all draws on that date.",
    )

    def fields(scored: ScoredDraw | None) -> tuple[Cell, ...]:
        if scored is None:
            return (None,) * 5
        score = scored.score
        return (
            _selection(scored.forecast.ticket), _selection(score.matches) or None, score.hits,
            score.brier, score.log_loss,
        )

    status_counts: Counter[str] = Counter()
    phase_counts: Counter[str] = Counter()
    history_rows = []
    for cutoff in result.inputs.dates:
        status = cutoff.status(config)
        phase = (DEVELOPMENT if cutoff.day < result.holdout_start else HOLDOUT) if status == SCORED else None
        for index in range(cutoff.start, cutoff.stop):
            draw = draws[index]
            source = history.rows[index]
            augmented = by_draw.get((index, DISPERSION))
            status_counts[status] += 1
            if phase:
                phase_counts[phase] += 1
            history_rows.append((
                draw.day.isoformat(), draw.draw_id, draw.key, source.get("original_key"), draw.role, *draw.numbers,
                status, phase, cutoff.day.isoformat(),
                draws[cutoff.window_start].key if cutoff.window_start is not None else None,
                draws[cutoff.start - 1].key if cutoff.start else None,
                cutoff.train_count, source["added"],
                *fields(augmented), *fields(by_draw.get((index, OCCURRENCE))),
                _selection(augmented.forecast.uniform_ticket) if augmented else None,
                augmented.score.uniform_hits if augmented else None,
            ))
    draw_columns = (
        "Date", "Draw ID", "Draw key", "Original key", "Draw type", *TICKET_NUMBERS,
        "Prediction status", "Phase", "Cutoff date", "Window first draw", "Last eligible draw",
        "Training targets", "Archive added",
        "Dispersion ticket", "Dispersion matched", "Dispersion hits", "Dispersion Brier", "Dispersion log loss",
        "Occurrence ticket", "Occurrence matched", "Occurrence hits", "Occurrence Brier", "Occurrence log loss",
        "Uniform ticket", "Uniform hits",
    )
    draw_history = Table(
        "Draw History", "Reconciled draws and prediction status", draw_columns, history_rows,
        {
            "Date": DATE, "Cutoff date": DATE,
            **dict.fromkeys(("Dispersion Brier", "Dispersion log loss", "Occurrence Brier", "Occurrence log loss"), SCORE),
        },
        "Every cutoff is midnight in Europe/Bucharest. A blank ticket marks an unscored draw.",
    )
    return draw_history, forecasts, status_counts, phase_counts


def _score_tables(result: BacktestResult, config: BacktestConfig) -> list[Table]:
    summary = []
    histograms = []
    for phase in (DEVELOPMENT, HOLDOUT):
        for model in FEATURE_SETS:
            forecasts = [f for f in result.forecasts if f.phase == phase and f.variant == model]
            scores = [score for forecast in forecasts for score in forecast.scores]
            summary.append((
                phase, model, len(scores), fmean(score.brier for score in scores), FAIR_BRIER,
                fmean(score.log_loss for score in scores), FAIR_LOG_LOSS, fmean(score.hits for score in scores),
                fmean(score.uniform_hits for score in scores), FAIR_HITS,
                forecasts[0].date.day.isoformat(), forecasts[-1].date.day.isoformat(),
            ))
            model_counts = Counter(score.hits for score in scores)
            uniform_counts = Counter(score.uniform_hits for score in scores)
            histograms.extend(
                (phase, model, hits, model_counts[hits], uniform_counts[hits], len(scores) * probability, probability)
                for hits, probability in enumerate(FAIR_HIT_DISTRIBUTION)
            )
    return [
        Table(
            "Summary", "Lotto 6/49 dispersion backtest",
            ("Phase", "Model", "Draws", "Brier", "Fair Brier", "Log loss", "Fair log loss", "Mean hits",
             "Uniform mean hits", "Fair hit mean", "First date", "Last date"), summary,
            {
                "First date": DATE, "Last date": DATE,
                **dict.fromkeys(("Brier", "Fair Brier", "Log loss", "Fair log loss", "Mean hits",
                                 "Uniform mean hits", "Fair hit mean"), SCORE),
            },
            "Brier and log loss average across the 49 numbers. A fair six-number ticket averages 36/49 hits.",
        ),
        Table(
            "Ticket Hits", "Observed and fair ticket hit distributions",
            ("Phase", "Model", "Hits", "Model draws", "Uniform draws", "Fair expected draws", "Fair probability"),
            histograms, {"Fair expected draws": SCORE, "Fair probability": PERCENT},
            "Counts refer to six-number tickets. The same seeded uniform ticket serves both models on a date.",
        ),
        Table(
            "Holdout Intervals", "Paired holdout differences and 95% intervals",
            ("Comparison", "Metric", "Observed", "Lower 95%", "Upper 95%"),
            paired_intervals(result, config),
            dict.fromkeys(("Observed", "Lower 95%", "Upper 95%"), SCORE),
            f"Moving-block bootstrap by date with {config.bootstrap_samples:,} replicates of blocks of "
            f"{config.bootstrap_block_dates} dates. Lower Brier and log loss indicate better marginal estimates.",
        ),
    ]


def _number_stats(draws: tuple[Draw, ...], result: BacktestResult) -> Table:
    counts = Counter(number for draw in draws for number in draw.numbers)
    holdout = {
        model: [
            (forecast.probabilities, set(draws[score.index].numbers))
            for forecast in result.forecasts if forecast.variant == model and forecast.phase == HOLDOUT
            for score in forecast.scores
        ]
        for model in FEATURE_SETS
    }
    rows = []
    for number in range(1, NUMBERS + 1):
        occurrence = holdout[OCCURRENCE]
        holdout_rate = fmean(number in actual for _, actual in occurrence)
        forecast_columns = []
        for model in FEATURE_SETS:
            scores = [(probabilities[number - 1], number in actual) for probabilities, actual in holdout[model]]
            forecast_columns.extend((
                fmean(p for p, _ in scores), fmean((p - y) ** 2 for p, y in scores),
            ))
        fair_brier = fmean((FAIR_PROBABILITY - (number in actual)) ** 2 for _, actual in occurrence)
        rows.append((
            number, counts[number], counts[number] / len(draws), FAIR_PROBABILITY, len(occurrence),
            holdout_rate, *forecast_columns, fair_brier,
        ))
    return Table(
        "Number Stats", "Observed frequencies and holdout marginal estimates",
        ("Number", "Observed count", "Historical rate", "Fair rate", "Holdout draws", "Holdout rate",
         "Occurrence mean P", "Occurrence Brier", "Dispersion mean P", "Dispersion Brier", "Fair Brier"),
        rows,
        {
            **dict.fromkeys(("Historical rate", "Fair rate", "Holdout rate", "Occurrence mean P", "Dispersion mean P"), PERCENT),
            **dict.fromkeys(("Occurrence Brier", "Dispersion Brier", "Fair Brier"), SCORE),
        },
        "Each row describes one number's inclusion. The holdout fair estimate is 6/49 for every number.",
    )


def _provenance_tables(history: VerifiedHistory, config: BacktestConfig, manifest: dict) -> list[Table]:
    reconciled = [
        (
            draw.day.isoformat(), draw.key, row.get("original_key"), draw.role, _selection(draw.numbers),
            row["added"], row.get("date_changed", False), row.get("draw_id_changed", False),
            row.get("month"), row.get("bulletin"),
        )
        for draw, row in zip(history.draws, history.rows, strict=True)
    ]
    replay_counts = Counter(draw.day.strftime("%Y-%m") for draw in history.draws)
    months = [
        (
            row["month"], row["draw_count"], replay_counts[row["month"]], row.get("retrieved_at"),
            row.get("response_sha256"), row.get("source"), row.get("no_draw_evidence"),
        )
        for row in history.reconciliation["months"]
    ]
    settings = [
        ("Run", manifest["run_id"]), ("History", "Synthetic" if history.source.synthetic else "Historical"),
        ("Source history", manifest["source_name"]), ("Verified snapshot", manifest["archive_name"]),
        ("First draw", manifest["first_draw"]), ("Last draw", manifest["last_draw"]),
        ("Archive through", manifest["archive_through"]), ("Replay through", manifest["replay_through"]),
        ("First forecast", manifest["first_forecast"]), ("Holdout starts", manifest["holdout_start"]),
        ("Draws", manifest["draw_count"]), ("Draw dates", manifest["date_count"]),
        ("Fits", manifest["fit_count"]), ("Cutoff", manifest["date_cutoff"]),
        ("Model", manifest["model"]), ("Occurrence width", FEATURE_SETS[OCCURRENCE]),
        ("Occurrence + Dispersion width", FEATURE_SETS[DISPERSION]),
        ("Radii and thresholds", ", ".join(map(str, manifest["radii_and_thresholds"]))),
        ("Python", manifest["python"]), ("PyTorch", manifest["torch"]), ("Device", manifest["device"]),
        ("Replay seconds", manifest["replay_seconds"]),
        ("Fair marginal probability", FAIR_PROBABILITY), ("Fair ticket mean hits", FAIR_HITS),
        ("Fair six-hit probability", FAIR_HIT_DISTRIBUTION[-1]),
        ("Training and shuffle seeds", "Base seed plus date ordinal"),
        ("Uniform ticket seed", "Base seed × 1,000,003 plus date ordinal"),
        ("Bootstrap seed", config.seed + 20_003), ("Fair history seed", config.seed + 20_004),
        *((name.replace("_", " ").capitalize(), value) for name, value in asdict(config).items()),
        ("Source LF SHA-256", manifest["source_lf_sha256"]), ("Archive LF SHA-256", manifest["archive_lf_sha256"]),
        *((f"{name} SHA-256", digest) for name, digest in manifest["files_sha256"].items()),
    ]
    return [
        Table(
            "Reconciliation", "Original and official draw identities",
            ("Official date", "Official key", "Original key", "Draw type", "Winning numbers", "Added",
             "Date corrected", "Draw ID corrected", "Archive month", "Sequence bulletin"),
            reconciled, {"Official date": DATE},
            "The original key is blank for an archive draw added within the replay period.",
        ),
        Table(
            "Archive Months", "Archived verification and replay coverage",
            ("Month", "Archived draws", "Replay draws", "Retrieved at (UTC)", "Response SHA-256",
             "Official archive", "No-draw evidence"), months, {"Retrieved at (UTC)": "yyyy-mm-dd hh:mm:ss"},
            "Archive coverage extends through the verified snapshot date recorded in Run Info.",
        ),
        Table("Run Info", "Replay configuration and data provenance", ("Setting", "Value"), settings),
    ]


def save_report_data(directory: Path, *, progress: Callable[[str], None] | None = None) -> Path:
    """Reconstruct the source tables with verified forecasts and no model fits."""
    history, config, result, manifest = load_run(directory)
    torch.set_num_threads(config.threads)
    draw_history, forecasts, statuses, phases = _draw_tables(history, result, config)
    summary, hits, holdout = _score_tables(result, config)
    draws = history.draws
    features = result.inputs.features
    geometry = features.geometry
    if progress:
        progress(f"Building geometry tables for {len(draws)} validated draws")
    tables = [
        summary, draw_history, forecasts, hits, holdout, _number_stats(draws, result),
        *feature_tables(draws, features), *component_tables(draws, geometry),
        geometry_summary(draws, geometry), spacing_distributions(draws, geometry), pair_curve(draws),
        *cluster_tables(geometry), *rolling_tables(draws, geometry, config, progress),
        *_provenance_tables(history, config, manifest),
    ]
    for table in tables:
        if any(len(row) != len(table.columns) for row in table.rows):
            raise ValueError(f"{table.name}: report rows disagree with the table schema")
    if not math.isclose(sum(FAIR_HIT_DISTRIBUTION), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Fair ticket hit probabilities do not sum to one")
    destination = directory / "report.json"
    publish_json(destination, {
        "schema_version": REPORT_VERSION,
        "run_id": manifest["run_id"],
        "status_counts": statuses,
        "phase_counts": phases,
        "tables": [asdict(table) for table in tables],
    })
    return destination.resolve()
