"""Prepare importable report tables from a saved backtest."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from typing import Any

import torch

from ilotto.artifacts import Cell, Table, write_json
from ilotto.backtest import (
    FAIR_BRIER,
    FAIR_HIT_DISTRIBUTION,
    FAIR_HITS,
    FAIR_LOG_LOSS,
    BacktestConfig,
    BacktestResult,
    DateForecast,
    DrawScore,
    paired_intervals,
)
from ilotto.diagnostics import AUDIT_SIMULATIONS, occurrence_tables
from ilotto.features import HALF_LIFE, FeatureHistory
from ilotto.history import DRAW_SIZE, FAIR_PROBABILITY, NUMBERS, Draw, VerifiedHistory
from ilotto.runs import load_run

DATE_FORMAT = "yyyy-mm-dd"
SCORE_FORMAT = "0.000000"
RATE_FORMAT = "0.00%"
_NUMBER_COLUMNS = tuple(f"N{number}" for number in range(1, DRAW_SIZE + 1))


def _ticket(numbers: Iterable[int]) -> str:
    return ", ".join(str(number) for number in numbers)


def _forecast_tables(result: BacktestResult, draws: tuple[Draw, ...]) -> tuple[list[Table], dict[str, int]]:
    selected = {
        forecast.date.day: forecast for forecast in result.forecasts
        if forecast.variant == result.selected
    }
    history_rows: list[tuple[Cell, ...]] = []
    statuses: Counter[str] = Counter()
    for day in result.inputs.dates:
        forecast = selected.get(day.day)
        if day.window_start is None:
            status = "Feature warm-up"
        elif forecast is None:
            status = "Training warm-up"
        else:
            status = "Scored"
        statuses[status] += day.stop - day.start
        for index in range(day.start, day.stop):
            draw = draws[index]
            row = (draw.day.isoformat(), draw.draw_id, draw.key, draw.role, *draw.numbers,
                   status, forecast.phase if forecast else None, day.day.isoformat(),
                   draws[day.start - 1].key if day.start else None, day.train_count)
            if forecast:
                score = forecast.scores[index - day.start]
                row += (forecast.variant, _ticket(forecast.ticket), _ticket(score.matches), score.hits,
                        _ticket(forecast.uniform_ticket), score.uniform_hits, score.brier, FAIR_BRIER,
                        score.log_loss, FAIR_LOG_LOSS, FAIR_HITS)
            else:
                row += (None,) * 11
            history_rows.append(row)

    table_formats = {
        "Date": DATE_FORMAT, "Cutoff date": DATE_FORMAT, "Brier": SCORE_FORMAT,
        "Fair Brier": SCORE_FORMAT, "Log loss": SCORE_FORMAT, "Fair log loss": SCORE_FORMAT,
        "Fair hit mean": "0.0000", "Fit seconds": "0.000",
    }
    forecasts = []
    for forecast in result.forecasts:
        day = forecast.date
        last_key = draws[day.start - 1].key
        for score in forecast.scores:
            draw = draws[score.index]
            forecasts.append((
                draw.day.isoformat(), draw.draw_id, draw.key, forecast.phase, forecast.variant,
                day.day.isoformat(), last_key, day.train_count, forecast.seed, forecast.fit_seconds,
                _ticket(forecast.ticket), _ticket(score.matches), score.hits,
                _ticket(forecast.uniform_ticket), score.uniform_hits, score.brier, FAIR_BRIER,
                score.log_loss, FAIR_LOG_LOSS, FAIR_HITS, *forecast.probabilities,
            ))
    probability_columns = tuple(f"P{number:02d}" for number in range(1, NUMBERS + 1))
    return [
        Table("Draw History", "Verified draws and prediction status", (
            "Date", "Draw ID", "Draw key", "Draw type", *_NUMBER_COLUMNS, "Prediction status",
            "Phase", "Cutoff date", "Last input draw", "Training targets", "Selected model",
            "Predicted ticket", "Matched numbers", "Hits", "Uniform ticket", "Uniform hits",
            "Brier", "Fair Brier", "Log loss", "Fair log loss", "Fair hit mean",
        ), history_rows, table_formats,
            "Each date uses a single cutoff before its first draw. Scored rows show the prediction used for reporting."),
        Table("Forecasts", "Per-draw scores and marginal estimates", (
            "Date", "Draw ID", "Draw key", "Phase", "Model", "Cutoff date", "Last training draw",
            "Training targets", "Fit seed", "Fit seconds", "Predicted ticket", "Matched numbers",
            "Hits", "Uniform ticket", "Uniform hits", "Brier", "Fair Brier", "Log loss",
            "Fair log loss", "Fair hit mean", *probability_columns,
        ), forecasts, {**table_formats, **dict.fromkeys(probability_columns, "0.000%")},
              "P01 to P49 are marginal estimates. Draws on the same date share the fit and the uniform ticket."),
    ], dict(statuses)


def _model_summary(result: BacktestResult) -> tuple[Table, Table]:
    grouped: dict[tuple[str, str], list[DateForecast]] = defaultdict(list)
    for forecast in result.forecasts:
        grouped[forecast.phase, forecast.variant].append(forecast)
    rows = []
    distribution = []
    for (phase, variant), forecasts in grouped.items():
        scores: list[DrawScore] = [score for forecast in forecasts for score in forecast.scores]
        rows.append((
            phase, variant, len(scores), fmean(score.brier for score in scores), FAIR_BRIER,
            fmean(score.log_loss for score in scores), FAIR_LOG_LOSS,
            fmean(score.hits for score in scores), fmean(score.uniform_hits for score in scores), FAIR_HITS,
            forecasts[0].date.day.isoformat(), forecasts[-1].date.day.isoformat(),
        ))
        model_hits = Counter(score.hits for score in scores)
        uniform_hits = Counter(score.uniform_hits for score in scores)
        distribution.extend(
            (phase, variant, count, model_hits[count], uniform_hits[count],
             len(scores) * probability, probability)
            for count, probability in enumerate(FAIR_HIT_DISTRIBUTION)
        )
    return (
        Table("Summary", "Lotto 6/49 freshness backtest", (
            "Phase", "Model", "Draws", "Brier", "Fair Brier", "Log loss", "Fair log loss", "Mean hits",
            "Uniform mean hits", "Fair hit mean", "First date", "Last date",
        ), rows, {
            **dict.fromkeys(("Brier", "Fair Brier", "Log loss", "Fair log loss"), SCORE_FORMAT),
            **dict.fromkeys(("Mean hits", "Uniform mean hits", "Fair hit mean"), "0.0000"),
            **dict.fromkeys(("First date", "Last date"), DATE_FORMAT),
        }, "Brier and log loss average across the 49 numbers. Ticket hits range from zero to six."),
        Table("Ticket Hits", "Observed and expected ticket hit counts", (
            "Phase", "Model", "Hits", "Model draws", "Uniform draws", "Fair expected draws", "Fair probability",
        ), distribution, {"Fair expected draws": "0.000000", "Fair probability": "0.00000%"}),
    )


def _feature_table(draws: tuple[Draw, ...], features: FeatureHistory) -> Table:
    rows = []
    hits, ages, unseen, ewma = (
        features.hits.int().tolist(), features.ages.tolist(),
        features.unseen.tolist(), features.ewma.tolist(),
    )
    short_counts, long_counts = (counts.int().tolist() for counts in features.counts)
    history_rates = (
        features.full_history_frequency.tolist() if features.full_history_frequency is not None else None
    )
    short, long = features.windows
    for i, draw in enumerate(draws):
        short_coverage, long_coverage = min(short, i + 1), min(long, i + 1)
        day = draw.day.isoformat()
        for number, (hit, age, unknown, weight, short_count, long_count) in enumerate(
            zip(hits[i], ages[i], unseen[i], ewma[i], short_counts[i], long_counts[i]), 1
        ):
            row: tuple[Cell, ...] = (
                draw.key, day, number, hit, short_coverage, short_count,
                short_count / short if short_coverage == short else None, long_coverage, long_count,
                long_count / long if long_coverage == long else None, None if unknown else age,
                unknown, i + 1 if unknown else None, age / (age + HALF_LIFE),
                None if unknown else 2 ** (-age / HALF_LIFE), weight,
            )
            if history_rates is not None:
                row += (history_rates[i][number - 1],)
            rows.append(row)
    columns: tuple[str, ...] = (
        "After draw", "Date", "Number", "Hit", f"Coverage {short}", f"Count {short}",
        f"Frequency {short}", f"Coverage {long}", f"Count {long}", f"Frequency {long}",
        "Age", "Unseen", "Unseen age lower bound", "Scaled age", "Last-hit freshness", "EWMA",
    )
    formats = {
        "Date": DATE_FORMAT, f"Frequency {short}": RATE_FORMAT, f"Frequency {long}": RATE_FORMAT,
        "Last-hit freshness": RATE_FORMAT, "EWMA": RATE_FORMAT, "Scaled age": "0.0000",
    }
    if history_rates is not None:
        columns += ("Full-history frequency",)
        formats["Full-history frequency"] = RATE_FORMAT
    return Table("Feature History", "Per-number features after each draw", columns, rows, formats,
        "Ages are in draws. An unseen number has an unknown age and a zero model input with the mask set.")


def _reconciliation_tables(verified: VerifiedHistory) -> list[Table]:
    evidence = verified.reconciliation
    return [
        Table("Reconciliation", "Original and official draw identities", (
            "Official date", "Official key", "Original key", "Draw type", "Winning numbers",
            "Added", "Date corrected", "Draw ID corrected", "Archive month", "Sequence bulletin",
        ), [
            (row["date"], row["official_key"], row["original_key"], row["role"],
             _ticket(row["numbers"]), row["added"], row["date_changed"], row["draw_id_changed"],
             row["month"], row["bulletin"])
            for row in evidence["rows"]
        ], {"Official date": DATE_FORMAT},
              "Archive Months lists the official source for each month. Bulletin links document ambiguous order."),
        Table("Archive Months", "Official archive coverage and source fingerprints", (
            "Month", "Draws in range", "Retrieved at (UTC)", "Response SHA-256", "Official archive",
            "No-draw evidence",
        ), [
            (month["month"], month["draw_count"], month["retrieved_at"], month["response_sha256"],
             month["source"], month["no_draw_evidence"])
            for month in evidence["months"]
        ], {"Retrieved at (UTC)": "yyyy-mm-dd hh:mm:ss"}),
    ]


def _run_info(manifest: dict[str, Any], config: BacktestConfig) -> Table:
    rows = [
        ("Run", manifest["run_id"]), ("History", "Synthetic" if manifest["synthetic"] else "Historical"),
        ("First observed draw", manifest["first_draw"]), ("Last observed draw", manifest["last_draw"]),
        ("Original data SHA-256", manifest["original_sha256"]),
        ("Verified data SHA-256", manifest["history_sha256"]),
        ("First forecast", manifest["first_forecast"]), ("Holdout starts", manifest["holdout_start"]),
        ("Cutoff", manifest["date_cutoff"]), ("Forecast model", manifest["selected"]),
        ("Inputs per draw", manifest["features"][manifest["selected"]]),
        ("Training objective", manifest.get("training_objective", "Binary cross-entropy")),
        ("Fair marginal probability", FAIR_PROBABILITY), ("Fair expected ticket hits", FAIR_HITS),
        ("Half-life in draws", HALF_LIFE), ("Model", manifest["model"]),
        ("Python", manifest["python"]), ("PyTorch", manifest["torch"]), ("Device", manifest["device"]),
        ("Replay seconds", manifest["replay_seconds"]),
        ("Model fit seed", "Base seed plus the target date ordinal"),
        ("Uniform ticket seed", "Base seed × 1,000,003 plus the target date ordinal"),
        ("Bootstrap seed", config.seed + 20_003), ("Audit seed", config.seed + 30_007),
        ("Fair histories", AUDIT_SIMULATIONS),
    ]
    if "ticket_rank_weight" in manifest:
        rows.append(("Ticket ranking loss weight", manifest["ticket_rank_weight"]))
    rows.extend(
        (name.replace("_", " ").capitalize(), ", ".join(map(str, value)) if isinstance(value, tuple) else value)
        for name, value in asdict(config).items()
    )
    return Table("Run Info", "Replay configuration and data provenance", ("Setting", "Value"), rows)


def save_report_data(
    directory: Path, *, progress: Callable[[str], None] | None = None,
) -> Path:
    directory = directory.resolve()
    verified, config, result, manifest = load_run(directory)
    torch.set_num_threads(config.threads)
    draws = verified.history.draws
    summary, hit_distribution = _model_summary(result)
    forecast_tables, status_counts = _forecast_tables(result, draws)
    intervals = Table("Holdout Intervals", "Paired 95% holdout intervals", (
        "Difference", "Observed", "Lower 95%", "Upper 95%",
    ), paired_intervals(result, config), dict.fromkeys(("Observed", "Lower 95%", "Upper 95%"), SCORE_FORMAT),
        f"Moving-block bootstrap over whole dates with {config.bootstrap_samples:,} replicates.")
    if progress:
        progress(f"Running occurrence diagnostics with {AUDIT_SIMULATIONS:,} fair histories")
    tables = [
        summary, forecast_tables[0], *_reconciliation_tables(verified), forecast_tables[1],
        _feature_table(draws, result.inputs.features), hit_distribution, intervals,
        *occurrence_tables(draws, result.inputs.features, config.seed), _run_info(manifest, config),
    ]
    report = directory / "report.json"
    payload = {
        "schema_version": 1,
        "status_counts": status_counts,
        "selected": result.selected,
        "first_draw": manifest["first_draw"],
        "last_draw": manifest["last_draw"],
        "holdout_start": manifest["holdout_start"],
        "tables": [asdict(table) for table in tables],
    }
    with TemporaryDirectory(dir=directory, prefix=".report-") as stage:
        pending = Path(stage) / "report.json"
        write_json(pending, payload)
        pending.replace(report)
    return report
