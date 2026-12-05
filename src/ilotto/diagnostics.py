"""Observed draw geometry and comparisons with complete fair histories."""

import math
import random
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from itertools import combinations, pairwise
from statistics import fmean, median, stdev

import torch
from torch import Tensor

from ilotto.artifacts import Cell, Table
from ilotto.backtest import BacktestConfig, percentile
from ilotto.features import DISPERSION_COLUMNS, OCCURRENCE_COLUMNS, FeatureHistory
from ilotto.geometry import (
    MAX_DISTANCE,
    RADII,
    RANK_MEANS,
    RANK_SDS,
    DrawGeometry,
    close_pair_expectation,
    cluster_probability,
    gap_probability,
    match_components,
    nearest_probability,
    rank_probability,
    span_probability,
)
from ilotto.history import DRAW_SIZE, NUMBERS, Draw

DATE = "yyyy-mm-dd"
DECIMAL = "0.0000"
PERCENT = "0.0000%"
ROLLING_WINDOWS = (50, 100, 250)
RANK_NAMES = tuple(f"Rank {rank}" for rank in range(1, DRAW_SIZE + 1))
CLUSTER_NAMES = tuple(f"Clusters h={h}" for h in RADII)


def _number_list(values: Iterable[int]) -> str:
    return ", ".join(map(str, values))


def feature_tables(draws: tuple[Draw, ...], features: FeatureHistory) -> list[Table]:
    cluster_headings = (
        "Count", "Ordered sizes", "Largest", "Singletons", "Multi-number", "Span residual", "Circular count",
    )
    columns = (
        "Draw key", "Date", "Previous key", *RANK_NAMES,
        *(f"Gap {i}" for i in range(1, DRAW_SIZE)),
        *(f"Left rank {i}" for i in range(1, DRAW_SIZE + 1)),
        *(f"Right rank {i}" for i in range(1, DRAW_SIZE + 1)),
        *(f"Nearest rank {i}" for i in range(1, DRAW_SIZE + 1)),
        "Span", "Wrap", "Mean nearest", "Mean pairwise", "Maximum gap", "Max gap share", "Spacing entropy",
        *(f"Close pairs r={r}" for r in RADII),
        *(f"Densest {k} width" for k in range(2, DRAW_SIZE + 1)),
        "Sample variance",
        *(f"{name} h={h}" for h in RADII for name in cluster_headings),
        *(f"Rank {i} change" for i in range(1, DRAW_SIZE + 1)),
        "Wasserstein", "Shape Wasserstein",
    )
    rows = []
    for index, (draw, geometry) in enumerate(zip(draws, features.geometry, strict=True)):
        cluster_values: list[Cell] = []
        for group, residual, circular in zip(
            geometry.clusters, geometry.cluster_residuals, geometry.circular_counts, strict=True,
        ):
            sizes = [len(component.members) for component in group]
            singletons = sizes.count(1)
            cluster_values.extend((
                len(group), _number_list(sizes), max(sizes), singletons,
                len(group) - singletons, residual, circular,
            ))
        rows.append((
            draw.key, draw.day.isoformat(), draws[index - 1].key if index else None,
            *draw.numbers, *geometry.gaps, None, *geometry.gaps, *geometry.gaps, None, *geometry.nearest,
            geometry.span, geometry.wrap, geometry.mean_nearest, geometry.mean_pairwise,
            geometry.max_gap, geometry.max_gap_share, geometry.entropy, *geometry.close_pairs,
            *geometry.densest_widths, geometry.sample_variance, *cluster_values,
            *(geometry.rank_change or (None,) * DRAW_SIZE), geometry.wasserstein, geometry.shape_wasserstein,
        ))
    values = features.values.tolist()
    return [
        Table(
            "Feature History", "Geometry and movement after each draw", columns, rows,
            {
                "Date": DATE, "Max gap share": PERCENT,
                **{name: DECIMAL for name in (
                    "Mean nearest", "Mean pairwise", "Spacing entropy", "Sample variance",
                    "Wasserstein", "Shape Wasserstein", *(f"Span residual h={h}" for h in RADII),
                )},
            },
            "Distances are in number units. Blank movement values mark the first observed draw.",
        ),
        Table(
            "Model Inputs", "Ordered occurrence and dispersion inputs",
            ("Draw key", "Date", *OCCURRENCE_COLUMNS, *DISPERSION_COLUMNS),
            [(draw.key, draw.day.isoformat(), *row) for draw, row in zip(draws, values, strict=True)],
            {"Date": DATE, **{name: DECIMAL for name in DISPERSION_COLUMNS if name != "Lag available"}},
            "The 49 occurrence indicators are followed by 35 dispersion inputs. Rows enter a forecast on later dates.",
        ),
    ]


def component_tables(draws: tuple[Draw, ...], geometry: tuple[DrawGeometry, ...]) -> list[Table]:
    rows = []
    movement = []
    for index, (draw, row) in enumerate(zip(draws, geometry, strict=True)):
        for h_index, (threshold, current) in enumerate(zip(RADII, row.clusters, strict=True)):
            previous = geometry[index - 1].clusters[h_index] if index else ()
            previous_key = draws[index - 1].key if index else None
            matches = match_components(previous, current)
            matched_previous = {match[0] for match in matches.values()}
            for component_index, component in enumerate(current):
                matched = matches.get(component_index)
                previous_component = previous[matched[0]] if matched else None
                rows.append((
                    draw.key, draw.day.isoformat(), threshold, component_index + 1,
                    len(component.members), _number_list(component.members), component.members[0],
                    component.members[-1], component.center, component.span, previous_key,
                    matched[0] + 1 if matched else None, matched[1] if matched else None,
                    component.center - previous_component.center if previous_component else None,
                    "Matched" if matched else ("Appeared" if index else "First observed"),
                ))
            if index:
                movement.append((
                    draw.key, draw.day.isoformat(), previous_key, threshold, len(previous), len(current),
                    len(matches), _number_list(i + 1 for i in range(len(current)) if i not in matches),
                    _number_list(i + 1 for i in range(len(previous)) if i not in matched_previous),
                ))
    return [
        Table(
            "Components", "Linear single-linkage components",
            ("Draw key", "Date", "Threshold", "Component", "Size", "Members", "Left end", "Right end",
             "Center", "Span", "Previous key", "Previous component", "Member Jaccard",
             "Center change", "Status"),
            rows, {"Date": DATE, "Center": "0.0", "Center change": "0.0", "Member Jaccard": PERCENT},
            "Component IDs are left-to-right within a draw and threshold. Match weight is member Jaccard at least 1/3.",
        ),
        Table(
            "Component Movement", "Component appearances and disappearances",
            ("Draw key", "Date", "Previous key", "Threshold", "Previous count", "Current count",
             "Matched count", "Appeared IDs", "Disappeared IDs"), movement, {"Date": DATE},
            "Matches maximize total member Jaccard one-to-one. Ties follow left-to-right component order.",
        ),
    ]


def geometry_summary(draws: tuple[Draw, ...], geometry: tuple[DrawGeometry, ...]) -> Table:
    observed: list[tuple[str, Sequence[float], float | None]] = [
        *((name, [draw.numbers[i] for draw in draws], mean)
          for i, (name, mean) in enumerate(zip(RANK_NAMES, RANK_MEANS, strict=True))),
        *((f"Gap {i + 1}", [row.gaps[i] for row in geometry], (NUMBERS + 1) / (DRAW_SIZE + 1))
          for i in range(DRAW_SIZE - 1)),
        ("Span", [row.span for row in geometry], (DRAW_SIZE - 1) * (NUMBERS + 1) / (DRAW_SIZE + 1)),
        ("Wrap", [row.wrap for row in geometry], NUMBERS - (DRAW_SIZE - 1) * (NUMBERS + 1) / (DRAW_SIZE + 1)),
        ("Mean nearest", [row.mean_nearest for row in geometry], fmean(
            sum(d * nearest_probability(d, sides) for d in range(1, MAX_DISTANCE + 1))
            for sides in (1, 2, 2, 2, 2, 1)
        )),
        ("Mean pairwise", [row.mean_pairwise for row in geometry], (NUMBERS + 1) / 3),
        ("Maximum gap", [row.max_gap for row in geometry], None),
        ("Max gap share", [row.max_gap_share for row in geometry], None),
        ("Spacing entropy", [row.entropy for row in geometry], None),
        ("Sample variance", [row.sample_variance for row in geometry], NUMBERS * (NUMBERS + 1) / 12),
        *((f"Densest {k} width", [row.densest_widths[k - 2] for row in geometry], None)
          for k in range(2, DRAW_SIZE + 1)),
        ("Wasserstein", [row.wasserstein for row in geometry if row.wasserstein is not None], None),
        ("Shape Wasserstein", [row.shape_wasserstein for row in geometry if row.shape_wasserstein is not None], None),
    ]
    for index, threshold in enumerate(RADII):
        groups = [row.clusters[index] for row in geometry]
        fair_count = sum(k * cluster_probability(threshold, k) for k in range(1, DRAW_SIZE + 1))
        observed.extend((
            (f"Clusters h={threshold}", [len(group) for group in groups], fair_count),
            (f"Largest size h={threshold}", [max(len(c.members) for c in group) for group in groups], None),
            (f"Circular count h={threshold}", [row.circular_counts[index] for row in geometry], None),
            (f"Span residual h={threshold}", [row.cluster_residuals[index] for row in geometry], 0.0),
        ))
    rows = [
        (name, len(values), fmean(values), stdev(values) if len(values) > 1 else None,
         min(values), median(values), max(values), fair)
        for name, values, fair in observed if values
    ]
    columns = ("Measure", "Draws", "Mean", "SD", "Minimum", "Median", "Maximum", "Exact fair mean")
    return Table(
        "Geometry Stats", "Distribution summary for the observed history", columns, rows,
        {name: DECIMAL for name in columns[2:]},
        "Exact fair means are shown for measures with a reference calculated here.",
    )


def _distribution_rows(
    metric: str, position: int | None, observations: Iterable[int],
    support: Iterable[int], probability: Callable[[int], float],
) -> list[tuple[Cell, ...]]:
    counts = Counter(observations)
    sample = counts.total()
    rows: list[tuple[Cell, ...]] = []
    for value in support:
        fair_probability = probability(value)
        if counts[value] or fair_probability:
            rows.append((
                metric, position, value, sample, counts[value], counts[value] / sample if sample else None,
                fair_probability, sample * fair_probability,
            ))
    return rows


def spacing_distributions(draws: tuple[Draw, ...], geometry: tuple[DrawGeometry, ...]) -> Table:
    rows = []
    for index in range(DRAW_SIZE):
        rank = index + 1
        pmf = [rank_probability(rank, value) for value in range(1, NUMBERS + 1)]
        rows.extend(_distribution_rows(
            "Rank", rank, (draw.numbers[index] for draw in draws), range(1, NUMBERS + 1),
            lambda value: pmf[value - 1],
        ))
        sides = 1 if index in (0, DRAW_SIZE - 1) else 2
        rows.extend(_distribution_rows(
            "Nearest", rank, (row.nearest[index] for row in geometry), range(1, MAX_DISTANCE + 1),
            lambda value: nearest_probability(value, sides),
        ))
        rows.extend(_distribution_rows(
            "Rank change", rank, (row.rank_change[index] for row in geometry if row.rank_change is not None),
            range(-MAX_DISTANCE, MAX_DISTANCE + 1),
            lambda delta: sum(left * right for left, right in zip(pmf, pmf[abs(delta):])),
        ))
    for index in range(DRAW_SIZE - 1):
        rows.extend(_distribution_rows(
            "Gap", index + 1, (row.gaps[index] for row in geometry), range(1, MAX_DISTANCE + 1),
            gap_probability,
        ))
    rows.extend(_distribution_rows(
        "Span", None, (row.span for row in geometry), range(DRAW_SIZE - 1, NUMBERS), span_probability,
    ))
    rows.extend(_distribution_rows(
        "Wrap", None, (row.wrap for row in geometry), range(1, NUMBERS - DRAW_SIZE + 2),
        lambda value: span_probability(NUMBERS - value),
    ))
    return Table(
        "Rank and Spacing", "Observed and exact fair spacing distributions",
        ("Measure", "Position", "Value", "Sample", "Observed count", "Observed rate", "Fair probability",
         "Expected count"),
        rows, {"Observed rate": PERCENT, "Fair probability": PERCENT, "Expected count": DECIMAL},
        "Rank changes use the difference of two independent fair draws as the reference.",
    )


def pair_curve(draws: tuple[Draw, ...]) -> Table:
    distances = Counter(
        right - left for draw in draws for left, right in combinations(draw.numbers, 2)
    )
    rows = []
    cumulative = 0
    for radius in range(1, MAX_DISTANCE + 1):
        cumulative += distances[radius]
        observed = cumulative / len(draws)
        fair = close_pair_expectation(radius)
        rows.append((radius, cumulative, observed, fair, observed - fair))
    return Table(
        "Close Pairs", "Full close-pair curve",
        ("Radius", "Total close pairs", "Observed mean", "Fair mean", "Mean minus fair"),
        rows, {name: DECIMAL for name in ("Observed mean", "Fair mean", "Mean minus fair")},
        "The curve counts all 15 unordered pairs in each draw. Pair counts at adjacent radii overlap.",
    )


def cluster_tables(geometry: tuple[DrawGeometry, ...]) -> list[Table]:
    distribution_rows = []
    transition_rows = []
    for index, threshold in enumerate(RADII):
        counts = [len(row.clusters[index]) for row in geometry]
        distribution_rows.extend(_distribution_rows(
            "Cluster count", threshold, counts, range(1, DRAW_SIZE + 1),
            lambda value: cluster_probability(threshold, value),
        ))
        transitions = Counter(pairwise(counts))
        from_counts = Counter(counts[:-1])
        for previous in range(1, DRAW_SIZE + 1):
            eligible = from_counts[previous]
            for following in range(1, DRAW_SIZE + 1):
                count = transitions[previous, following]
                fair = cluster_probability(threshold, following)
                transition_rows.append((
                    threshold, previous, following, eligible, count, count / eligible if eligible else None,
                    fair, eligible * fair,
                ))
    formats = {"Observed rate": PERCENT, "Fair probability": PERCENT, "Expected count": DECIMAL}
    return [
        Table(
            "Cluster Counts", "Linear components against the exact fair model",
            ("Measure", "Threshold", "Clusters", "Sample", "Observed count", "Observed rate",
             "Fair probability", "Expected count"),
            distribution_rows, formats, "Singleton components count toward the total.",
        ),
        Table(
            "Cluster Transitions", "Changes in component counts between draws",
            ("Threshold", "Earlier count", "Later count", "Earlier sample", "Transitions",
             "Observed rate", "Fair probability", "Expected count"),
            transition_rows, formats,
            "The fair distribution of the next component count is the same in every earlier state.",
        ),
    ]


def _rolling_mean(prefix: Tensor, window: int) -> Tensor:
    return (prefix[..., window:, :] - prefix[..., :-window, :]) / window


def _prefix(values: Tensor) -> Tensor:
    return torch.cat((torch.zeros_like(values[..., :1, :]), values.cumsum(dim=-2)), dim=-2)


def rolling_tables(
    draws: tuple[Draw, ...], geometry: tuple[DrawGeometry, ...], config: BacktestConfig,
    progress: Callable[[str], None] | None = None,
) -> list[Table]:
    names = (*RANK_NAMES, *CLUSTER_NAMES)
    cluster_probs = [tuple(cluster_probability(h, k) for k in range(1, DRAW_SIZE + 1)) for h in RADII]
    means = [sum(k * p for k, p in enumerate(probs, 1)) for probs in cluster_probs]
    cluster_sds = [
        math.sqrt(sum((k - mean) ** 2 * p for k, p in enumerate(probs, 1)))
        for mean, probs in zip(means, cluster_probs, strict=True)
    ]
    fair_means = torch.tensor((*RANK_MEANS, *means), dtype=torch.float64)
    fair_sds = torch.tensor((*RANK_SDS, *cluster_sds), dtype=torch.float64)
    values = torch.tensor([
        [*draw.numbers, *(len(group) for group in row.clusters)]
        for draw, row in zip(draws, geometry, strict=True)
    ], dtype=torch.float64)
    large_groups = torch.tensor([
        [max(len(c.members) for c in group) >= 3 for group in row.clusters] for row in geometry
    ], dtype=torch.float64)
    windows = [window for window in ROLLING_WINDOWS if window <= len(draws)]
    prefix = _prefix(values)
    large_prefix = _prefix(large_groups)
    rolling_rows = []
    observed_max = -1.0
    observed: tuple[Cell, ...] = ()
    for window in windows:
        rolling = _rolling_mean(prefix, window)
        rates = _rolling_mean(large_prefix, window)
        z = (rolling - fair_means) / (fair_sds / math.sqrt(window))
        for draw, mean, rate, standardized in zip(
            draws[window - 1:], rolling.tolist(), rates.tolist(), z.tolist(), strict=True,
        ):
            rolling_rows.append((draw.key, draw.day.isoformat(), window, *mean, *rate, *standardized))
        flat_index = int(z.abs().argmax())
        position, column = divmod(flat_index, len(names))
        score = float(z[position, column])
        if abs(score) > observed_max:
            last = draws[position + window - 1]
            observed_max = abs(score)
            observed = (
                names[column], window, last.key, float(rolling[position, column]),
                float(fair_means[column]), score, observed_max,
            )
    large_names = tuple(f"Largest at least 3 h={h}" for h in RADII)
    z_names = tuple(f"{name} z" for name in names)
    rolling_table = Table(
        "Rolling Stats", "Causal draw-count rolling statistics",
        ("End draw", "End date", "Window", *names, *large_names, *z_names), rolling_rows,
        {"End date": DATE, **dict.fromkeys((*names, *z_names), DECIMAL), **dict.fromkeys(large_names, PERCENT)},
        "Each complete window ends with the listed draw. The fair z-score uses the exact single-draw SD.",
    )
    if not windows:
        return [rolling_table]

    seed = config.seed + 20_004
    rng = random.Random(seed)
    sample = range(1, NUMBERS + 1)
    thresholds = torch.tensor(RADII)
    maxima: list[float] = []
    for start in range(0, config.audit_samples, 32):
        count = min(32, config.audit_samples - start)
        ranks = torch.tensor([
            sorted(rng.sample(sample, DRAW_SIZE)) for _ in range(count * len(draws))
        ]).reshape(count, len(draws), DRAW_SIZE)
        clusters = 1 + (ranks.diff(dim=-1).unsqueeze(-1) > thresholds).sum(dim=-2)
        fair_prefix = _prefix(torch.cat((ranks, clusters), dim=-1).to(torch.float64))
        max_by_window = [
            ((_rolling_mean(fair_prefix, window) - fair_means) / (fair_sds / math.sqrt(window)))
            .abs().flatten(1).amax(dim=1) for window in windows
        ]
        maxima.extend(torch.stack(max_by_window).amax(dim=0).tolist())
    above = sum(value >= observed_max for value in maxima)
    critical = percentile(maxima, 0.95)
    assert critical is not None
    if progress:
        progress(f"Completed {config.audit_samples} fair histories for the joint rolling comparison")
    references = [
        (name, window, mean, sd / math.sqrt(window),
         mean - critical * sd / math.sqrt(window), mean + critical * sd / math.sqrt(window))
        for window in windows
        for name, mean, sd in zip(names, fair_means.tolist(), fair_sds.tolist(), strict=True)
    ]
    return [
        rolling_table,
        Table(
            "Rolling Reference", "Fair rolling means and simultaneous limits",
            ("Measure", "Window", "Fair mean", "Fair SD", "Lower 95% limit", "Upper 95% limit"),
            references, dict.fromkeys(("Fair mean", "Fair SD", "Lower 95% limit", "Upper 95% limit"), DECIMAL),
            "Limits use the 95th percentile of the joint maximum absolute z-score across all windows and measures.",
        ),
        Table(
            "Fair Audit", "Joint rolling dispersion comparison",
            ("Measure", "Window", "End draw", "Observed mean", "Fair mean", "Signed z", "Maximum abs z",
             "Fair 95th pct", "At or above", "Simulations", "Seed", "Joint Monte Carlo p"),
            [(*observed, critical, above, len(maxima), seed, (above + 1) / (len(maxima) + 1))],
            dict.fromkeys(("Observed mean", "Fair mean", "Signed z", "Maximum abs z",
                           "Fair 95th pct", "Joint Monte Carlo p"), DECIMAL),
            "The simulated histories preserve within-draw sampling and the overlap between rolling windows.",
        ),
        Table(
            "Fair Simulations", "Fair simulation maxima",
            ("Simulation", "Maximum abs z"), list(enumerate(maxima, 1)), {"Maximum abs z": DECIMAL},
        ),
    ]
