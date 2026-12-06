"""Compare named LSTM feature sets on a chronological replay."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date
from statistics import fmean
from typing import Literal

import torch

from ilotto.backtest import (
    BacktestConfig,
    DateForecast,
    ReplayDate,
    ReplayInputs,
    ReplaySplit,
    prepare_replay,
    prepare_replay_from_features,
    replay_date,
    split_replay,
)
from ilotto.features import (
    FEATURE_COUNT,
    FEATURE_IDS,
    build_features,
    comparison_feature_catalog,
    extend_comparison_features,
    feature_columns,
    ordered_features,
    study_scaling_blocks,
)
from ilotto.history import Draw, VerifiedHistory

SelectionMetric = Literal["brier", "ticket_hits"]


@dataclass(frozen=True, slots=True)
class FeatureVariant:
    name: str
    feature_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Every variant needs a name")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "feature_ids", ordered_features(self.feature_ids))

    @property
    def input_size(self) -> int:
        return len(feature_columns(self.feature_ids))


ALL_INPUTS = FeatureVariant("All inputs", FEATURE_IDS)
OCCURRENCE_ONLY = FeatureVariant("Occurrence only", ("occurrence",))


@dataclass(frozen=True, slots=True)
class ComparisonProgress:
    phase: str
    variant: str
    variant_index: int
    variant_count: int
    completed_dates: int
    total_dates: int


@dataclass(frozen=True, slots=True)
class ReplayMetrics:
    first_date: date
    last_date: date
    date_count: int
    draw_count: int
    brier: float
    mean_hits: float
    uniform_mean_hits: float


@dataclass(frozen=True, slots=True)
class VariantReplay:
    variant: FeatureVariant
    development: tuple[DateForecast, ...]
    holdout: tuple[DateForecast, ...]


@dataclass(frozen=True, slots=True)
class FeatureComparison:
    metric: SelectionMetric
    config: BacktestConfig
    holdout_start: date
    ranked: tuple[VariantReplay, ...]

    @property
    def selected(self) -> FeatureVariant:
        return self.ranked[0].variant


class ComparisonCancelled(RuntimeError):
    """The caller cancelled the comparison before publication."""


def comparison_candidates(
    variants: Sequence[FeatureVariant], *, include_full_control: bool = True, disjoint_groups: bool = False,
) -> tuple[FeatureVariant, ...]:
    """Resolve candidates. Disjoint groups use only the supplied input sets."""
    candidates = (*variants, ALL_INPUTS) if include_full_control and not disjoint_groups else tuple(variants)
    if not candidates:
        raise ValueError("Add at least one variant to run a comparison")
    if len({variant.name.casefold() for variant in candidates}) != len(candidates):
        raise ValueError("Use a unique name for every variant")

    if disjoint_groups:
        owners: dict[str, str] = {}
        for variant in candidates:
            for feature_id in variant.feature_ids:
                if feature_id in owners:
                    feature_name = next(feature.name for feature in comparison_feature_catalog() if feature.id == feature_id)
                    raise ValueError(
                        f"{feature_name} is assigned to both {owners[feature_id]!r} and {variant.name!r}. "
                        "Assign each input to one group."
                    )
                owners[feature_id] = variant.name
        return candidates

    if not include_full_control:
        by_selection: dict[tuple[str, ...], FeatureVariant] = {}
        for variant in candidates:
            by_selection.setdefault(variant.feature_ids, variant)
        return tuple(by_selection.values())

    if len({variant.feature_ids for variant in variants}) != len(variants):
        raise ValueError("Give each editable variant a different feature selection")
    distinct_variants = tuple(variant for variant in variants if variant.feature_ids != ALL_INPUTS.feature_ids)
    return (*distinct_variants, ALL_INPUTS)


def parse_selection_metric(metric: object) -> SelectionMetric:
    if metric == "brier":
        return "brier"
    if metric == "ticket_hits":
        return "ticket_hits"
    raise ValueError("Choose Probability accuracy or Ticket hits")


def replay_metrics(forecasts: tuple[DateForecast, ...]) -> ReplayMetrics:
    scores = [score for forecast in forecasts for score in forecast.scores]
    return ReplayMetrics(
        forecasts[0].date.day, forecasts[-1].date.day, len(forecasts), len(scores),
        fmean(score.brier for score in scores),
        fmean(score.hits for score in scores),
        fmean(score.uniform_hits for score in scores),
    )


def project_replay_inputs(inputs: ReplayInputs, variant: FeatureVariant) -> ReplayInputs:
    """Select columns in source input order and mark the blocks that require scaling."""
    if variant.feature_ids == FEATURE_IDS and inputs.training.shape[-1] == FEATURE_COUNT:
        return inputs
    columns = torch.tensor(feature_columns(variant.feature_ids), dtype=torch.long)
    return replace(
        inputs,
        features=replace(inputs.features, values=inputs.features.values.index_select(-1, columns)),
        windows=inputs.windows.index_select(-1, columns),
        training=inputs.training.index_select(-1, columns),
        standardize_blocks=study_scaling_blocks(variant.feature_ids),
    )


def run_feature_comparison(
    verified: VerifiedHistory,
    variants: Sequence[FeatureVariant],
    metric: SelectionMetric,
    config: BacktestConfig = BacktestConfig(),
    *,
    include_full_control: bool = True,
    disjoint_groups: bool = False,
    score_all_on_holdout: bool = False,
    progress: Callable[[ComparisonProgress], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> FeatureComparison:
    """Rank on development draws before evaluating the holdout.

    Disjoint groups and exhaustive sweeps score every candidate. Other comparisons
    score the development winner and any full-input set.
    """
    if not isinstance(verified, VerifiedHistory):
        raise ValueError("Comparisons require a verified history snapshot")
    candidates = comparison_candidates(
        variants, include_full_control=include_full_control, disjoint_groups=disjoint_groups,
    )
    metric = parse_selection_metric(metric)
    if cancelled is not None and cancelled():
        raise ComparisonCancelled()
    draws = verified.history.draws
    if any(not set(variant.feature_ids).issubset(FEATURE_IDS) for variant in candidates):
        features = extend_comparison_features(build_features(draws, config.windows))
        inputs = prepare_replay_from_features(draws, config, features)
    else:
        inputs = prepare_replay(draws, config)
    return compare_prepared_variants(
        draws, candidates, split_replay(inputs, config), metric, config,
        lambda variant: project_replay_inputs(inputs, variant),
        score_all_on_holdout=disjoint_groups or score_all_on_holdout, progress=progress, cancelled=cancelled,
    )


def compare_prepared_variants(
    draws: tuple[Draw, ...],
    candidates: tuple[FeatureVariant, ...],
    split: ReplaySplit,
    metric: SelectionMetric,
    config: BacktestConfig,
    prepare_variant: Callable[[FeatureVariant], ReplayInputs],
    *,
    score_all_on_holdout: bool,
    progress: Callable[[ComparisonProgress], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> FeatureComparison:
    """Rank resolved variants with inputs prepared for the same draw history and split."""
    def check_cancelled() -> None:
        if cancelled is not None and cancelled():
            raise ComparisonCancelled()

    def replay_phase(
        phase: str, phase_variants: tuple[FeatureVariant, ...], targets: tuple[ReplayDate, ...],
    ) -> dict[FeatureVariant, tuple[DateForecast, ...]]:
        result = {}
        for variant_index, variant in enumerate(phase_variants, 1):
            check_cancelled()
            if progress is not None:
                progress(ComparisonProgress(phase, variant.name, variant_index, len(phase_variants), 0, len(targets)))
            selected_inputs = prepare_variant(variant)
            forecasts = []
            for index, target in enumerate(targets, 1):
                check_cancelled()
                forecasts.append(replay_date(draws, selected_inputs, target, config, variant=variant.name, phase=phase))
                if progress is not None:
                    progress(ComparisonProgress(
                        phase, variant.name, variant_index, len(phase_variants), index, len(targets),
                    ))
            result[variant] = tuple(forecasts)
        return result

    development = replay_phase("Development", candidates, split.development)

    def rank(variant: FeatureVariant) -> tuple[float, int, tuple[str, ...]]:
        metrics = replay_metrics(development[variant])
        score = metrics.brier if metric == "brier" else -metrics.mean_hits
        return score, variant.input_size, variant.feature_ids

    ranked = tuple(sorted(candidates, key=rank))
    holdout_variants = ranked
    if not score_all_on_holdout:
        winner = ranked[0]
        full_inputs = next((variant for variant in candidates if variant.feature_ids == FEATURE_IDS), None)
        holdout_variants = (winner, full_inputs) if full_inputs is not None and full_inputs != winner else (winner,)
    holdout = replay_phase("Holdout", holdout_variants, split.holdout)
    check_cancelled()
    return FeatureComparison(metric, config, split.holdout_start, tuple(
        VariantReplay(variant, development[variant], holdout.get(variant, ())) for variant in ranked
    ))
