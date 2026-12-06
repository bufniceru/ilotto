"""Causal per-draw occurrence, frequency, age, and EWMA inputs."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import torch
from torch import Tensor

from ilotto.history import FAIR_PROBABILITY, NUMBERS, Draw

WINDOWS = (20, 100)
HALF_LIFE = 10
InputEncoding = Literal["current", "log_age", "study_scaling"]


@dataclass(frozen=True, slots=True)
class FeatureInput:
    id: str
    name: str
    formula: str
    description: str
    width: int = NUMBERS
    source_id: str | None = None
    encoding: InputEncoding = "current"


def feature_catalog(windows: tuple[int, int] = WINDOWS) -> tuple[FeatureInput, ...]:
    """Describe the original inputs in model column order."""
    short, long = windows
    return (
        FeatureInput("occurrence", "Occurrence", "1 if drawn, 0 otherwise",
                     "Records whether each number appeared in that observed draw."),
        FeatureInput("short_frequency", f"{short}-draw frequency", f"Hits in last {short} draws / {short}",
                     "Measures how often each number appeared in the short window."),
        FeatureInput("long_frequency", f"{long}-draw frequency", f"Hits in last {long} draws / {long}",
                     "Measures how often each number appeared in the long window."),
        FeatureInput("age", "Last-hit age", f"Age / (age + {HALF_LIFE}), plus an unseen flag",
                     "Age counts completed draws since the last hit. An unseen number has scaled age "
                     "0 and flag 1. A number that just hit has age 0 and flag 0.", width=2 * NUMBERS),
        FeatureInput("ewma", "Exponentially weighted frequency",
                     f"EWMA = α × occurrence + (1 − α) × previous EWMA, α = 1 − 2^(−1/{HALF_LIFE})",
                     f"Starts at 6/49. Each observation's weight halves every {HALF_LIFE} draws."),
        FeatureInput("full_history_frequency", "Full-history frequency", "Total hits / total observed draws",
                     "Gives every draw through the feature row equal weight."),
    )


FEATURE_IDS = tuple(feature.id for feature in feature_catalog())
FEATURE_COUNT = sum(feature.width for feature in feature_catalog())


def comparison_feature_catalog(windows: tuple[int, int] = WINDOWS) -> tuple[FeatureInput, ...]:
    """Describe the original inputs and the individually selectable study encodings."""
    long = windows[1]
    return (
        *feature_catalog(windows),
        FeatureInput(
            "log_age", "Log last-hit age", "log(1 + age), plus an unseen flag",
            "Uses the observed draw count as the age lower bound for an unseen number.",
            width=2 * NUMBERS, source_id="age", encoding="log_age",
        ),
        FeatureInput(
            "study_age", "Standardized log age", "Training-prefix z-score of log(1 + age), plus an unseen flag",
            "Fits the scale using the training windows at each cutoff. The unseen flag is binary.",
            width=2 * NUMBERS, source_id="age", encoding="study_scaling",
        ),
        FeatureInput(
            "study_long_frequency", f"Standardized {long}-draw frequency",
            f"Training-prefix z-score of ({long}-draw frequency − 6/49)",
            "Centers the rolling frequency on the fair reference and fits the scale before each cutoff.",
            source_id="long_frequency", encoding="study_scaling",
        ),
        FeatureInput(
            "study_ewma", "Standardized EWMA", "Training-prefix z-score of (EWMA − 6/49)",
            f"Uses the same {HALF_LIFE}-draw half-life and fits the scale before each cutoff.",
            source_id="ewma", encoding="study_scaling",
        ),
    )


_COMPARISON_CATALOG = comparison_feature_catalog()
# Replacing a source with its study encoding preserves its position in the model.
_SELECTION_ORDER = tuple(
    feature.id for source_id in FEATURE_IDS for feature in _COMPARISON_CATALOG
    if (feature.source_id or feature.id) == source_id
)


def ordered_features(feature_ids: Sequence[str]) -> tuple[str, ...]:
    """Validate a nonempty feature selection and return it in tensor order."""
    if not feature_ids or any(not isinstance(feature_id, str) for feature_id in feature_ids):
        raise ValueError("Select at least one feature")
    selected = set(feature_ids)
    if len(selected) != len(feature_ids) or not selected.issubset(_SELECTION_ORDER):
        raise ValueError("Select each known feature at most once")
    return tuple(feature_id for feature_id in _SELECTION_ORDER if feature_id in selected)


def feature_columns(feature_ids: Sequence[str]) -> tuple[int, ...]:
    """Map the ordered input choices onto the original or expanded feature table."""
    selected = ordered_features(feature_ids)
    columns = {}
    start = 0
    for feature in _COMPARISON_CATALOG:
        stop = start + feature.width
        columns[feature.id] = range(start, stop)
        start = stop
    return tuple(column for feature_id in selected for column in columns[feature_id])


def study_scaling_blocks(feature_ids: Sequence[str]) -> tuple[tuple[int, int], ...]:
    """Locate numeric blocks that need cutoff-specific scaling after projection."""
    by_id = {feature.id: feature for feature in _COMPARISON_CATALOG}
    offset = 0
    blocks = []
    for feature_id in ordered_features(feature_ids):
        feature = by_id[feature_id]
        if feature.encoding == "study_scaling":
            blocks.append((offset, offset + NUMBERS))
        offset += feature.width
    return tuple(blocks)


@dataclass(frozen=True, slots=True)
class FeatureHistory:
    windows: tuple[int, int]
    hits: Tensor
    counts: tuple[Tensor, Tensor]
    ages: Tensor
    unseen: Tensor
    ewma: Tensor
    values: Tensor
    full_history_frequency: Tensor | None = None


def encode_freshness_rows(features: FeatureHistory, encoding: InputEncoding) -> FeatureHistory:
    """Apply the study's transformations to the causal rows before building windows."""
    if encoding == "current":
        return features
    values = features.values.clone()
    observed = torch.arange(1, len(values) + 1, device=values.device).unsqueeze(1)
    age = torch.where(features.unseen, observed, features.ages)
    age_start = feature_columns(("age",))[0]
    values[:, age_start:age_start + NUMBERS] = age.to(values.dtype).log1p()
    if encoding == "study_scaling":
        for feature_id in ("long_frequency", "ewma"):
            start = feature_columns((feature_id,))[0]
            values[:, start:start + NUMBERS] -= FAIR_PROBABILITY
    return replace(features, values=values)


def extend_comparison_features(features: FeatureHistory) -> FeatureHistory:
    """Append the study input choices while preserving the original row layout."""
    if features.values.shape[1] != FEATURE_COUNT:
        raise ValueError("Encoded comparisons require complete base feature rows")
    encoded = {profile: encode_freshness_rows(features, profile) for profile in ("log_age", "study_scaling")}
    blocks = [features.values]
    for feature in _COMPARISON_CATALOG:
        if feature.source_id is not None:
            start = feature_columns((feature.source_id,))[0]
            blocks.append(encoded[feature.encoding].values[:, start:start + feature.width])
    return replace(features, values=torch.cat(blocks, dim=1))


def hits_tensor(draws: tuple[Draw, ...]) -> Tensor:
    """Encode rows of draws with columns in number order from 1 through 49."""
    numbers = torch.tensor([draw.numbers for draw in draws], dtype=torch.long) - 1
    return torch.zeros(len(draws), NUMBERS, dtype=torch.float32).scatter_(1, numbers, 1)


def rolling_counts(hits: Tensor, window: int) -> Tensor:
    """Count hits through each row with a shorter observed prefix during warm-up."""
    prefix = torch.cat((torch.zeros_like(hits[..., :1, :]), hits.cumsum(dim=-2)), dim=-2)
    if window > hits.shape[-2]:
        return prefix[..., 1:, :]
    complete = prefix[..., window:, :] - prefix[..., :-window, :]
    return torch.cat((prefix[..., 1:window, :], complete), dim=-2)


def build_features(
    draws: tuple[Draw, ...], windows: tuple[int, int] = WINDOWS,
    *, include_full_history_frequency: bool = True,
) -> FeatureHistory:
    """Return one feature row after each observed draw, using that draw and its past."""
    if not draws or not 1 <= windows[0] < windows[1]:
        raise ValueError("Features require draws and two positive, increasing windows")
    hits = hits_tensor(draws)
    short_counts = rolling_counts(hits, windows[0])
    long_counts = rolling_counts(hits, windows[1])

    indices = torch.arange(len(draws), dtype=torch.long).unsqueeze(1)
    last_hits = torch.where(hits.bool(), indices, -1).cummax(dim=0).values
    unseen = last_hits == -1
    ages = torch.where(unseen, 0, indices - last_hits)
    scaled_age = ages / (ages + HALF_LIFE)

    alpha = 1 - 2 ** (-1 / HALF_LIFE)
    weighted = torch.full((NUMBERS,), FAIR_PROBABILITY, dtype=torch.float32)
    weighted_rows = []
    for row in hits:
        weighted = alpha * row + (1 - alpha) * weighted
        weighted_rows.append(weighted)
    ewma = torch.stack(weighted_rows)
    blocks = {
        "occurrence": hits,
        "short_frequency": short_counts / windows[0],
        "long_frequency": long_counts / windows[1],
        "age": torch.cat((scaled_age, unseen.float()), dim=1),
        "ewma": ewma,
    }
    full_history_frequency = None
    if include_full_history_frequency:
        full_history_frequency = hits.cumsum(dim=0) / (indices + 1)
        blocks["full_history_frequency"] = full_history_frequency
    return FeatureHistory(
        windows, hits, (short_counts, long_counts), ages, unseen, ewma,
        torch.cat([blocks[feature_id] for feature_id in FEATURE_IDS if feature_id in blocks], dim=1),
        full_history_frequency=full_history_frequency,
    )
