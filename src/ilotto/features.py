"""Causal inputs for the six branch replay controls."""

import torch
from torch import Tensor

from ilotto.dispersion import DISPERSION, DISPERSION_COLUMNS, build_dispersion_features
from ilotto.freshness import FEATURE_SETS as FRESHNESS_SETS
from ilotto.freshness import WINDOWS, build_features as build_freshness_features
from ilotto.history import NUMBERS, Draw

OCCURRENCE = "Occurrence"
CONCATENATION = "Freshness + Dispersion"
COMBINED_WIDTH = FRESHNESS_SETS["EWMA"] + len(DISPERSION_COLUMNS) + NUMBERS
FEATURE_SETS = {
    **FRESHNESS_SETS,
    DISPERSION: NUMBERS + len(DISPERSION_COLUMNS),
    CONCATENATION: COMBINED_WIDTH,
}


def build_feature_sets(
    draws: tuple[Draw, ...], windows: tuple[int, int] = WINDOWS,
) -> dict[str, Tensor]:
    """Return float32 feature rows after each draw, keyed by replay variant."""
    freshness = build_freshness_features(draws, windows)
    dispersion = build_dispersion_features(draws)
    padding = torch.zeros_like(freshness.hits)
    return {
        **{name: freshness.values[:, :width] for name, width in FRESHNESS_SETS.items()},
        DISPERSION: torch.cat((freshness.hits, dispersion), dim=1),
        CONCATENATION: torch.cat((freshness.values, dispersion, padding), dim=1),
    }
