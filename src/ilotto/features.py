"""Causal float32 inputs in chronological draw order."""

from dataclasses import dataclass
from itertools import chain
from math import comb

import torch
from torch import Tensor

from ilotto.geometry import MAX_DISTANCE, RADII, RANK_MEANS, RANK_SDS, DrawGeometry, describe_draw
from ilotto.history import DRAW_SIZE, NUMBERS, Draw

OCCURRENCE = "Occurrence"
DISPERSION = "Occurrence + Dispersion"
OCCURRENCE_COLUMNS = tuple(f"Number {number:02d}" for number in range(1, NUMBERS + 1))
DISPERSION_COLUMNS = (
    *(f"Rank {rank} z" for rank in range(1, DRAW_SIZE + 1)),
    *(f"Gap {index} scaled" for index in range(1, DRAW_SIZE)),
    "Mean nearest scaled", "Max gap share", "Spacing entropy",
    *(f"Close pairs r={radius} scaled" for radius in RADII),
    *chain.from_iterable(
        (f"Largest h={radius} scaled", f"Cluster residual h={radius} scaled") for radius in RADII
    ),
    *(f"Rank {rank} change scaled" for rank in range(1, DRAW_SIZE + 1)),
    "Wasserstein scaled", "Shape Wasserstein", "Lag available",
)
FEATURE_SETS = {OCCURRENCE: NUMBERS, DISPERSION: NUMBERS + len(DISPERSION_COLUMNS)}


@dataclass(frozen=True, slots=True)
class FeatureHistory:
    hits: Tensor
    geometry: tuple[DrawGeometry, ...]
    values: Tensor


def hits_tensor(draws: tuple[Draw, ...]) -> Tensor:
    """Encode rows of draws with columns in number order from 1 through 49."""
    numbers = torch.tensor([draw.numbers for draw in draws], dtype=torch.long) - 1
    return torch.zeros(len(draws), NUMBERS, dtype=torch.float32).scatter_(1, numbers, 1)


def dispersion_values(draw: Draw, geometry: DrawGeometry) -> tuple[float, ...]:
    largest_and_residual = (
        (max(len(component.members) for component in group) / DRAW_SIZE, residual / (DRAW_SIZE - 1))
        for group, residual in zip(geometry.clusters, geometry.cluster_residuals, strict=True)
    )
    rank_change = geometry.rank_change if geometry.rank_change is not None else (0,) * DRAW_SIZE
    return (
        *((number - mean) / sd for number, mean, sd in zip(draw.numbers, RANK_MEANS, RANK_SDS, strict=True)),
        *(gap / MAX_DISTANCE for gap in geometry.gaps),
        geometry.mean_nearest / MAX_DISTANCE, geometry.max_gap_share, geometry.entropy,
        *(count / comb(DRAW_SIZE, 2) for count in geometry.close_pairs),
        *chain.from_iterable(largest_and_residual),
        *(change / MAX_DISTANCE for change in rank_change),
        (geometry.wasserstein or 0) / MAX_DISTANCE, geometry.shape_wasserstein or 0,
        float(geometry.rank_change is not None),
    )


def build_features(draws: tuple[Draw, ...]) -> FeatureHistory:
    """Return one row after each observed draw, using that draw and its past."""
    if not draws:
        raise ValueError("Features require at least one draw")
    geometry = tuple(
        describe_draw(draw, draws[index - 1] if index else None)
        for index, draw in enumerate(draws)
    )
    dispersion = torch.tensor(
        [dispersion_values(draw, row) for draw, row in zip(draws, geometry, strict=True)],
        dtype=torch.float32,
    )
    hits = hits_tensor(draws)
    return FeatureHistory(hits, geometry, torch.cat((hits, dispersion), dim=1))
