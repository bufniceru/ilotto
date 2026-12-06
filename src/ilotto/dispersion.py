"""The proximity branch's 35 chronological dispersion inputs."""

from itertools import chain
from math import comb

import torch
from torch import Tensor

from ilotto.geometry import MAX_DISTANCE, RADII, RANK_MEANS, RANK_SDS, DrawGeometry, describe_draw
from ilotto.history import DRAW_SIZE, Draw

DISPERSION = "Occurrence + Dispersion"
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


def build_dispersion_features(draws: tuple[Draw, ...]) -> Tensor:
    """Return dispersion columns using each observed draw and its predecessor."""
    rows = [
        dispersion_values(draw, describe_draw(draw, draws[index - 1] if index else None))
        for index, draw in enumerate(draws)
    ]
    return torch.tensor(rows, dtype=torch.float32)
