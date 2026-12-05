"""Causal per-draw occurrence, rolling frequency, age, and EWMA inputs."""

from dataclasses import dataclass

import torch
from torch import Tensor

from ilotto.history import FAIR_PROBABILITY, NUMBERS, Draw

WINDOWS = (20, 100)
HALF_LIFE = 10
FEATURE_SETS = {"Occurrence": 49, "Frequency": 147, "Age": 245, "EWMA": 294}


@dataclass(frozen=True, slots=True)
class FeatureHistory:
    windows: tuple[int, int]
    hits: Tensor
    counts: tuple[Tensor, Tensor]
    ages: Tensor
    unseen: Tensor
    ewma: Tensor
    values: Tensor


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


def build_features(draws: tuple[Draw, ...], windows: tuple[int, int] = WINDOWS) -> FeatureHistory:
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
    values = torch.cat((
        hits, short_counts / windows[0], long_counts / windows[1],
        scaled_age, unseen.float(), ewma,
    ), dim=1)
    return FeatureHistory(windows, hits, (short_counts, long_counts), ages, unseen, ewma, values)
