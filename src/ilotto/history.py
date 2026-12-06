"""Validated draw histories and the input contract for historical backtests."""

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from itertools import groupby
from pathlib import Path
from typing import Any, Literal

import yaml

Role = Literal["main", "supplementary"]
NUMBERS = 49
DRAW_SIZE = 6
FAIR_PROBABILITY = DRAW_SIZE / NUMBERS
MAX_HISTORY_BYTES = 8 * 1024 * 1024
VERIFICATION_VERSION = 1


@dataclass(frozen=True, slots=True)
class Draw:
    day: date
    draw_id: int
    numbers: tuple[int, ...]
    role: Role | None = None

    @property
    def key(self) -> str:
        return f"{self.day.isoformat()}:{self.draw_id}"


@dataclass(frozen=True, slots=True)
class History:
    path: Path
    sha256: str
    draws: tuple[Draw, ...]
    synthetic: bool


@dataclass(frozen=True, slots=True)
class VerifiedHistory:
    history: History
    reconciliation: dict[str, Any]


def month_range(start: date, end: date) -> list[str]:
    """Return all calendar months touched by the inclusive date range."""
    return [
        f"{index // 12:04d}-{index % 12 + 1:02d}"
        for index in range(start.year * 12 + start.month - 1, end.year * 12 + end.month)
    ]


def draw_numbers(values: object) -> tuple[int, ...]:
    if not isinstance(values, (list, tuple)) or len(values) != DRAW_SIZE:
        raise ValueError(f"Expected {DRAW_SIZE} winning numbers")
    if any(type(number) is not int or not 1 <= number <= NUMBERS for number in values):
        raise ValueError(f"Winning numbers must be integers from 1 through {NUMBERS}")
    if len(set(values)) != DRAW_SIZE:
        raise ValueError("Winning numbers must be distinct")
    return tuple(sorted(values))


def parse_day(value: object) -> date:
    if type(value) is date:
        return value
    if type(value) is str and len(value) == 10:
        parsed = date.fromisoformat(value)
        if parsed.isoformat() == value:
            return parsed
    raise ValueError("Expected a date in YYYY-MM-DD format")


def load_history(path: Path) -> History:
    path = path.resolve()
    with path.open("rb") as file:
        raw = file.read(MAX_HISTORY_BYTES + 1)
    if len(raw) > MAX_HISTORY_BYTES:
        raise ValueError("History exceeds the supported 8 MiB YAML size")
    try:
        document = yaml.safe_load(raw)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid history YAML: {error}") from error
    root = document.get("lotto_results") if isinstance(document, dict) else None
    if not isinstance(root, dict) or not isinstance(root.get("draws"), list) or not root["draws"]:
        raise ValueError("Expected a nonempty lotto_results.draws list")
    synthetic = root.get("synthetic", False)
    if type(synthetic) is not bool:
        raise ValueError("History synthetic flag must be a boolean")

    draws = []
    identities: set[tuple[date, int]] = set()
    for index, row in enumerate(root["draws"], 1):
        try:
            if not isinstance(row, dict):
                raise ValueError("Expected a draw mapping")
            day = parse_day(row.get("date"))
            draw_id = row.get("draw_id")
            if type(draw_id) is not int or draw_id < 1:
                raise ValueError("draw_id must be a positive integer")
            if (day, draw_id) in identities:
                raise ValueError(f"Duplicate draw key {day}:{draw_id}")
            numbers = draw_numbers(row.get("numbers"))
            role = row.get("role")
            if role not in (None, "main", "supplementary"):
                raise ValueError("role must be main or supplementary")
        except ValueError as error:
            raise ValueError(f"History row {index}: {error}") from error
        identities.add((day, draw_id))
        draws.append(Draw(day, draw_id, numbers, role))

    draws.sort(key=lambda draw: (draw.day, draw.draw_id))
    if "total_draws" in root and (
        type(root["total_draws"]) is not int or root["total_draws"] != len(draws)
    ):
        raise ValueError("Declared total_draws differs from the number of draws")
    for name, actual in (("first_draw", draws[0].day), ("last_draw", draws[-1].day)):
        if name in root and parse_day(root[name]) != actual:
            raise ValueError(f"Declared {name} differs from the sorted history")
    return History(path, hashlib.sha256(raw).hexdigest(), tuple(draws), synthetic)


def load_verified_history(path: Path) -> VerifiedHistory:
    """Bind the reconciliation evidence beside a snapshot to its exact bytes."""
    history = load_history(path)
    evidence_path = history.path.with_name("reconciliation.json")
    if not evidence_path.is_file():
        raise ValueError("Run 'ilotto history reconcile' and pass the published snapshot to backtest")
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    if not isinstance(evidence, dict) or evidence.get("schema_version") != VERIFICATION_VERSION:
        raise ValueError("Unsupported reconciliation manifest")
    if (
        evidence.get("verified_sha256") != history.sha256
        or evidence.get("draw_count") != len(history.draws)
        or evidence.get("synthetic") is not history.synthetic
        or evidence.get("unresolved") != []
    ):
        raise ValueError("Snapshot fingerprint, draw count, or reconciliation status is invalid")

    start = parse_day(evidence.get("from"))
    end = parse_day(evidence.get("through"))
    months = evidence.get("months")
    rows = evidence.get("rows")
    if not isinstance(months, list) or not all(isinstance(month, dict) for month in months):
        raise ValueError("Reconciliation month evidence is missing")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Reconciliation draw evidence is missing")
    if not start <= history.draws[0].day <= history.draws[-1].day <= end:
        raise ValueError("Snapshot dates fall outside the verified range")
    if [month.get("month") for month in months] != month_range(start, end):
        raise ValueError("Reconciliation has incomplete monthly coverage")
    month_counts = {month["month"]: month.get("draw_count") for month in months}
    for month, draws in groupby(history.draws, key=lambda draw: draw.day.strftime("%Y-%m")):
        if month_counts.pop(month, None) != len(list(draws)):
            raise ValueError(f"Verified draw count differs for {month}")
    if any(count != 0 for count in month_counts.values()):
        raise ValueError("Verified month counts disagree with the snapshot")
    if [(row.get("official_key"), row.get("numbers")) for row in rows] != [
        (draw.key, list(draw.numbers)) for draw in history.draws
    ]:
        raise ValueError("Reconciliation rows disagree with the snapshot")
    return VerifiedHistory(history, evidence)
