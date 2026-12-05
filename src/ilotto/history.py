"""Validated draw histories and the input contract for historical backtests."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import date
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
    lf_sha256: str
    draws: tuple[Draw, ...]
    synthetic: bool


@dataclass(frozen=True, slots=True)
class VerifiedHistory:
    source: History
    archive: History
    evidence_path: Path
    evidence_sha256: str
    reconciliation: dict[str, Any]
    through: date
    draws: tuple[Draw, ...]
    rows: tuple[dict[str, Any], ...]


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
    return History(
        path, hashlib.sha256(raw).hexdigest(), hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
        tuple(draws), synthetic,
    )


def load_verified_history(source_path: Path, verified_path: Path, through: date) -> VerifiedHistory:
    """Verify local reconciliation evidence and select draws through an inclusive date."""
    source = load_history(source_path)
    archive = load_history(verified_path)
    evidence_path = archive.path.with_name("reconciliation.json")
    if not evidence_path.is_file():
        raise ValueError("Keep reconciliation.json beside the verified history snapshot")
    with evidence_path.open("rb") as file:
        raw = file.read(MAX_HISTORY_BYTES + 1)
    if len(raw) > MAX_HISTORY_BYTES:
        raise ValueError("Reconciliation evidence exceeds the supported 8 MiB size")
    evidence = json.loads(raw)
    if not isinstance(evidence, dict) or evidence.get("schema_version") != VERIFICATION_VERSION:
        raise ValueError("Unsupported reconciliation manifest")
    unresolved = evidence.get("unresolved")
    if (
        evidence.get("original_sha256") not in (source.sha256, source.lf_sha256)
        or evidence.get("verified_sha256") not in (archive.sha256, archive.lf_sha256)
        or evidence.get("original_draw_count") != len(source.draws)
        or evidence.get("draw_count") != len(archive.draws)
        or evidence.get("synthetic") is not archive.synthetic
        or source.synthetic is not archive.synthetic
        or not ((type(unresolved) is int and unresolved == 0) or unresolved == [])
    ):
        raise ValueError("History fingerprints, draw counts, or reconciliation status disagree")

    start = parse_day(evidence.get("from"))
    end = parse_day(evidence.get("through"))
    if not start <= source.draws[0].day <= through <= end:
        raise ValueError("Requested replay dates are outside the verified archive coverage")
    if not start <= archive.draws[0].day <= archive.draws[-1].day <= end:
        raise ValueError("Verified draws fall outside the archive coverage")
    months = evidence.get("months")
    rows = evidence.get("rows")
    if not isinstance(months, list) or not all(isinstance(month, dict) for month in months):
        raise ValueError("Reconciliation month evidence is missing")
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Reconciliation draw evidence is missing")
    if [month.get("month") for month in months] != month_range(start, end):
        raise ValueError("Reconciliation has incomplete monthly coverage")
    month_counts = Counter(draw.day.strftime("%Y-%m") for draw in archive.draws)
    if any(month.get("draw_count") != month_counts[month["month"]] for month in months):
        raise ValueError("Archive monthly counts disagree with the verified snapshot")
    if len(rows) != len(archive.draws):
        raise ValueError("Reconciliation rows disagree with the snapshot")

    original_draws = {draw.key: draw for draw in source.draws}
    draws = []
    selected_rows = []
    for draw, row in zip(archive.draws, rows, strict=True):
        if (
            row.get("official_key") != draw.key
            or row.get("date") != draw.day.isoformat()
            or row.get("role") != draw.role
            or draw_numbers(row.get("numbers")) != draw.numbers
        ):
            raise ValueError(f"Reconciliation row disagrees with verified draw {draw.key}")
        original_key = row.get("original_key")
        if original_key is None:
            if row.get("added") is not True:
                raise ValueError(f"Missing original draw key for {draw.key}")
        else:
            if not isinstance(original_key, str):
                raise ValueError(f"Invalid original draw key for {draw.key}")
            original = original_draws.pop(original_key, None)
            if original is None or original.numbers != draw.numbers or row.get("added") is not False:
                raise ValueError(f"Original draw mapping disagrees for {draw.key}")
            if (
                row.get("date_changed") is not (original.day != draw.day)
                or row.get("draw_id_changed") is not (original.draw_id != draw.draw_id)
            ):
                raise ValueError(f"Correction flags disagree for {draw.key}")
        if source.draws[0].day <= draw.day <= through:
            draws.append(draw)
            selected_rows.append(row)
    if original_draws:
        raise ValueError("Reconciliation does not account for all supplied draws")
    if not draws:
        raise ValueError("Reconciliation contains no draws in the requested replay range")
    return VerifiedHistory(
        source, archive, evidence_path, hashlib.sha256(raw).hexdigest(), evidence,
        through, tuple(draws), tuple(selected_rows),
    )
