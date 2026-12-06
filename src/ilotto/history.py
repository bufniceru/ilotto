"""Validated draw histories and the input contract for historical backtests."""

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, date, datetime
from itertools import groupby
from pathlib import Path
from shutil import copyfile
from typing import Any, Literal
from uuid import uuid4

import yaml

from ilotto.artifacts import write_json

Role = Literal["main", "supplementary"]
NUMBERS = 49
DRAW_SIZE = 6
FAIR_PROBABILITY = DRAW_SIZE / NUMBERS
MAX_HISTORY_BYTES = 8 * 1024 * 1024
MAX_BUNDLE_BYTES = 64 * 1024 * 1024
VERIFICATION_VERSION = 1
BUNDLE_VERSION = 1
BUNDLE_KIND = "ilotto_verified_history"
VERIFIED_YAML = "verified_history.yaml"
VERIFIED_JSON = "verified_history.json"
RECONCILIATION_JSON = "reconciliation.json"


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
    return _parse_history(path, document, hashlib.sha256(raw).hexdigest())


def _parse_history(path: Path, document: object, fingerprint: str) -> History:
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
    return History(path, fingerprint, tuple(draws), synthetic)


def _check_reconciliation(history: History, evidence: object) -> VerifiedHistory:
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


def _bundle_fingerprint(draw_data: object) -> str:
    encoded = json.dumps(draw_data, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def load_verified_history(path: Path) -> VerifiedHistory:
    """Validate a standalone JSON bundle or a YAML snapshot with its sidecar."""
    path = path.resolve()
    if path.suffix.casefold() == ".json":
        with path.open("rb") as file:
            raw = file.read(MAX_BUNDLE_BYTES + 1)
        if len(raw) > MAX_BUNDLE_BYTES:
            raise ValueError("Verified history JSON exceeds the supported 64 MiB size")
        bundle = json.loads(raw)
        if (not isinstance(bundle, dict) or bundle.get("kind") != BUNDLE_KIND
                or type(bundle.get("schema_version")) is not int or bundle["schema_version"] != BUNDLE_VERSION):
            raise ValueError("Choose a verified history JSON bundle produced by 'ilotto history bundle'")
        fingerprint = _bundle_fingerprint(bundle.get("lotto_results"))
        history = _parse_history(path, bundle, fingerprint)
        return _check_reconciliation(history, bundle.get("reconciliation"))

    history = load_history(path)
    evidence_path = history.path.with_name(RECONCILIATION_JSON)
    if not evidence_path.is_file():
        raise ValueError("Run 'ilotto history reconcile' and pass the published snapshot to backtest")
    return _check_reconciliation(history, json.loads(evidence_path.read_text(encoding="utf-8")))


def save_history_bundle(parent: Path, verified: VerifiedHistory) -> Path:
    """Publish the verified draws and their evidence as one portable JSON file."""
    history = verified.history
    _check_reconciliation(history, verified.reconciliation)
    draw_data = {
        "synthetic": history.synthetic,
        "first_draw": history.draws[0].day.isoformat(),
        "last_draw": history.draws[-1].day.isoformat(),
        "total_draws": len(history.draws),
        "draws": [
            {"date": draw.day.isoformat(), "draw_id": draw.draw_id, "numbers": draw.numbers, "role": draw.role}
            for draw in history.draws
        ],
    }
    evidence = {
        **verified.reconciliation,
        "source_snapshot_sha256": verified.reconciliation.get("source_snapshot_sha256", history.sha256),
        "verified_sha256": _bundle_fingerprint(draw_data),
    }
    parent = parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    destination = parent / f"verified_history-{stamp}-{uuid4().hex[:8]}.json"
    staging = destination.with_name(f".{destination.name}")
    try:
        write_json(staging, {
            "kind": BUNDLE_KIND,
            "schema_version": BUNDLE_VERSION,
            "lotto_results": draw_data,
            "reconciliation": evidence,
        }, pretty=True)
        load_verified_history(staging)
        staging.rename(destination)
    finally:
        staging.unlink(missing_ok=True)
    return destination


def copy_verified_snapshot(directory: Path, verified: VerifiedHistory) -> Path:
    """Copy the exact verified input into a staged run using its original format."""
    source = verified.history.path
    bundled = source.suffix.casefold() == ".json"
    snapshot = directory / (VERIFIED_JSON if bundled else VERIFIED_YAML)
    copyfile(source, snapshot)
    if not bundled:
        write_json(directory / RECONCILIATION_JSON, verified.reconciliation, pretty=True)
    copied = load_verified_history(snapshot)
    if copied.history.sha256 != verified.history.sha256 or copied.reconciliation != verified.reconciliation:
        raise ValueError("Verified history or reconciliation evidence changed during the run")
    return snapshot
