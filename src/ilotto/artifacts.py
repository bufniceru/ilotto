"""Publish complete, versioned experiment artifacts."""

import json
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

Cell = str | int | float | bool | None


@dataclass(frozen=True, slots=True)
class Table:
    """A typed table used by the report exporter."""

    name: str
    title: str
    columns: tuple[str, ...]
    rows: list[tuple[Cell, ...]]
    formats: dict[str, str] = field(default_factory=dict)
    note: str = ""


@contextmanager
def staged_run(parent: Path, prefix: str) -> Iterator[tuple[Path, Path]]:
    """Yield a staging directory and its final destination on the same volume."""
    parent = parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    destination = parent / f"{prefix}-{stamp}-{uuid.uuid4().hex[:8]}"
    with TemporaryDirectory(dir=parent, prefix=".staging-") as directory:
        staging = Path(directory)
        yield staging, destination
        staging.rename(destination)


def write_json(path: Path, data: object, *, pretty: bool = False) -> None:
    """Write strict JSON, refusing non-finite numeric results."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, allow_nan=False, indent=2 if pretty else None)
        file.write("\n")


def publish_json(path: Path, data: object) -> None:
    """Replace a generated JSON table only after its full contents are serializable."""
    with NamedTemporaryFile(dir=path.parent, suffix=".json.tmp", delete_on_close=False) as file:
        temporary = Path(file.name)
        file.close()
        write_json(temporary, data)
        temporary.replace(path)
