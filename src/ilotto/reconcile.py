"""Reconcile local results against the Romanian Lottery's published archive."""

import hashlib
import re
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime
from html import unescape
from itertools import groupby
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import yaml

from ilotto.artifacts import staged_run, write_json
from ilotto.history import (
    VERIFICATION_VERSION,
    Draw,
    Role,
    draw_numbers,
    load_history,
    load_verified_history,
    month_range,
)

ARCHIVE_URL = (
    "https://www.loto.ro/loto-new/newLotoSiteNexioFinalVersion/web/app2.php"
    "/jocuri/649_si_noroc/rezultate_extragere.html"
)
SUSPENSION_URL = "https://www.loto.ro/?p=2865"
_SUSPENDED_MONTHS = {"2020-04", "2020-05"}
_BULLETIN_ORDERS = {
    date(2019, 12, 1): (
        "https://www.loto.ro/storage/2022/04/2021-16.pdf#page=5",
        ((2, 5, 22, 32, 33, 40), (25, 28, 31, 32, 39, 40)),
    ),
}
_RESULT_BLOCK = re.compile(
    r"""<div\b[^>]*\bclass=["'][^"']*\brezultate-extrageri-content\b[^"']*["'][^>]*>""",
    re.IGNORECASE,
)
_BALL = re.compile(r"""/bile/(\d+)\.png(?=["'])""", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class PublishedDraw:
    draw: Draw
    bulletin: str | None = None


@dataclass(frozen=True, slots=True)
class ArchiveMonth:
    month: str
    rows: tuple[PublishedDraw, ...]
    retrieved_at: str
    sha256: str


def _selected_filter(page: str, name: str) -> int | None:
    select = re.search(
        rf"""<select\b[^>]*\bname\s*=\s*["']{name}["'][^>]*>(.*?)</select>""",
        page,
        re.IGNORECASE | re.DOTALL,
    )
    if select:
        for option in re.findall(r"<option\b[^>]*>", select[1], re.IGNORECASE):
            if re.search(r"\bselected\b", option, re.IGNORECASE):
                value = re.search(r"""\bvalue\s*=\s*["'](\d+)["']""", option, re.IGNORECASE)
                return int(value[1]) if value else None
    return None


def parse_official_month(page: str, month: str) -> tuple[PublishedDraw, ...]:
    """Extract Loto 6/49 results from the public monthly filter response."""
    year, number = map(int, month.split("-"))
    form = re.search(r"""<form\b[^>]*\bid=["']formSubmit["'][^>]*>""", page)
    if not form:
        raise ValueError(f"{month}: official results filter is missing")
    section = page[form.start():]
    if (
        _selected_filter(section, "select-year") != year
        or _selected_filter(section, "select-month") != number
    ):
        raise ValueError(f"{month}: archive returned another month's results")

    daily: dict[date, list[tuple[Role, tuple[int, ...]]]] = defaultdict(list)
    for block in _RESULT_BLOCK.split(section)[1:]:
        result = block.split("</table>", 1)[0]
        header_match = re.search(r"<p>(.*?)</p>", result, re.DOTALL | re.IGNORECASE)
        header = " ".join(
            unescape(re.sub(r"<[^>]+>", " ", header_match[1])).split()
        ) if header_match else ""
        numbers = _BALL.findall(result)
        is_lotto = re.search(r"\b6\s*/\s*49\b", header)
        if not is_lotto and not numbers:
            continue
        printed_date = re.search(r"\b\d{2}\.\d{2}\.\d{4}\b", header)
        if not is_lotto or not printed_date:
            raise ValueError(f"{month}: unrecognized Loto 6/49 result heading")
        day = datetime.strptime(printed_date[0], "%d.%m.%Y").date()
        if day.strftime("%Y-%m") != month:
            raise ValueError(f"{month}: found an out-of-month official result for {day}")
        role: Role = (
            "supplementary" if re.search(r"special|supliment", header, re.IGNORECASE) else "main"
        )
        daily[day].append((role, draw_numbers(tuple(map(int, numbers)))))

    rows = []
    for day, entries in sorted(daily.items()):
        bulletin = None
        if day in _BULLETIN_ORDERS:
            bulletin, ordering = _BULLETIN_ORDERS[day]
            if sorted(nums for _, nums in entries) != sorted(ordering):
                raise ValueError(f"{day}: monthly archive disagrees with the sequence bulletin")
            entries = [("main", ordering[0]), ("supplementary", ordering[1])]
        entries.sort(key=lambda row: row[0])
        if [role for role, _ in entries] not in (["main"], ["main", "supplementary"]):
            raise ValueError(f"{day}: official main and supplementary order needs bulletin evidence")
        rows.extend(
            PublishedDraw(Draw(day, draw_id, nums, role), bulletin)
            for draw_id, (role, nums) in enumerate(entries, 1)
        )
    return tuple(rows)


def fetch_official_month(month: str) -> ArchiveMonth:
    """Submit the site's read-only year/month filter and fingerprint its response."""
    year, number = map(int, month.split("-"))
    payload = urlencode({"select-year": year, "select-month": number}).encode()
    request = Request(ARCHIVE_URL, data=payload, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=16) as response:
                body = response.read(2 * 1024 * 1024 + 1)
                if len(body) > 2 * 1024 * 1024:
                    raise ValueError(f"{month}: official archive response exceeds 2 MiB")
                page = body.decode(response.headers.get_content_charset() or "utf-8")
            break
        except OSError as error:
            if attempt == 2:
                raise ValueError(f"{month}: could not read the official results: {error}") from error
    return ArchiveMonth(
        month,
        parse_official_month(page, month),
        datetime.now(UTC).isoformat(),
        hashlib.sha256(body).hexdigest(),
    )


def match_history(
    local: tuple[Draw, ...], official: tuple[PublishedDraw, ...]
) -> list[dict[str, object]]:
    """Match date and numbers first, then identify uniquely misdated combinations."""
    by_day: dict[tuple[date, tuple[int, ...]], list[Draw]] = defaultdict(list)
    for draw in local:
        by_day[draw.day, draw.numbers].append(draw)
    matches: dict[Draw, Draw] = {}
    unmatched_local = set(local)
    for entry in official:
        draw = entry.draw
        candidates = by_day[draw.day, draw.numbers]
        if candidates:
            match = next((candidate for candidate in candidates if candidate.draw_id == draw.draw_id),
                         candidates[0])
            matches[draw] = match
            unmatched_local.remove(match)
            candidates.remove(match)

    unmatched_official = [entry.draw for entry in official if entry.draw not in matches]
    for draw in unmatched_official:
        candidates = [
            row for row in unmatched_local
            if row.numbers == draw.numbers and abs((row.day - draw.day).days) <= 7
        ]
        if len(candidates) == 1 and sum(
            row.numbers == draw.numbers and abs((row.day - candidates[0].day).days) <= 7
            for row in unmatched_official
        ) == 1:
            matches[draw] = candidates[0]
            unmatched_local.remove(candidates[0])
    if unmatched_local:
        keys = ", ".join(sorted(row.key for row in unmatched_local)[:10])
        raise ValueError(f"{len(unmatched_local)} local rows have no unambiguous official match: {keys}")

    rows = []
    for entry in official:
        draw = entry.draw
        previous = matches.get(draw)
        date_changed = previous is not None and previous.day != draw.day
        draw_id_changed = previous is not None and previous.draw_id != draw.draw_id
        rows.append({
            "official_key": draw.key,
            "original_key": previous.key if previous else None,
            "date": draw.day.isoformat(),
            "role": draw.role,
            "numbers": list(draw.numbers),
            "added": previous is None,
            "date_changed": date_changed,
            "draw_id_changed": draw_id_changed,
            "month": draw.day.strftime("%Y-%m"),
            "source": ARCHIVE_URL,
            "bulletin": entry.bulletin,
        })
    return rows


def reconcile_history(
    path: Path,
    through: date,
    output_parent: Path,
    *,
    start: date | None = None,
    fetch_month: Callable[[str], ArchiveMonth] = fetch_official_month,
) -> Path:
    """Publish a verified snapshot and reconciliation sidecar for the requested range."""
    history = load_history(path)
    start = start or history.draws[0].day
    if through < start:
        raise ValueError("The verification end date must be on or after the start date")
    months = month_range(start, through)
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(fetch_month, months))

    official = []
    coverage = []
    for requested_month, response in zip(months, responses, strict=True):
        if response.month != requested_month:
            raise ValueError(f"Expected {requested_month}, archive returned {response.month}")
        if any(row.draw.day.strftime("%Y-%m") != requested_month for row in response.rows):
            raise ValueError(f"Archive returned a draw outside {requested_month}")
        if not response.rows and requested_month not in _SUSPENDED_MONTHS and requested_month not in (
            months[0], months[-1]
        ):
            raise ValueError(f"No official results or documented suspension for {requested_month}")
        draws = [row for row in response.rows if start <= row.draw.day <= through]
        official.extend(draws)
        coverage.append({
            "month": response.month,
            "draw_count": len(draws),
            "source": ARCHIVE_URL,
            "retrieved_at": response.retrieved_at,
            "response_sha256": response.sha256,
            "no_draw_evidence": SUSPENSION_URL if requested_month in _SUSPENDED_MONTHS else None,
        })
    official.sort(key=lambda row: (row.draw.day, row.draw.draw_id))
    for day, entries in groupby(official, key=lambda row: row.draw.day):
        identities = [(row.draw.draw_id, row.draw.role) for row in entries]
        if identities not in ([(1, "main")], [(1, "main"), (2, "supplementary")]):
            raise ValueError(f"{day}: invalid official draw identities")
    if not official:
        raise ValueError("The verified range contains no official draws")

    local = tuple(draw for draw in history.draws if start <= draw.day <= through)
    rows = match_history(local, tuple(official))
    verified = {
        "lotto_results": {
            "total_draws": len(official),
            "synthetic": history.synthetic,
            "first_draw": official[0].draw.day.isoformat(),
            "last_draw": official[-1].draw.day.isoformat(),
            "draws": [
                {"date": draw.day.isoformat(), "draw_id": draw.draw_id,
                 "role": draw.role, "numbers": list(draw.numbers)}
                for draw in (entry.draw for entry in official)
            ],
        }
    }
    with staged_run(output_parent, "history") as (staging, destination):
        snapshot = staging / "verified_history.yaml"
        raw = yaml.safe_dump(verified, sort_keys=False).encode("utf-8")
        snapshot.write_bytes(raw)
        write_json(staging / "reconciliation.json", {
            "schema_version": VERIFICATION_VERSION,
            "source_history": history.path.name,
            "original_sha256": history.sha256,
            "verified_sha256": hashlib.sha256(raw).hexdigest(),
            "archive": ARCHIVE_URL,
            "from": start.isoformat(),
            "through": through.isoformat(),
            "draw_count": len(official),
            "original_draw_count": len(local),
            "distinct_dates": len({entry.draw.day for entry in official}),
            "synthetic": history.synthetic,
            "unresolved": [],
            "months": coverage,
            "rows": rows,
        }, pretty=True)
        load_verified_history(snapshot)
    return destination / "verified_history.yaml"
