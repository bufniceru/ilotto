import hashlib
import json
from datetime import date
from pathlib import Path

import pytest
import yaml

from ilotto.history import Draw, draw_numbers, load_history, load_verified_history
from ilotto.reconcile import ArchiveMonth, PublishedDraw, parse_official_month, reconcile_history


@pytest.mark.parametrize("numbers", [[1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 5], [1, 2, 3, 4, 5, 50],
                                    [True, 2, 3, 4, 5, 6], ["1", 2, 3, 4, 5, 6]])
def test_draw_validation_rejects_bad_winning_numbers(numbers: list[object]) -> None:
    with pytest.raises(ValueError):
        draw_numbers(numbers)
    assert draw_numbers([49, 5, 4, 3, 2, 1]) == (1, 2, 3, 4, 5, 49)


def _synthetic_history(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text(yaml.safe_dump({"lotto_results": {"synthetic": True, "draws": rows}}), encoding="utf-8")
    return path


def test_history_rejects_duplicate_identity(tmp_path: Path) -> None:
    row = {"date": "2000-01-02", "draw_id": 1, "numbers": [1, 2, 3, 4, 5, 6]}
    path = _synthetic_history(tmp_path / "synthetic.yaml", [row, row])
    with pytest.raises(ValueError, match="Duplicate draw key"):
        load_history(path)


def test_reconciliation_adds_draw_and_preserves_original(tmp_path: Path) -> None:
    first, second = date(2000, 1, 2), date(2000, 1, 3)
    main = (1, 2, 3, 4, 5, 6)
    supplement = (7, 8, 9, 10, 11, 12)
    missing = (13, 14, 15, 16, 17, 18)
    path = _synthetic_history(tmp_path / "synthetic.yaml", [
        {"date": first, "draw_id": 1, "numbers": list(supplement)},
        {"date": date(2000, 1, 4), "draw_id": 1, "numbers": list(main)},
    ])
    before = path.read_bytes()

    def fake_month(month: str) -> ArchiveMonth:
        rows = (
            PublishedDraw(Draw(first, 1, main, "main")),
            PublishedDraw(Draw(first, 2, supplement, "supplementary")),
            PublishedDraw(Draw(second, 1, missing, "main")),
        )
        return ArchiveMonth(month, rows, "2000-01-04T00:00:00Z", hashlib.sha256(b"synthetic").hexdigest())

    with pytest.raises(ValueError, match="history reconcile"):
        load_verified_history(path)
    snapshot = reconcile_history(path, date(2000, 1, 4), tmp_path / "out", fetch_month=fake_month)
    verified = load_verified_history(snapshot)
    assert path.read_bytes() == before
    assert verified.history.synthetic
    assert [row.numbers for row in verified.history.draws] == [main, supplement, missing]
    rows = verified.reconciliation["rows"]
    assert rows[0]["original_key"] == "2000-01-04:1" and rows[0]["date_changed"]
    assert rows[1]["original_key"] == "2000-01-02:1" and rows[1]["draw_id_changed"]
    assert rows[2]["original_key"] is None and rows[2]["added"]

    evidence_path = snapshot.with_name("reconciliation.json")
    evidence = verified.reconciliation
    evidence["months"] = []
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete monthly coverage"):
        load_verified_history(snapshot)
    snapshot.write_bytes(snapshot.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="fingerprint"):
        load_verified_history(snapshot)


def test_official_month_parser_orders_main_before_supplementary() -> None:
    form = (
        """<form id="formSubmit"><select name="select-year"><option value="2000" selected>"""
        """</option></select><select name="select-month"><option value="1" selected>"""
        """</option></select></form>"""
    )
    official = []
    for role, numbers in ((" EXTRAGERI SPECIALE", range(7, 13)), ("", range(1, 7))):
        balls = "".join(f'<img src="/bile/{number}.png">' for number in numbers)
        official.append(
            '<div class="rezultate-extrageri-content">' + balls
            + f'<p>Detalii castiguri{role} la 6/49 din <span>02.01.2000</span></p></div>'
        )
    rows = parse_official_month(form + "".join(official), "2000-01")
    assert [(row.draw.draw_id, row.draw.role) for row in rows] == [(1, "main"), (2, "supplementary")]
    assert rows[0].draw.numbers == tuple(range(1, 7))
    with pytest.raises(ValueError, match="another month"):
        parse_official_month(form, "2000-02")
    with pytest.raises(ValueError, match="needs bulletin"):
        parse_official_month(form + "".join(official).replace(" EXTRAGERI SPECIALE", ""), "2000-01")
