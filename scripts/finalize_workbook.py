"""Format, check, and publish the dispersion workbook with native source links."""

import argparse
import json
import math
import os
import posixpath
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter

SPREADSHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
PACKAGE = "{http://schemas.openxmlformats.org/package/2006/relationships}"
OFFICE = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
HYPERLINK = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink"
SOURCE_COLUMNS = {"Sequence bulletin", "No-draw evidence", "Official archive"}
AFTER_HYPERLINKS = {
    "printOptions", "pageMargins", "pageSetup", "headerFooter", "rowBreaks", "colBreaks",
    "customProperties", "cellWatches", "ignoredErrors", "smartTags", "drawing",
    "legacyDrawing", "legacyDrawingHF", "picture", "oleObjects", "controls", "webPublishItems",
    "tableParts", "extLst",
}


def _sheet_parts(archive: ZipFile) -> dict[str, str]:
    book = etree.fromstring(archive.read("xl/workbook.xml"))
    rels = etree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    paths = {node.get("Id"): node.get("Target") for node in rels}
    return {
        node.get("name"): target.lstrip("/") if target.startswith("/") else posixpath.join("xl", target)
        for node in book.find(SPREADSHEET + "sheets")
        for target in [paths[node.get(OFFICE + "id")]]
    }


def complete_export(draft: Path, destination: Path, tables: list[dict]) -> None:
    """Keep the authored workbook and attach native Excel links in schema order."""
    updates = {}
    with ZipFile(draft, "r") as source:
        sheets = _sheet_parts(source)
        for table in tables:
            references = [
                (f"{get_column_letter(index + 2)}{row_number}", row[index])
                for index, name in enumerate(table["columns"])
                if name in SOURCE_COLUMNS
                for row_number, row in enumerate(table["rows"], 7)
                if row[index]
            ]
            if not references:
                continue
            sheet_part = sheets[table["name"]]
            folder, name = posixpath.split(sheet_part)
            rel_part = posixpath.join(folder, "_rels", f"{name}.rels")
            sheet = etree.fromstring(source.read(sheet_part))
            if rel_part in source.namelist():
                rels = etree.fromstring(source.read(rel_part))
            else:
                rels = etree.Element(PACKAGE + "Relationships", nsmap={None: PACKAGE[1:-1]})
            link_element = etree.Element(SPREADSHEET + "hyperlinks")
            index = next(
                (i for i, element in enumerate(sheet)
                 if etree.QName(element).localname in AFTER_HYPERLINKS), len(sheet),
            )
            sheet.insert(index, link_element)
            identities = {rel.get("Id") for rel in rels}
            for number, (cell, target) in enumerate(references, 1):
                if not target.startswith("https://www.loto.ro/"):
                    raise ValueError(f"Unexpected source URL for {table['name']} {cell}")
                identity = f"rIdSourceLink{number}"
                if identity in identities:
                    raise ValueError(f"Duplicate source link relationship {identity}")
                etree.SubElement(rels, PACKAGE + "Relationship", Id=identity, Type=HYPERLINK,
                                 Target=target, TargetMode="External")
                etree.SubElement(link_element, SPREADSHEET + "hyperlink", ref=cell,
                                 attrib={OFFICE + "id": identity})
            updates[sheet_part] = etree.tostring(sheet, encoding="UTF-8", xml_declaration=True)
            updates[rel_part] = etree.tostring(rels, encoding="UTF-8", xml_declaration=True)
        with ZipFile(destination, "w", compression=ZIP_DEFLATED, compresslevel=6) as output:
            for entry in source.namelist():
                body = updates.pop(entry) if entry in updates else source.read(entry)
                output.writestr(entry, body)
            for entry, body in updates.items():
                output.writestr(entry, body)


def _verify_scores(rows: list[dict], draws: dict[str, dict], summary: list[dict]) -> None:
    by_cutoff = {}
    by_draw = defaultdict(dict)
    by_phase = defaultdict(list)
    baselines = {}
    for cells in rows:
        draw_key = cells["Draw key"]
        draw = draws[draw_key]
        winning = {draw[f"N{i}"] for i in range(1, 7)}
        estimated = [cells[f"P{number:02}"] for number in range(1, 50)]
        assert all(0 < probability < 1 for probability in estimated)
        assert math.isclose(math.fsum(estimated), 6, abs_tol=1e-10)
        ticket = set(map(int, cells["Predicted ticket"].split()))
        uniform = set(map(int, cells["Uniform ticket"].split()))
        rank = sorted(range(1, 50), key=lambda number: (-estimated[number - 1], number))
        assert ticket == set(rank[:6]) and len(uniform) == 6 and all(1 <= n <= 49 for n in uniform)
        assert cells["Hits"] == len(winning & ticket)
        assert cells["Uniform hits"] == len(winning & uniform)
        assert set(map(int, (cells["Matched numbers"] or "").split())) == winning & ticket
        assert set(map(int, (cells["Uniform matched"] or "").split())) == winning & uniform
        brier = math.fsum(
            (probability - (number in winning)) ** 2 for number, probability in enumerate(estimated, 1)
        ) / 49
        log_loss = -math.fsum(
            math.log(max(probability, 1e-12)) if number in winning
            else math.log(max(1-probability, 1e-12))
            for number, probability in enumerate(estimated, 1)
        ) / 49
        assert math.isclose(cells["Brier"], brier, abs_tol=1e-12)
        assert math.isclose(cells["Log loss"], log_loss, abs_tol=1e-12)
        assert cells["Window last draw"].split(":")[0] < cells["Date"].date().isoformat()
        assert cells["Date"] == cells["Cutoff date"] == draw["Date"]
        assert cells["Window last draw"] == draw["Last eligible draw"]
        assert cells["Window first draw"] == draw["Window first draw"]
        assert cells["Training targets"] == draw["Training targets"]
        assert cells["Phase"] == draw["Phase"]
        cutoff = cells["Date"], cells["Model"]
        forecast = (estimated, ticket, uniform, cells["Training targets"])
        assert by_cutoff.setdefault(cutoff, forecast) == forecast
        assert baselines.setdefault(cells["Date"], (uniform, cells["Uniform seed"])) == (
            uniform, cells["Uniform seed"],
        )
        assert cells["Model"] not in by_draw[draw_key]
        by_draw[draw_key][cells["Model"]] = cells
        by_phase[cells["Phase"], cells["Model"]].append(cells)

    assert set(by_draw) == {key for key, draw in draws.items() if draw["Prediction status"] == "Scored"}
    for key, model_rows in by_draw.items():
        assert set(model_rows) == {"Occurrence", "Occurrence + Dispersion"}
        draw = draws[key]
        for label, model in (("Occurrence", "Occurrence"), ("Dispersion", "Occurrence + Dispersion")):
            row = model_rows[model]
            assert draw[f"{label} ticket"] == row["Predicted ticket"]
            assert draw[f"{label} matched"] == row["Matched numbers"]
            assert draw[f"{label} hits"] == row["Hits"]
            assert math.isclose(draw[f"{label} Brier"], row["Brier"], abs_tol=1e-12)
            assert math.isclose(draw[f"{label} log loss"], row["Log loss"], abs_tol=1e-12)
            assert draw["Uniform ticket"] == row["Uniform ticket"]
            assert draw["Uniform hits"] == row["Uniform hits"]

    p = 6 / 49
    for row in summary:
        scores = by_phase[row["Phase"], row["Model"]]
        assert len(scores) == row["Draws"]
        for source, output in (
            ("Brier", "Brier"), ("Log loss", "Log loss"), ("Hits", "Mean hits"),
            ("Uniform hits", "Uniform mean hits"),
        ):
            assert math.isclose(row[output], fmean(score[source] for score in scores), abs_tol=1e-12)
        assert math.isclose(row["Fair Brier"], p * (1 - p), abs_tol=1e-12)
        assert math.isclose(row["Fair log loss"], -p * math.log(p) - (1 - p) * math.log1p(-p), abs_tol=1e-12)
        assert math.isclose(row["Fair hit mean"], p * 6, abs_tol=1e-12)


def _verify_geometry(rows: list[dict], draws: dict[str, dict]) -> None:
    previous = None
    for row in rows:
        draw = draws[row["Draw key"]]
        numbers = tuple(draw[f"N{i}"] for i in range(1, 7))
        assert numbers == tuple(row[f"Rank {i}"] for i in range(1, 7))
        gaps = [b - a for a, b in zip(numbers, numbers[1:])]
        span = sum(gaps)
        assert gaps == [row[f"Gap {i}"] for i in range(1, 6)]
        assert (span, 49 - span) == (row["Span"], row["Wrap"])
        for threshold in (1, 2, 3, 5):
            cuts = sum(gap > threshold for gap in gaps)
            assert row[f"Count h={threshold}"] == 1 + cuts
            assert row[f"Circular count h={threshold}"] == max(1, cuts + (49 - span > threshold))
        if previous is None:
            assert row["Wasserstein"] is None and row["Shape Wasserstein"] is None
        else:
            delta = [after - before for before, after in zip(previous, numbers, strict=True)]
            assert delta == [row[f"Rank {i} change"] for i in range(1, 7)]
            assert math.isclose(row["Wasserstein"], fmean(map(abs, delta)), abs_tol=1e-12)
            previous_span = previous[-1] - previous[0]
            shape = fmean(
                abs((after - numbers[0]) / span - (before - previous[0]) / previous_span)
                for before, after in zip(previous, numbers, strict=True)
            )
            assert math.isclose(row["Shape Wasserstein"], shape, abs_tol=1e-12)
        previous = numbers


def verify_workbook(path: Path, report: dict) -> None:
    book = load_workbook(path, data_only=True, read_only=True)
    assert book.sheetnames == [table["name"] for table in report["tables"]]
    saved = {}
    try:
        for table in report["tables"]:
            name, expected = table["name"], table["rows"]
            worksheet = book[name]
            header_row = 5 if name == "Summary" else 6
            values = worksheet.iter_rows(
                min_row=header_row, max_row=header_row + len(expected), min_col=2,
                max_col=1 + len(table["columns"]), values_only=True,
            )
            assert tuple(table["columns"]) == next(values), name
            for index, (observed, original) in enumerate(zip(values, expected, strict=True), header_row + 1):
                for heading, actual, value in zip(table["columns"], observed, original, strict=True):
                    if value is not None and table["formats"].get(heading) == "yyyy-mm-dd":
                        assert isinstance(actual, datetime) and actual.date().isoformat() == value, (name, index, heading)
                    elif value is not None and table["formats"].get(heading) == "yyyy-mm-dd hh:mm:ss":
                        assert isinstance(actual, datetime) and abs(
                            (actual.replace(tzinfo=UTC) - datetime.fromisoformat(value)).total_seconds()
                        ) < 0.002, (name, index, heading)
                    elif heading in SOURCE_COLUMNS and value:
                        assert type(actual) is str and actual, (name, index, heading)
                    elif isinstance(value, float):
                        assert type(actual) in (float, int) and math.isclose(actual, value, rel_tol=1e-12, abs_tol=1e-15), (name, index, heading)
                    elif value == "" and actual is None:
                        continue
                    else:
                        assert actual == value, (name, index, heading, actual, value)
                if name in {"Draw History", "Forecasts", "Summary", "Number Stats", "Feature History", "Model Inputs"}:
                    saved.setdefault(name, []).append(dict(zip(table["columns"], observed, strict=True)))

        draw_rows = saved["Draw History"]
        actual = {row["Draw key"]: row for row in draw_rows}
        assert len(actual) == len(draw_rows)
        status = Counter(row["Prediction status"] for row in draw_rows)
        phases = Counter(row["Phase"] for row in draw_rows if row["Phase"])
        assert status == report["status_counts"]
        assert phases == report["phase_counts"]
        assert tuple(next(book["Summary"].iter_rows(
            min_row=13, max_row=13, min_col=2, max_col=7, values_only=True,
        ))) == (
            len(actual), status["Feature warm-up"], status["Training warm-up"], status["Scored"],
            phases["Development"], phases["Holdout"],
        )
        _verify_scores(saved["Forecasts"], actual, saved["Summary"])
        _verify_geometry(saved["Feature History"], actual)
        assert sum(row["Observed count"] for row in saved["Number Stats"]) == 6 * len(actual)
        for index, row in enumerate(saved["Model Inputs"]):
            winning = {actual[row["Draw key"]][f"N{i}"] for i in range(1, 7)}
            assert all(row[f"Number {i:02}"] == (i in winning) for i in range(1, 50))
            assert row["Lag available"] == bool(index)
    finally:
        book.close()

    with ZipFile(path) as archive:
        sheets = _sheet_parts(archive)
        for name, frozen in {"Draw History": 4, "Forecasts": 4, "Feature History": 3,
                             "Model Inputs": 3, "Reconciliation": 0}.items():
            sheet = etree.fromstring(archive.read(sheets[name]))
            pane = sheet.find(f".//{SPREADSHEET}pane")
            assert pane is not None and int(pane.get("ySplit", 0)) == 6, name
            assert int(pane.get("xSplit", 0)) == frozen, name
            assert sheet.find(SPREADSHEET + "tableParts") is not None, name
        chart_parts = [name for name in archive.namelist()
                       if "/charts/chart" in name and name.endswith(".xml")]
        assert len(chart_parts) == 1
        chart = etree.fromstring(archive.read(chart_parts[0]))
        chart_ns = {"c": "http://schemas.openxmlformats.org/drawingml/2006/chart"}
        series = chart.xpath(".//c:barChart/c:ser", namespaces=chart_ns)
        assert len(series) == 4
        for column, entry in zip("CDEF", series, strict=True):
            formulas = [node.text for node in entry.xpath(".//c:f", namespaces=chart_ns)]
            assert any("$B$35:$B$41" in formula for formula in formulas)
            assert any(f"${column}$35:${column}$41" in formula for formula in formulas)
        for name in ("Archive Months", "Reconciliation"):
            table = next(table for table in report["tables"] if table["name"] == name)
            expected_links = {
                f"{get_column_letter(index + 2)}{row_number}": row[index]
                for index, column in enumerate(table["columns"]) if column in SOURCE_COLUMNS
                for row_number, row in enumerate(table["rows"], 7) if row[index]
            }
            if not expected_links:
                continue
            sheet_part = sheets[name]
            folder, filename = posixpath.split(sheet_part)
            sheet = etree.fromstring(archive.read(sheet_part))
            relationships = etree.fromstring(archive.read(posixpath.join(folder, "_rels", filename + ".rels")))
            targets = {node.get("Id"): node.get("Target") for node in relationships if node.get("Type") == HYPERLINK}
            saved_links = {
                link.get("ref"): targets[link.get(OFFICE + "id")]
                for link in sheet.find(SPREADSHEET + "hyperlinks")
            }
            assert saved_links == expected_links
    print(f"Verified {len(report['tables'])} sheets, {len(actual)} draw rows, "
          f"and {len(saved['Forecasts'])} per-variant forecast rows.")


def format_and_check(path: Path, tables: list[dict], tools: Path) -> None:
    print_roles: list[str] = []
    title_and_gutter: list[str] = []
    for table in tables:
        name = table["name"]
        if name == "Summary":
            role = "--print-output"
        elif len(table["rows"]) > 50 or len(table["columns"]) > 12:
            role = "--print-input"
        else:
            role = "--print-support"
        print_roles.extend((role, name))
        last = get_column_letter(len(table["columns"]) + 1)
        title_and_gutter.extend(("--title", f"{name}!B2:{last}2", "--gutter", f"{name}!A"))

    def run(script: str, *args: str) -> None:
        command = [sys.executable]
        if script == "set_default_font.py" and not hasattr(os, "fchmod"):
            # The workbook copy already inherits the run directory's Windows ACL.
            command.extend(("-c", "\n".join((
                "import os, runpy, sys",
                "from pathlib import Path",
                "os.fchmod = lambda fd, mode: None",
                "sys.argv = sys.argv[1:]",
                "sys.path.insert(0, str(Path(sys.argv[0]).parent))",
                "runpy.run_path(sys.argv[0], run_name='__main__')",
            ))))
        subprocess.run([*command, str(tools / script), str(path), *args], check=True)

    run("set_default_font.py", "--middle", *print_roles)
    run("check_style.py", "--middle", *print_roles, *title_and_gutter)
    run("check_formulas.py", "--direct-link", "Summary!C35:F41")
    run("check_worksheet_order.py")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("--style-tools", type=Path, required=True, help="Spreadsheets skill container_tools")
    args = parser.parse_args()
    run = args.run.resolve()
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    destination = run / "dispersion_backtest.xlsx"
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=run, prefix=".workbook-") as directory:
        pending = Path(directory) / destination.name
        complete_export(args.draft, pending, report["tables"])
        format_and_check(pending, report["tables"], args.style_tools)
        verify_workbook(pending, report)
        pending.rename(destination)
    print(destination)


if __name__ == "__main__":
    main()
