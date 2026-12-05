"""Attach native source links, reopen the workbook, and publish it after validation."""

import argparse
import json
import math
import posixpath
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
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
    """Keep the authored workbook and apply native links and body typography."""
    updates = {}
    with ZipFile(draft, "r") as source:
        sheets = _sheet_parts(source)
        styles = etree.fromstring(source.read("xl/styles.xml"))
        for font in styles.find(SPREADSHEET + "fonts"):
            size = font.find(SPREADSHEET + "sz")
            name = font.find(SPREADSHEET + "name")
            if size.get("val") == "11" and name.get("val") in ("Carlito", "Helvetica Neue"):
                size.set("val", "10")
                name.set("val", "Helvetica Neue")
        updates["xl/styles.xml"] = etree.tostring(styles, encoding="UTF-8", xml_declaration=True)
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


def _verify_scores(headers: tuple[str, ...], rows: list[tuple], actual: dict) -> None:
    fair_probability = 6 / 49
    by_cutoff = {}
    for row in rows:
        cells = dict(zip(headers, row))
        winning = set(actual[cells["Draw key"]])
        estimated = [cells[f"P{number:02}"] for number in range(1, 50)]
        assert all(0 <= probability <= 1 for probability in estimated)
        assert math.isclose(math.fsum(estimated), 6, abs_tol=1e-10)
        ticket = set(map(int, cells["Predicted ticket"].split(", ")))
        uniform = set(map(int, cells["Uniform ticket"].split(", ")))
        rank = sorted(range(1, 50), key=lambda number: (-estimated[number - 1], number))
        assert ticket == set(rank[:6]) and len(uniform) == 6 and all(1 <= n <= 49 for n in uniform)
        assert cells["Hits"] == len(winning & ticket)
        assert cells["Uniform hits"] == len(winning & uniform)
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
        assert math.isclose(cells["Fair Brier"], fair_probability * (1-fair_probability), abs_tol=1e-12)
        assert cells["Last training draw"].split(":")[0] < cells["Date"].date().isoformat()
        assert cells["Date"] == cells["Cutoff date"]
        cutoff = cells["Date"], cells["Model"]
        forecast = (estimated, ticket, uniform, cells["Training targets"])
        assert by_cutoff.setdefault(cutoff, forecast) == forecast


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
                    elif heading in SOURCE_COLUMNS and value is not None:
                        assert type(actual) is str and actual, (name, index, heading)
                    elif isinstance(value, float):
                        assert type(actual) in (float, int) and math.isclose(actual, value, rel_tol=1e-12, abs_tol=1e-15), (name, index, heading)
                    elif value == "" and actual is None:
                        continue
                    else:
                        assert actual == value, (name, index, heading, actual, value)
                if name in {"Draw History", "Forecasts", "Number Stats", "Pair Counts", "Draw Overlap"}:
                    saved.setdefault(name, []).append(observed)

        draw_rows = saved["Draw History"]
        actual = {row[2]: row[4:10] for row in draw_rows}
        assert len(actual) == len(draw_rows)
        status = Counter(row[10] for row in draw_rows)
        assert status == report["status_counts"]
        assert tuple(next(book["Summary"].iter_rows(
            min_row=13, max_row=13, min_col=2, max_col=5, values_only=True,
        ))) == (len(actual), status["Feature warm-up"], status["Training warm-up"], status["Scored"])
        forecast_table = next(table for table in report["tables"] if table["name"] == "Forecasts")
        _verify_scores(tuple(forecast_table["columns"]), saved["Forecasts"], actual)
        assert sum(row[1] for row in saved["Number Stats"]) == 6 * len(actual)
        assert len(saved["Pair Counts"]) == math.comb(49, 2)
        assert sum(row[2] for row in saved["Pair Counts"]) == math.comb(6, 2) * len(actual)
        assert len(saved["Draw Overlap"]) == len(actual) - 1
        for earlier, later, repeated in saved["Draw Overlap"]:
            assert len(set(actual[earlier]) & set(actual[later])) == repeated
    finally:
        book.close()

    with ZipFile(path) as archive:
        sheets = _sheet_parts(archive)
        for name in ("Draw History", "Forecasts", "Feature History", "Reconciliation"):
            sheet = etree.fromstring(archive.read(sheets[name]))
            pane = sheet.find(f".//{SPREADSHEET}pane")
            assert pane is not None and int(pane.get("ySplit", 0)) == 6, name
            assert sheet.find(SPREADSHEET + "tableParts") is not None, name
        chart_parts = [name for name in archive.namelist()
                       if "/charts/chart" in name and name.endswith(".xml")]
        assert len(chart_parts) == 1
        chart = etree.fromstring(archive.read(chart_parts[0]))
        chart_ns = {"c": "http://schemas.openxmlformats.org/drawingml/2006/chart"}
        series = chart.xpath(".//c:barChart/c:ser", namespaces=chart_ns)
        assert len(series) == 3
        for column, entry in zip("CDE", series):
            formulas = [node.text for node in entry.xpath(".//c:f", namespaces=chart_ns)]
            assert any(f"${column}$35:${column}$41" in formula for formula in formulas)
        for name in ("Archive Months", "Reconciliation"):
            sheet_part = sheets[name]
            folder, filename = posixpath.split(sheet_part)
            sheet = etree.fromstring(archive.read(sheet_part))
            relationships = etree.fromstring(archive.read(posixpath.join(folder, "_rels", filename + ".rels")))
            targets = {node.get("Id"): node.get("Target") for node in relationships if node.get("Type") == HYPERLINK}
            saved_links = {
                link.get("ref"): targets[link.get(OFFICE + "id")]
                for link in sheet.find(SPREADSHEET + "hyperlinks")
            }
            table = next(table for table in report["tables"] if table["name"] == name)
            assert saved_links == {
                f"{get_column_letter(index + 2)}{row_number}": row[index]
                for index, column in enumerate(table["columns"]) if column in SOURCE_COLUMNS
                for row_number, row in enumerate(table["rows"], 7) if row[index]
            }
    print(f"Verified {len(report['tables'])} sheets, {len(actual)} draw rows, "
          f"and {len(saved['Forecasts'])} per-variant forecast rows.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("draft", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    destination = run / "freshness_backtest.xlsx"
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=run, prefix=".workbook-") as directory:
        pending = Path(directory) / destination.name
        complete_export(args.draft, pending, report["tables"])
        verify_workbook(pending, report)
        pending.rename(destination)
    print(destination)


if __name__ == "__main__":
    main()
