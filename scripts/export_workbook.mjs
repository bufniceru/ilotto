import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const [runArgument, buildArgument] = process.argv.slice(2);
if (!runArgument || !buildArgument) {
  throw new Error("Provide the saved run directory and an empty workbook build directory");
}
const run = path.resolve(runArgument);
const build = path.resolve(buildArgument);
const data = JSON.parse(await fs.readFile(path.join(run, "report.json"), "utf8"));
assert.equal(data.schema_version, 1);
await fs.mkdir(build, { recursive: true });

const book = Workbook.create();
const palette = {
  dark: "#233B50",
  comparison: "#336B87",
  reference: "#9EACB6",
  band: "#EDF2F5",
  focus: "#E6F0F5",
  rule: "#BCCCD5",
  muted: "#526676",
};
const font = "Helvetica Neue";
const links = {
  "Sequence bulletin": "Loto Prono bulletin",
  "No-draw evidence": "Suspension notice",
  "Official archive": "Official monthly results",
};

function columnName(col) {
  let name = "";
  for (let index = col + 1; index > 0; index = Math.floor((index - 1) / 26)) {
    name = String.fromCharCode(65 + (index - 1) % 26) + name;
  }
  return name;
}

function excelCell(value, heading, numberFormat) {
  if (value === null) return null;
  if (Object.hasOwn(links, heading)) return links[heading];
  if (numberFormat?.startsWith("yyyy-mm-dd")) {
    const isoTimestamp = value.length === 10 ? value + "T00:00:00Z" : value;
    return Date.parse(isoTimestamp) / 86_400_000 + 25_569;
  }
  return value;
}

function setHeader(range) {
  range.format.fill = palette.band;
  range.format.font = { name: font, size: 10, bold: true, color: palette.dark };
  range.format.horizontalAlignment = "center";
  range.format.verticalAlignment = "center";
  range.format.rowHeight = 19;
  range.format.borders = { bottom: { style: "thin", color: palette.rule } };
}

function initialize(sheet, table) {
  const width = table.columns.length;
  sheet.showGridLines = false;
  sheet.getRange("A:A").format.columnWidth = 2.7109375;
  const title = sheet.getRangeByIndexes(1, 1, 1, width);
  title.format.borders = { bottom: { style: "thin", color: palette.rule } };
  sheet.getCell(1, 1).values = [[table.title]];
  sheet.getCell(1, 1).format.font = { name: font, size: 14, bold: true, color: palette.dark };
  title.format.rowHeight = 22;
  sheet.getRange("A2").values = [["x"]];
  sheet.getRange("A2").format.font = { name: font, size: 10, color: palette.rule };
  sheet.getRange("B3").values = [[table.name]];
  sheet.getRange("B3").format.font = { name: font, size: 10, color: palette.muted };
}

function writeTable(sheet, table, headerRow, withFilters) {
  const rows = table.rows;
  const headings = table.columns;
  const columns = headings.length;
  const count = rows.length;
  const header = sheet.getRangeByIndexes(headerRow - 1, 1, 1, columns);
  header.values = [headings];
  const widths = headings.map(heading => heading.length + 4);
  const firstValue = Array(columns).fill(null);
  for (let start = 0; start < count; start += 1500) {
    const values = rows.slice(start, start + 1500).map(row => row.map((value, index) => {
      const heading = headings[index];
      const cell = excelCell(value, heading, table.formats[heading]);
      if (firstValue[index] === null && cell !== null) firstValue[index] = cell;
      if (typeof cell === "string") widths[index] = Math.max(widths[index], cell.length + 3);
      return cell;
    }));
    sheet.getRangeByIndexes(headerRow + start, 1, values.length, columns).values = values;
  }
  if (count && withFilters) {
    const label = table.name.replace(/[^a-zA-Z0-9]/g, "");
    const address = "B" + headerRow + ":" + columnName(columns) + (headerRow + count);
    const grid = sheet.tables.add(address, true, label + "Table");
    grid.style = "TableStyleLight1";
    grid.showBandedRows = false;
    grid.showFilterButton = true;
  }
  setHeader(header);
  if (count) sheet.getRangeByIndexes(headerRow, 0, count, 1).format.rowHeight = 14;
  for (let index = 0; index < columns; index++) {
    const heading = headings[index];
    const col = columnName(index + 1);
    const dateWidth = table.formats[heading] === "yyyy-mm-dd hh:mm:ss" ? 23 : 0;
    const cellWidth = Math.max(9, dateWidth, Math.min(72, widths[index]));
    sheet.getRange(col + ":" + col).format.columnWidth = cellWidth;
    if (!count) continue;
    const body = sheet.getRangeByIndexes(headerRow, index + 1, count, 1);
    if (table.formats[heading]) body.setNumberFormat(table.formats[heading]);
    if (typeof firstValue[index] === "number") {
      body.format.horizontalAlignment = table.formats[heading] === "yyyy-mm-dd" ? "center" : "right";
    }
    if (Object.hasOwn(links, heading)) {
      body.format.font = { name: font, size: 10, underline: "single", color: palette.comparison };
    }
  }
}

function addNote(sheet, note, row, lastColumn) {
  if (!note) return;
  const noteRange = sheet.getRange("B" + row + ":" + lastColumn + row);
  noteRange.merge();
  sheet.getCell(row - 1, 1).values = [[note]];
  noteRange.format.font = { name: font, size: 10, color: palette.muted, italic: true };
  noteRange.format.wrapText = true;
  noteRange.format.rowHeight = 25;
}

for (const table of data.tables) book.worksheets.add(table.name);
for (const table of data.tables) {
  const sheet = book.worksheets.getItem(table.name);
  initialize(sheet, table);
  writeTable(sheet, table, table.name === "Summary" ? 5 : 6, table.name !== "Summary");
  if (table.name === "Summary") continue;
  addNote(sheet, table.note, 5, columnName(Math.min(7, table.columns.length)));
  sheet.freezePanes.freezeRows(6);
  if (["Draw History", "Forecasts", "Feature History", "Number Stats"].includes(table.name)) {
    sheet.freezePanes.freezeColumns(table.name === "Feature History" ? 4 : 2);
  }
}

const summary = book.worksheets.getItem("Summary");
summary.getRange("B5:M5").format.rowHeight = 14;
const sourceSummary = data.tables.find(table => table.name === "Summary");
const history = data.tables.find(table => table.name === "Draw History");
const statusColumn = columnName(history.columns.indexOf("Prediction status") + 1);
const phaseColumn = columnName(history.columns.indexOf("Phase") + 1);
const statusRange = "'Draw History'!" + statusColumn + "7:" + statusColumn + (history.rows.length + 6);
const phaseRange = "'Draw History'!" + phaseColumn + "7:" + phaseColumn + (history.rows.length + 6);
const statusLabels = ["Feature warm-up", "Training warm-up", "Scored"];
summary.getRange("C:E").format.columnWidth = 19;
summary.getRange("B12:G12").values = [
  ["Verified draws", ...statusLabels, "Development", "Holdout"],
];
setHeader(summary.getRange("B12:G12"));
summary.getRange("B13:G13").formulas = [[
  "=COUNTA(" + statusRange + ")",
  ...statusLabels.map(status => "=COUNTIF(" + statusRange + ',"' + status + '")'),
  "=COUNTIF(" + phaseRange + ',"Development")',
  "=COUNTIF(" + phaseRange + ',"Holdout")',
]];
summary.getRange("B13:G13").format.font = { name: font, size: 10, bold: true, color: palette.dark };
summary.getRange("B13:G13").format.horizontalAlignment = "right";
summary.getRange("B13:G13").setNumberFormat("#,##0");
const holdoutRow = 5 + sourceSummary.rows.length;
summary.getRange("B" + holdoutRow + ":M" + holdoutRow).format.fill = palette.focus;
addNote(summary, sourceSummary.note, 14, "M");

const hits = data.tables.find(table => table.name === "Ticket Hits");
const firstHoldout = hits.rows.findIndex(row => row[0] === "Holdout") + 7;
summary.getRange("B34:E34").values = [["Hits", "Model", "Uniform ticket", "Fair expectation"]];
setHeader(summary.getRange("B34:E34"));
summary.getRange("B34:E41").format.rowHeight = 14;
const bins = Array.from({ length: 7 }, (_, index) => {
  const row = firstHoldout + index;
  return [
    "=TEXT('Ticket Hits'!D" + row + ',"0")',
    "='Ticket Hits'!E" + row,
    "='Ticket Hits'!F" + row,
    "='Ticket Hits'!G" + row,
  ];
});
summary.getRange("B35:E41").formulas = bins;
summary.getRange("E35:E41").setNumberFormat("0.000000");
const chart = summary.charts.add("bar", summary.getRange("B34:E41"));
chart.title = "Ticket matches on the holdout";
chart.titleTextStyle.fontSize = 12;
chart.titleTextStyle.typeface = font;
chart.setPosition("B16", "L32");
chart.barOptions = { direction: "column", grouping: "clustered", gapWidth: 75 };
chart.legend = { position: "top", textStyle: { typeface: font } };
chart.xAxis = { axisType: "textAxis", textStyle: { typeface: font, fontSize: 10 } };
chart.yAxis = { min: 0, numberFormatCode: "0", numberFormatSourceLinked: false };
chart.yAxis.title.text = "Draws";
chart.xAxis.title.text = "Matching numbers";
[palette.dark, palette.comparison, palette.reference].forEach((color, index) => {
  chart.series.items[index].fill = color;
});

book.recalculate();
const totals = summary.getRange("B13:G13").values[0];
assert.deepEqual(totals.slice(0, 4), [history.rows.length, ...statusLabels.map(name => data.status_counts[name] ?? 0)]);
assert.equal(totals[4] + totals[5], totals[3]);
assert.equal(chart.series.items.length, 3);
const inspection = await book.inspect({
  kind: "table", range: "Summary!B5:M13", include: "values,formulas",
  tableMaxRows: 10, tableMaxCols: 12, maxChars: 2200,
});
console.log(inspection.ndjson);

for (const table of data.tables) {
  const range = table.name === "Summary" ? "A1:M42" : "A1:" + columnName(Math.min(9, table.columns.length)) + "14";
  const preview = await book.render({ sheetName: table.name, range, scale: 1, format: "png" });
  await fs.writeFile(
    path.join(build, table.name + ".png"), new Uint8Array(await preview.arrayBuffer()),
  );
}
const errors = await book.inspect({
  kind: "match", searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 50 },
  summary: "Excel formula error scan",
});
console.log(errors.ndjson);

const workbook = await SpreadsheetFile.exportXlsx(book);
await workbook.save(path.join(build, "freshness_backtest.xlsx"));
console.log("Exported " + data.tables.length + " worksheets");
