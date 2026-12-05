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
  sampled: "#678A9C",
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
  if (value === null || value === "") return null;
  if (Object.hasOwn(links, heading)) return links[heading];
  if (numberFormat?.startsWith("yyyy-mm-dd")) {
    const isoTimestamp = value.length === 10 ? value + "T00:00:00Z" : value;
    return Date.parse(isoTimestamp) / 86_400_000 + 25_569;
  }
  return typeof value === "string" && value.startsWith("=") ? "'" + value : value;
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
  sheet.getRange("A:A").format.columnWidth = 2.83203125;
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
    const body = sheet.getRangeByIndexes(headerRow + start, 1, values.length, columns);
    body.values = values;
    body.format.font = { name: font, size: 10 };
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
  noteRange.format.rowHeight = 28;
}

const frozenColumns = {
  "Draw History": 4,
  "Forecasts": 4,
  "Feature History": 3,
  "Model Inputs": 3,
  "Components": 3,
  "Component Movement": 3,
  "Rolling Stats": 3,
  "Number Stats": 2,
};
for (const table of data.tables) book.worksheets.add(table.name);
for (const table of data.tables) {
  const sheet = book.worksheets.getItem(table.name);
  initialize(sheet, table);
  writeTable(sheet, table, table.name === "Summary" ? 5 : 6, table.name !== "Summary");
  if (table.name === "Summary") continue;
  addNote(sheet, table.note, 5, columnName(Math.min(7, table.columns.length)));
  sheet.freezePanes.freezeRows(6);
  if (frozenColumns[table.name]) sheet.freezePanes.freezeColumns(frozenColumns[table.name]);
}

const summary = book.worksheets.getItem("Summary");
summary.getRange("B5:M5").format.rowHeight = 14;
const sourceSummary = data.tables.find(table => table.name === "Summary");
const history = data.tables.find(table => table.name === "Draw History");
function bodyAddress(table, heading) {
  const index = table.columns.indexOf(heading);
  assert.notEqual(index, -1, heading);
  const col = columnName(index + 1);
  return col + "7:" + col + (table.rows.length + 6);
}
const statusAddress = bodyAddress(history, "Prediction status");
const statusRange = "'Draw History'!" + statusAddress;
const phaseRange = "'Draw History'!" + bodyAddress(history, "Phase");
const keyRange = "'Draw History'!" + bodyAddress(history, "Draw key");
const statusLabels = ["Feature warm-up", "Training warm-up", "Scored"];
summary.getRange("C:C").format.columnWidth = 29;
summary.getRange("D:E").format.columnWidth = 22;
summary.getRange("B12:G12").values = [
  ["Reconciled draws", ...statusLabels, "Development", "Holdout"],
];
setHeader(summary.getRange("B12:G12"));
summary.getRange("B13:G13").formulas = [[
  "=COUNTA(" + keyRange + ")",
  ...["C", "D", "E"].map(col => "=COUNTIFS(" + statusRange + "," + col + "12)"),
  "=COUNTIFS(" + phaseRange + ",F12)",
  "=COUNTIFS(" + phaseRange + ",G12)",
]];
const statuses = summary.getRange("B13:G13");
statuses.format.font = { name: font, size: 10, bold: true, color: palette.dark };
statuses.format.horizontalAlignment = "right";
statuses.setNumberFormat("#,##0");
summary.getRange("B:B").format.columnWidth = 23;
summary.getRange("B8:M9").format.fill = palette.focus;
addNote(summary, sourceSummary.note, 14, "M");

const statusCells = book.worksheets.getItem("Draw History").getRange(statusAddress);
statusCells.conditionalFormats.add("containsText", {
  text: "warm-up", format: { fill: "#FCF1D9", font: { color: "#674916" } },
});
const feature = data.tables.find(table => table.name === "Feature History");
const firstGapCol = columnName(feature.columns.indexOf("Gap 1") + 1);
const lastGapCol = columnName(feature.columns.indexOf("Gap 5") + 1);
book.worksheets.getItem(feature.name)
  .getRange(firstGapCol + "7:" + lastGapCol + (feature.rows.length + 6))
  .conditionalFormats.add("colorScale", {
    colors: ["#F5F8FA", "#D7E6ED", "#9ABACB"], thresholds: [1, 8, 24],
  });

const hits = data.tables.find(table => table.name === "Ticket Hits");
function hitStart(model) {
  const index = hits.rows.findIndex(row => row[0] === "Holdout" && row[1] === model && row[2] === 0);
  assert(index >= 0);
  return index + 7;
}
const controlStart = hitStart("Occurrence");
const dispersionStart = hitStart("Occurrence + Dispersion");
summary.getRange("B34:F34").values = [
  ["Hits", "Occurrence + Dispersion", "Occurrence", "Uniform ticket", "Fair expectation"],
];
setHeader(summary.getRange("B34:F34"));
summary.getRange("B34:F41").format.rowHeight = 14;
const bins = Array.from({ length: 7 }, (_, index) => {
  const control = controlStart + index;
  const dispersion = dispersionStart + index;
  return [
    "=TEXT('Ticket Hits'!D" + control + ',"0")',
    "='Ticket Hits'!E" + dispersion,
    "='Ticket Hits'!E" + control,
    "='Ticket Hits'!F" + control,
    "='Ticket Hits'!G" + control,
  ];
});
summary.getRange("B35:F41").formulas = bins;
summary.getRange("B35:F41").format.font = { name: font, size: 10 };
summary.getRange("C35:E41").setNumberFormat("#,##0");
summary.getRange("F35:F41").setNumberFormat("0.000000");
const chart = summary.charts.add("bar", summary.getRange("B34:F41"));
chart.title = "Ticket matches on the holdout";
chart.titleTextStyle.fontSize = 12;
chart.titleTextStyle.typeface = font;
chart.setPosition("B16", "L32");
chart.barOptions = { direction: "column", grouping: "clustered", gapWidth: 75 };
chart.legend = { position: "top", textStyle: { typeface: font } };
chart.xAxis = { axisType: "textAxis", majorGridlines: null, minorGridlines: null,
  textStyle: { typeface: font, fontSize: 10 } };
chart.yAxis = { min: 0, numberFormatCode: "0", numberFormatSourceLinked: false,
  majorGridlines: { width: 1, fill: "#EDEDED" }, textStyle: { typeface: font, fontSize: 10 } };
chart.yAxis.title.text = "Draws";
chart.xAxis.title.text = "Matching numbers";
[palette.dark, palette.comparison, palette.sampled, palette.reference].forEach((color, index) => {
  chart.series.items[index].fill = color;
});

book.recalculate();
const totals = summary.getRange("B13:G13").values[0];
assert.deepEqual(totals, [
  history.rows.length, ...statusLabels.map(name => data.status_counts[name] ?? 0),
  data.phase_counts.Development, data.phase_counts.Holdout,
]);
assert.equal(totals[4] + totals[5], totals[3]);
assert.equal(chart.series.items.length, 4);
assert.deepEqual(summary.getRange("B35:B41").values.flat(), ["0", "1", "2", "3", "4", "5", "6"]);
const inspection = await book.inspect({
  kind: "table", range: "Summary!B5:M13", include: "values,formulas",
  tableMaxRows: 10, tableMaxCols: 12, maxChars: 2200,
});
console.log(inspection.ndjson);

async function savePreview(sheetName, range, basename = sheetName) {
  const preview = await book.render({ sheetName, range, scale: 1, format: "png" });
  await fs.writeFile(path.join(build, basename + ".png"), new Uint8Array(await preview.arrayBuffer()));
}
for (const table of data.tables) {
  const range = table.name === "Summary" ? "A1:M42" : "A1:" + columnName(Math.min(9, table.columns.length)) + "14";
  await savePreview(table.name, range);
}
const firstScored = history.rows.findIndex(row => row[history.columns.indexOf("Prediction status")] === "Scored") + 7;
await savePreview("Draw History", "M" + Math.max(7, firstScored - 3) + ":W" + (firstScored + 4), "First predictions");
const errors = await book.inspect({
  kind: "match", searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#SPILL!|#CALC!",
  options: { useRegex: true, maxResults: 50 },
  summary: "Excel formula error scan",
});
console.log(errors.ndjson);

const workbook = await SpreadsheetFile.exportXlsx(book);
await workbook.save(path.join(build, "dispersion_draft.xlsx"));
console.log("Exported " + data.tables.length + " worksheets");
