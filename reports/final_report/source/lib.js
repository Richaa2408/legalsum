// Rendering helpers for the LegalSum final report (docx-js).
const fs = require("fs");
const path = require("path");
const d = require("docx");

const FONT = "Times New Roman";
const FIG = "C:/work/legalsum/reports/final_report/";
const EDA = "C:/work/legalsum/reports/eda/";
const PRES = "C:/work/legalsum/reports/presentation/";
const OPT = "C:/work/legalsum/reports/results/bm25_optuna/";
const SHOTS = "C:/Users/RICHA/AppData/Local/Temp/claude/ea0713a8ffc943d9/eef18513-dbf9-437b-860d-5017842cde8a/images/";

let chapter = 0, figN = 0, tabN = 0, eqN = 0;

// inline markup: **bold**, *italic*, `code`
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new d.TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new d.TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("`")) out.push(new d.TextRun({ text: t.slice(1, -1), font: "Courier New", size: 20, ...base }));
    else out.push(new d.TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new d.TextRun({ text: text.slice(last), ...base }));
  return out;
}

const P = (t, o = {}) => new d.Paragraph({ children: runs(t), alignment: d.AlignmentType.JUSTIFIED, spacing: { after: 120 }, ...o });
const C = (t, o = {}) => new d.Paragraph({ children: runs(t, o.run || {}), alignment: d.AlignmentType.CENTER, spacing: { after: o.after ?? 120, before: o.before ?? 0 } });

function H1(t, numbered = true, letter = null) {
  if (numbered) { chapter++; figN = 0; tabN = 0; eqN = 0; }
  else if (letter) { chapter = letter; figN = 0; tabN = 0; eqN = 0; }
  const label = numbered ? `Chapter ${chapter}: ${t}` : t;
  return new d.Paragraph({ heading: d.HeadingLevel.HEADING_1, pageBreakBefore: true, children: [new d.TextRun(label)] });
}
const H2 = (t) => new d.Paragraph({ heading: d.HeadingLevel.HEADING_2, children: [new d.TextRun(t)] });
const H3 = (t) => new d.Paragraph({ heading: d.HeadingLevel.HEADING_3, children: [new d.TextRun(t)] });
const PREH = (t) => new d.Paragraph({ style: "PrelimHeading", pageBreakBefore: true, children: [new d.TextRun(t)] });

const UL = (items) => items.map((t) => new d.Paragraph({ children: runs(t), numbering: { reference: "bullets", level: 0 }, alignment: d.AlignmentType.JUSTIFIED, spacing: { after: 60 } }));
const OL = (items, ref) => items.map((t) => new d.Paragraph({ children: runs(t), numbering: { reference: ref, level: 0 }, alignment: d.AlignmentType.JUSTIFIED, spacing: { after: 60 } }));

function tableCap(t) { tabN++; const lab = chapter === 0 ? `P.${tabN}` : `${chapter}.${tabN}`; return new d.Paragraph({ style: "TableCaption", keepNext: true, children: runs(`Table ${lab}: ${t}`) }); }
function figCap(t) { figN++; return new d.Paragraph({ style: "FigureCaption", children: runs(`Figure ${chapter}.${figN}: ${t}`) }); }
const nextFig = () => `Figure ${chapter}.${figN + 1}`;
const nextTab = () => `Table ${chapter}.${tabN + 1}`;
const nextEq = () => `(${chapter}.${eqN + 1})`;

const BORDER = { style: d.BorderStyle.SINGLE, size: 4, color: "808080" };
function TBL(caption, headers, rows, widths, opts = {}) {
  const total = 9026; // A4 width minus 2 x 1 inch
  const ws = widths.map((w) => Math.round((w / widths.reduce((a, b) => a + b, 0)) * total));
  ws[ws.length - 1] += total - ws.reduce((a, b) => a + b, 0);
  const fs_ = opts.size || 20;
  const cell = (t, i, head) => new d.TableCell({
    width: { size: ws[i], type: d.WidthType.DXA },
    borders: { top: BORDER, bottom: BORDER, left: BORDER, right: BORDER },
    shading: head ? { type: d.ShadingType.CLEAR, color: "auto", fill: "D9E2F3" } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new d.Paragraph({ spacing: { line: 240, after: 0 }, alignment: d.AlignmentType.LEFT, children: runs(String(t), { size: fs_, bold: head || undefined }) })],
  });
  const t = new d.Table({
    width: { size: total, type: d.WidthType.DXA }, columnWidths: ws,
    rows: [new d.TableRow({ tableHeader: true, cantSplit: true, children: headers.map((h, i) => cell(h, i, true)) }),
      ...rows.map((r) => new d.TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, i, false)) }))],
  });
  return [tableCap(caption), t, new d.Paragraph({ spacing: { after: 120 }, children: [] })];
}

function FIGURE(file, caption, widthIn = 6.2) {
  const buf = fs.readFileSync(file);
  // read PNG size
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const W = Math.round(widthIn * 96), H = Math.round(W * h / w);
  return [new d.Paragraph({ alignment: d.AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60, line: 240 },
    children: [new d.ImageRun({ type: "png", data: buf, transformation: { width: W, height: H }, altText: { title: caption, description: caption, name: path.basename(file) } })] }),
    figCap(caption)];
}

function EQ(text) {
  eqN++;
  return new d.Paragraph({ tabStops: [{ type: d.TabStopType.CENTER, position: 4513 }, { type: d.TabStopType.RIGHT, position: 9026 }],
    spacing: { before: 120, after: 120 },
    children: [new d.TextRun({ text: "\t" }), ...runs(text, { italics: false, font: "Cambria Math" }), new d.TextRun({ text: `\t(${chapter}.${eqN})` })] });
}

function CODE(lines) {
  return lines.map((l, i) => new d.Paragraph({ spacing: { line: 240, after: i === lines.length - 1 ? 160 : 0 },
    shading: { type: d.ShadingType.CLEAR, color: "auto", fill: "F2F2F2" },
    children: [new d.TextRun({ text: l || " ", font: "Courier New", size: 18 })] }));
}

// Part B structure for a statistical technique
function MATH(o) {
  const out = [];
  out.push(P(`**Concept.** ${o.concept}`));
  out.push(P(`**Mathematical expression.** ${o.exprIntro || "The quantity is defined in Equation " + nextEq() + "."}`));
  for (const e of [].concat(o.eq)) out.push(EQ(e));
  out.push(P(`**Notation.** ${o.notation}`));
  out.push(P(`**Implementation.** ${o.impl}`));
  out.push(P(`**Results.** ${o.results}`));
  out.push(P(`**Interpretation.** ${o.interp}`));
  out.push(P(`**Decision.** ${o.decision}`));
  return out;
}

const PB = () => new d.Paragraph({ children: [new d.PageBreak()] });
const marker = (t) => new d.Paragraph({ children: [new d.TextRun(t)] });

module.exports = { d, P, C, H1, H2, H3, PREH, UL, OL, TBL, FIGURE, EQ, CODE, MATH, PB, marker, nextFig, nextTab, nextEq, runs,
  FIG, EDA, PRES, OPT, SHOTS, FONT };
