const fs = require("fs");
const { d, FONT } = require("./lib");
const p1 = require("./part1"), p2 = require("./part2"), p3 = require("./part3"), p4 = require("./part4");

const N = JSON.parse(fs.readFileSync("C:/work/legalsum/reports/final_report/report_numbers.json", "utf8"));
const pres = Object.values(N.presence_vs_length_corr);
const n = {
  descriptive: N.descriptive, logLen: N.log_contract_chars, art: N.artefacts, phi: N.top_phi_pairs,
  presMean: pres.reduce((a, b) => a + b, 0) / pres.length,
  sp: { spans: N.numeric_corr.log_length.spans, cats: N.numeric_corr.log_length.categories, sc: N.numeric_corr.spans.categories },
  groups: N.groups_test, imp: N.optuna_importance, cm: N.presence_cm, rb: N.recall_by_length, beats: N.deberta_beats_roberta,
};

const front = [...p1.prelims()];
const body = [...p1.ch1(), ...p1.ch2(), ...p1.ch3(), ...p1.ch4(), ...p2.ch5(), ...p2.ch6(n), ...p2.ch7(n), ...p2.ch8(),
  ...p3.ch9(), ...p3.ch10(n), ...p3.ch11(n), ...p4.ch12(), ...p4.ch13(), ...p4.ch14(), ...p4.ch15(), ...p4.refs(), ...p4.appendix()];

const page = { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440, header: 709, footer: 709 } };
const footer = (fmt) => new d.Footer({ children: [new d.Paragraph({ alignment: d.AlignmentType.CENTER, children: [new d.TextRun({ children: [d.PageNumber.CURRENT] })] })] });
const header = new d.Header({ children: [new d.Paragraph({ alignment: d.AlignmentType.RIGHT,
  children: [new d.TextRun({ text: "LegalSum — Final Project Report", italics: true, size: 18, color: "666666" })] })] });

const doc = new d.Document({
  creator: "LegalSum project group", title: "LegalSum: Final Project Report",
  description: "Final project implementation report, Project Life Cycle Management",
  features: { updateFields: true },
  styles: {
    default: { document: { run: { font: FONT, size: 24 }, paragraph: { spacing: { line: 360 } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 32, bold: true }, paragraph: { spacing: { before: 0, after: 240, line: 360 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true }, paragraph: { spacing: { before: 240, after: 120, line: 360 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true }, paragraph: { spacing: { before: 180, after: 60, line: 360 }, keepNext: true, outlineLevel: 2 } },
      { id: "PrelimHeading", name: "Prelim Heading", basedOn: "Normal", next: "Normal",
        run: { font: FONT, size: 32, bold: true }, paragraph: { alignment: d.AlignmentType.CENTER, spacing: { before: 0, after: 240 }, keepNext: true } },
      { id: "FigureCaption", name: "Figure Caption", basedOn: "Normal", next: "Normal",
        run: { font: FONT, size: 22, italics: true }, paragraph: { alignment: d.AlignmentType.CENTER, spacing: { before: 0, after: 240, line: 276 } } },
      { id: "TableCaption", name: "Table Caption", basedOn: "Normal", next: "Normal",
        run: { font: FONT, size: 22, bold: true }, paragraph: { alignment: d.AlignmentType.CENTER, spacing: { before: 120, after: 80, line: 276 }, keepNext: true } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: d.LevelFormat.BULLET, text: "•", alignment: d.AlignmentType.LEFT,
    style: { paragraph: { indent: { left: 567, hanging: 283 } } } }] }] },
  sections: [
    { properties: { page: { ...page, pageNumbers: { start: 1, formatType: d.NumberFormat.LOWER_ROMAN } }, titlePage: true },
      footers: { default: footer(), first: new d.Footer({ children: [] }) }, children: [...p1.cover(), ...front] },
    { properties: { page: { ...page, pageNumbers: { start: 1, formatType: d.NumberFormat.DECIMAL } } },
      headers: { default: header }, footers: { default: footer() }, children: body },
  ],
});

d.Packer.toBuffer(doc).then((b) => {
  const out = "C:/work/legalsum/reports/final_report/LegalSum_Final_Report.docx";
  fs.writeFileSync(out, b);
  console.log("wrote", out, b.length);
});
