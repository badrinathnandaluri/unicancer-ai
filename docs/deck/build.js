const pptxgen = require("pptxgenjs");
const path = require("path");
const IMG = (f) => path.join(__dirname, f);
const OUT = process.argv[2] || "UNICANCER_AI_review.pptx";

const PLUM = "3D1A3A", ROSE = "C2185B", TEAL = "0F7C7C", AMBER = "B7791F", INK = "2B2B2B", MUTED = "666666",
  TINT = "F8EEF3", TEALT = "E6F3F3", AMBT = "FBF3E4", WHITE = "FFFFFF", LINE = "E3D3DC";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.title = "UNICANCER AI: review";
pres.author = "UNICANCER AI team";
pres.theme = { headFontFace: "Cambria", bodyFontFace: "Calibri" };

pres.defineSlideMaster({
  title: "CONTENT", background: { color: WHITE },
  objects: [{ text: { text: "UNICANCER AI  ·  VNRVJIET CSE-AIML", options: { x: 0.6, y: 7.05, w: 6, h: 0.3, fontSize: 10, color: MUTED, fontFace: "Calibri" } } }],
  slideNumber: { x: 12.3, y: 7.05, w: 0.5, h: 0.3, fontSize: 10, color: MUTED, fontFace: "Calibri" },
});
pres.defineSlideMaster({ title: "DARK", background: { color: PLUM } });

function slide(title, sub) {
  const s = pres.addSlide({ masterName: "CONTENT" });
  s.addText(title, { x: 0.6, y: 0.35, w: 12.1, h: 0.75, fontFace: "Cambria", fontSize: 30, bold: true, color: PLUM, isTextBox: true, margin: 0 });
  if (sub) s.addText(sub, { x: 0.6, y: 1.1, w: 12.1, h: 0.45, fontSize: 16, color: MUTED, italic: true, isTextBox: true, margin: 0 });
  return s;
}
function card(s, x, y, w, h, head, body, fill = TINT, headColor = PLUM, bodySize = 14) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08 });
  s.addText(head, { x: x + 0.2, y: y + 0.12, w: w - 0.4, h: 0.45, fontSize: 17, bold: true, color: headColor, isTextBox: true, margin: 0, valign: "top" });
  const runs = Array.isArray(body) ? body.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < body.length - 1, paraSpaceAfter: 4 } })) : body;
  s.addText(runs, { x: x + 0.2, y: y + 0.6, w: w - 0.4, h: h - 0.7, fontSize: bodySize, color: INK, isTextBox: true, margin: 0, valign: "top" });
}
function stat(s, x, y, w, big, label, color = ROSE) {
  s.addText(big, { x, y, w, h: 0.9, fontFace: "Cambria", fontSize: 40, bold: true, color, isTextBox: true, margin: 0 });
  s.addText(label, { x, y: y + 0.9, w, h: 0.85, fontSize: 13, color: MUTED, isTextBox: true, margin: 0, valign: "top" });
}
function img(s, f, x, y, w, h, alt) { s.addImage({ path: IMG(f), x, y, w, h, altText: alt }); }

// 1 Title
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("UNICANCER AI", { x: 0.8, y: 1.6, w: 11.7, h: 1.1, fontFace: "Cambria", fontSize: 54, bold: true, color: WHITE, isTextBox: true, margin: 0 });
  s.addText("Multi-modal breast cancer diagnosis with explainable AI", { x: 0.8, y: 2.75, w: 11.7, h: 0.7, fontSize: 26, color: "F3C6D8", isTextBox: true, margin: 0 });
  s.addText("Does this woman have breast cancer? Five kinds of evidence, combined the way a clinician combines test results, and every step explains itself.",
    { x: 0.8, y: 3.6, w: 10.5, h: 0.9, fontSize: 17, color: "E8DDE6", italic: true, isTextBox: true, margin: 0 });
  s.addText([
    { text: "Team: Ashrith, Praneeth, Badrinath, Niveditha", options: { breakLine: true } },
    { text: "Guide: Mr. Bhupesh Deka", options: { breakLine: true } },
    { text: "B.Tech CSE (AI & ML), VNRVJIET · Implementation review" },
  ], { x: 0.8, y: 5.2, w: 9, h: 1.3, fontSize: 16, color: WHITE, isTextBox: true, margin: 0 });
  s.addNotes("Introduce the team and the one question the system answers: does this woman have breast cancer? Say that the review shows a working implementation, with a live demo at the end.");
}

// 2 Problem and goal
{
  const s = slide("One question, many kinds of evidence", "No single test settles a breast cancer diagnosis; clinicians combine several");
  card(s, 0.6, 1.8, 6.1, 4.9, "The clinical pathway we automate", [
    "Risk factors set the starting probability (age, density, family history)",
    "Screening mammogram: is there a suspicious finding?",
    "Ultrasound: is this lesion malignant?",
    "Biopsy: is the tissue tumour?",
    "Lymph-node slides: has it spread? (staging)",
    "Each result raises or lowers the probability; a clinician decides",
  ]);
  stat(s, 7.2, 1.9, 2.6, "5", "kinds of evidence in one system");
  stat(s, 10.0, 1.9, 2.8, "14", "public datasets from 9 countries");
  stat(s, 7.2, 3.9, 2.6, "Held-out", "every reported result is on data the model never trained on", TEAL);
  stat(s, 10.0, 3.9, 2.8, "Every", "module explains its answer, and the explanations were tested", TEAL);
  s.addNotes("Goal: not another single-image classifier, but a system that follows the real diagnostic pathway and gives a person-level answer with an explanation at every step.");
}

// 3 Data strategy
{
  const s = slide("The original dataset could not answer the question", "So the data strategy changed: the right public dataset for each stage, tested outside its source");
  card(s, 0.6, 1.8, 5.8, 4.9, "What we found", [
    "The first dataset (TCGA-linked) describes how severe a cancer is, not whether cancer is present",
    "Almost every patient in it has cancer, so cancer vs no cancer cannot be learned from it",
    "Some public datasets give near-perfect scores for the wrong reason: the samples were processed in batches that match the labels",
  ], AMBT, AMBER);
  s.addText("→", { x: 6.45, y: 3.7, w: 0.5, h: 0.8, fontSize: 40, color: ROSE, bold: true, isTextBox: true, margin: 0, align: "center" });
  card(s, 7.0, 1.8, 5.7, 4.9, "What we did", [
    "One suitable public dataset per stage of the pathway",
    "Every model tested on a hospital, lab or country it never saw (leave-one-hospital-out)",
    "Confound checks before trusting any result: shuffled labels, batch and site classifiers, simple baselines",
    "Failures kept and reported (blood test dropped)",
  ], TEALT, TEAL);
  s.addNotes("This answers the 'dataset is not proper' concern directly: we detected the problem and redesigned around it. Finding confounded data is a result in itself.");
}

// 4 Architecture
{
  const s = slide("System architecture", "Five modules → likelihood-ratio fusion → an answer in radiologists' terms");
  const mods = [["Risk factors", "BCSC registry\nlogistic regression"], ["Mammogram", "ResNet50 tiles\n+ tile map"], ["Ultrasound", "lesion finder +\nResNet50 classifier"],
    ["Biopsy RNA", "5,000-gene\nlogistic regression"], ["Lymph-node slides", "attention MIL\n(ABMIL)"]];
  mods.forEach(([h, b], i) => {
    const x = 0.6 + i * 2.5;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.9, w: 2.25, h: 1.5, fill: { color: TINT }, line: { color: LINE }, rectRadius: 0.08 });
    s.addText(h, { x: x + 0.1, y: 1.98, w: 2.05, h: 0.45, fontSize: 16, bold: true, color: PLUM, align: "center", isTextBox: true, margin: 0 });
    s.addText(b, { x: x + 0.1, y: 2.45, w: 2.05, h: 0.85, fontSize: 13, color: INK, align: "center", isTextBox: true, margin: 0 });
    s.addShape(pres.shapes.DOWN_ARROW, { x: x + 0.93, y: 3.5, w: 0.4, h: 0.45, fill: { color: ROSE }, line: { color: ROSE } });
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y: 4.05, w: 12.0, h: 0.95, fill: { color: PLUM }, line: { color: PLUM }, rectRadius: 0.08 });
  s.addText([{ text: "Fusion: ", options: { bold: true } }, { text: "posterior odds = pre-test odds × LR(mammogram) × LR(ultrasound) × LR(tissue) …   (each LR calibrated on external data)" }],
    { x: 0.8, y: 4.1, w: 11.6, h: 0.85, fontSize: 17, color: WHITE, isTextBox: true, margin: 0, valign: "middle" });
  const bands = [["Cancer unlikely", "≤ 2%  ·  BI-RADS 3", TEAL, TEALT], ["Uncertain: biopsy advised", "2–95%  ·  BI-RADS 4", AMBER, AMBT], ["Cancer highly likely", "≥ 95%  ·  BI-RADS 5", ROSE, TINT]];
  bands.forEach(([h, b, c, f], i) => {
    const x = 0.6 + i * 4.05;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 5.3, w: 3.85, h: 1.35, fill: { color: f }, line: { color: c, width: 1.5 }, rectRadius: 0.08 });
    s.addText(h, { x: x + 0.15, y: 5.4, w: 3.55, h: 0.5, fontSize: 17, bold: true, color: c, isTextBox: true, margin: 0 });
    s.addText(b, { x: x + 0.15, y: 5.9, w: 3.55, h: 0.5, fontSize: 14, color: INK, isTextBox: true, margin: 0 });
  });
  s.addNotes("Walk left to right. Each module outputs a probability, which becomes a likelihood ratio calibrated on external data. The final answer uses the ACR BI-RADS likelihood bands that radiologists already act on. Only a biopsy confirms cancer.");
}

// 5 Implementation
{
  const s = slide("Implementation", "A working web application, tested automatically");
  card(s, 0.6, 1.8, 5.2, 4.9, "Stack", [
    "Back end: Python, FastAPI (REST API, one predictor per module)",
    "Models: PyTorch + timm (ResNet50), scikit-learn, attention MIL",
    "Front end: HTML + JavaScript, 8 tabs (overview, person work-up, one per module, evidence)",
    "Printable per-person report with every explanation",
    "Automated smoke test of every API endpoint",
    "Reproducible: one script per experiment, one results file each",
  ], TINT, PLUM, 14);
  img(s, "overview.png", 6.1, 1.8, 6.6, 3.58, "Screenshot of the app's overview tab");
  s.addText("Overview tab: each stage with its data, validation and result", { x: 6.1, y: 5.45, w: 6.6, h: 0.4, fontSize: 12, color: MUTED, italic: true, isTextBox: true, margin: 0 });
  s.addNotes("The implementation is a full-stack app. Point out that every number shown in the app comes from a results file produced by a script, so everything is reproducible.");
}

// 6 Datasets
{
  const s = slide("Datasets: all public, from 9 countries", "Each module trained on one set of sources and tested on another");
  const H = { bold: true, color: WHITE, fill: { color: PLUM }, fontSize: 13 };
  const rows = [
    [{ text: "Module", options: H }, { text: "Dataset", options: H }, { text: "Where", options: H }, { text: "Size", options: H }, { text: "Role", options: H }],
    ["Risk factors", "BCSC Risk Estimation", "USA", "2.39 M mammograms", "train / held-out test"],
    ["Mammogram", "DMID; MIAS; CMMD", "India; UK; China", "510; 322; 1,872 breasts", "train; external tests"],
    ["Ultrasound", "BUSI; BrEaST; BUS-BRA", "Egypt; Poland; Brazil", "647; 252; 1,064 patients", "leave one hospital out"],
    ["Tissue RNA", "TCGA-BRCA; GSE58135; GTEx", "USA (3 sources)", "1,191; 140; 80 donors", "train; external tests"],
    ["Lymph nodes", "CAMELYON17", "Netherlands, 5 hospitals", "498 slides, 100 patients", "leave one hospital out"],
    ["Blood (dropped)", "GSE73002, GSE211692, GSE255660", "Japan; USA", "11,000+ sera", "confound found"],
  ];
  s.addTable(rows, { x: 0.6, y: 1.8, w: 12.1, colW: [1.9, 3.1, 2.4, 2.6, 2.1], fontSize: 13, color: INK, border: { type: "solid", pt: 0.5, color: LINE }, rowH: 0.55, fill: { color: WHITE } });
  s.addNotes("Stress the external tests: for every module, the reported number comes from a hospital, lab or country that was not used for training.");
}

// 7 Results chart
{
  const s = slide("Results on hospitals and labs the models never saw", "AUC: 0.5 = chance, 1.0 = perfect");
  s.addChart(pres.charts.BAR, [{
    name: "AUC", labels: ["Tissue RNA (external lab)", "Lymph-node slides (unseen hospitals)", "Ultrasound, Egypt", "Ultrasound, Brazil", "Ultrasound, Poland",
      "Ultrasound, lesion found automatically (mean)", "Risk factors (held-out)", "Mammogram (other country)"],
    values: [0.996, 0.954, 0.884, 0.795, 0.778, 0.767, 0.645, 0.54],
  }], {
    x: 0.6, y: 1.7, w: 8.2, h: 5.2, barDir: "bar", chartColors: [ROSE], showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
    dataLabelFontSize: 12, dataLabelColor: INK, dataLabelFontFace: "+mn-lt", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 12, catAxisLabelColor: INK, valAxisLabelColor: MUTED, valAxisMinVal: 0.5, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.1,
    valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" }, showLegend: false, catAxisOrientation: "maxMin",
  });
  card(s, 9.1, 1.8, 3.6, 4.9, "Reading the chart", [
    "Biopsy RNA and lymph-node slides transfer almost perfectly",
    "Ultrasound holds up across three countries",
    "Risk factors: modest, like published risk models (0.60–0.70)",
    "Screening mammogram does not transfer across sites: reported as a limitation",
  ], TINT, PLUM, 14);
  s.addNotes("All values are from data never used in training. Be upfront that the whole-mammogram model fails on other hospitals; the fusion therefore gives it a likelihood ratio close to 1, so it barely moves the answer.");
}

// 8 Ultrasound + lesion finder
{
  const s = slide("Ultrasound: the system now finds the lesion itself", "Lesion finder + classifier, each tested on a hospital it never saw");
  s.addChart(pres.charts.BAR, [
    { name: "Radiologist's box", labels: ["Egypt", "Poland", "Brazil"], values: [0.884, 0.778, 0.795] },
    { name: "Found automatically", labels: ["Egypt", "Poland", "Brazil"], values: [0.834, 0.714, 0.753] },
  ], {
    x: 0.6, y: 1.7, w: 6.0, h: 4.2, barDir: "col", barGrouping: "clustered", chartColors: [PLUM, ROSE], showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.00", dataLabelFontSize: 12, dataLabelColor: INK, dataLabelFontFace: "+mn-lt", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 13, catAxisLabelColor: INK, valAxisLabelColor: MUTED, valAxisMinVal: 0.5, valAxisMaxVal: 1.0, valAxisMajorUnit: 0.1,
    valGridLine: { color: "E6E6E6", size: 0.5 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 13, legendFontFace: "+mn-lt",
    showTitle: true, title: "Malignancy AUC per unseen hospital", titleFontSize: 14, titleColor: INK, titleFontFace: "+mn-lt",
  });
  img(s, "us_roi_demo.png", 6.9, 1.75, 2.6, 3.63, "Ultrasound heat map over a marked lesion");
  s.addText("Heat map: red regions pushed toward malignant", { x: 6.9, y: 5.45, w: 2.6, h: 0.6, fontSize: 12, color: MUTED, italic: true, isTextBox: true, margin: 0 });
  stat(s, 9.8, 1.8, 2.9, "86–89%", "the finder's most likely spot is on the lesion (chance 9–12%)", TEAL);
  stat(s, 9.8, 3.6, 2.9, "−0.05", "average AUC lost when no one draws the box", ROSE);
  s.addText("Radiologists' BI-RADS on the same women: 0.89–0.93, still better than the AI.", { x: 0.6, y: 6.2, w: 12, h: 0.45, fontSize: 14, color: INK, isTextBox: true, margin: 0 });
  s.addNotes("New since the last review: a lesion finder (segmentation head on ResNet50 features) proposes the box, so the ultrasound module runs without a reader. End to end it loses only 0.04–0.06 AUC compared with the radiologist's box.");
}

// 9 Lymph nodes
{
  const s = slide("Lymph-node staging with attention", "Attention-based multiple-instance learning on whole slides, CAMELYON17, 5 hospitals");
  img(s, "map_truth_macro.png", 0.6, 1.8, 6.4, 3.59, "Slide attention map with the pathologist's tumour outline");
  s.addText("Red: patches the model attended to. Blue ring: the pathologist's tumour outline, which the model never saw.", { x: 0.6, y: 5.5, w: 6.4, h: 0.7, fontSize: 13, color: MUTED, italic: true, isTextBox: true, margin: 0 });
  stat(s, 7.5, 1.8, 2.5, "0.954", "pooled AUC, each hospital unseen");
  stat(s, 10.2, 1.8, 2.5, "85 / 86", "macro-metastases detected");
  stat(s, 7.5, 3.8, 2.5, "41 / 59", "micro-metastases detected", AMBER);
  stat(s, 10.2, 3.8, 2.5, "0.915", "specificity on negative slides", TEAL);
  s.addNotes("The model learns from the slide label only, yet its attention lands on the tumour: on unseen hospitals the most-attended patch is tumour in 58% of outlined slides against 4.9% by chance, and in all 17 macro-metastases.");
}

// 10 Fusion
{
  const s = slide("Fusion: combining evidence like a clinician", "Each test multiplies the odds by its likelihood ratio; the waterfall shows the effect of each test");
  img(s, "waterfall.png", 0.6, 1.75, 7.2, 2.82, "Fusion waterfall from the app");
  s.addText("Work-up tab: how each result moved the probability (log-odds scale)", { x: 0.6, y: 4.62, w: 7.2, h: 0.4, fontSize: 12, color: MUTED, italic: true, isTextBox: true, margin: 0 });
  card(s, 8.1, 1.75, 4.6, 4.9, "Why likelihood ratios", [
    "Same arithmetic clinicians use for test results",
    "Each LR is calibrated on external data and capped by its test-set size",
    "A test that does not transfer gets an LR near 1, so it barely moves the answer",
    "Checked on two cohorts where the same women had two kinds of evidence: the product matched a jointly fitted model (0.703 vs 0.703; Brazil 0.921 vs 0.921)",
  ], TINT, PLUM, 14);
  card(s, 0.6, 5.15, 7.2, 1.5, "Output for the person", "Cancer unlikely (≤ 2%) · uncertain, biopsy advised (2–95%) · cancer highly likely (≥ 95%), plus a printable report with every explanation.", TEALT, TEAL, 14);
  s.addNotes("Explain the waterfall: starting probability from risk factors, then each test pushes it up or down. The same-women checks show that multiplying likelihood ratios works when the evidence comes from different sources; two readings of the same image share errors, which the app flags.");
}

// 11 Explainable AI
{
  const s = slide("Explainable AI: shown and tested", "Every module explains itself; an explanation counts only if it is faithful to the model and points where an expert would");
  const H = { bold: true, color: WHITE, fill: { color: PLUM }, fontSize: 13 };
  const rows = [
    [{ text: "Module", options: H }, { text: "Explanation shown", options: H }, { text: "How we tested it", options: H }, { text: "Result", options: H }],
    ["Risk, RNA, mammogram tiles", "each factor's / gene's / tile's exact contribution", "exact decomposition of a linear model", "faithful by construction"],
    ["Ultrasound", "class activation heat map", "blur the top-ranked quarter vs a random quarter", "top beats random in 80% of 180 held-out crops"],
    ["Lymph-node slides", "attention map over the slide", "remove the top 1% of patches vs 1% at random", "36% of positive slides flip vs 0%"],
    ["Lymph-node slides", "attention map over the slide", "compare with pathologists' outlines never used in training", "top patch is tumour: 58% vs 4.9% chance"],
    ["Lesion finder", "lesion probability map", "compare with radiologists' outlines", "most likely spot on the lesion in 86–89%"],
  ];
  s.addTable(rows, { x: 0.6, y: 1.8, w: 12.1, colW: [2.2, 3.1, 3.6, 3.2], fontSize: 13, color: INK, border: { type: "solid", pt: 0.5, color: LINE }, rowH: 0.62, fill: { color: WHITE } });
  s.addNotes("Most projects only display heat maps. We measured whether they are right: deletion tests for faithfulness and comparison with expert outlines for plausibility.");
}

// 12 What failed
{
  const s = slide("What did not work, and what it taught us", "Negative results are reported, not hidden");
  card(s, 0.6, 1.8, 3.9, 4.9, "Blood microRNA test", [
    "Published data gave AUC 0.99",
    "The cancer and control sera were measured in different batches and months",
    "In a clean prospective cohort: no better than age",
    "Dropped; the app shows why",
  ], AMBT, AMBER, 14);
  card(s, 4.7, 1.8, 3.9, 4.9, "Whole-image models", [
    "Whole mammograms and ultrasound images: models learned the hospital as much as the disease",
    "Focusing on the lesion and training on several hospitals fixed ultrasound (0.66 → 0.82)",
    "Mammography still needs more sites with normal images",
  ], AMBT, AMBER, 14);
  card(s, 8.8, 1.8, 3.9, 4.9, "Bugs caught by checking", [
    "Risk model had stopped before converging: young women were over-estimated 2×; fixed",
    "One test had stretched mammograms 1.4×; re-run and corrected",
    "Every correction is logged in WORKLOG.md",
  ], TEALT, TEAL, 14);
  s.addNotes("This slide shows engineering maturity: we checked results against the data and found confounds and bugs before they reached the app.");
}

// 13 Limitations and next steps
{
  const s = slide("Limitations and next steps");
  card(s, 0.6, 1.5, 5.9, 5.2, "Limitations", [
    "Each module was validated on its own public data; fusion was checked on two cohorts with two kinds of evidence per woman. A full multi-modal cohort with all tests per patient is not yet available publicly",
    "Screening mammogram does not transfer to new sites yet",
    "Research prototype: no prospective clinical evaluation",
  ], AMBT, AMBER, 14);
  card(s, 6.8, 1.5, 5.9, 5.2, "Next steps", [
    "Partner with a hospital for a same-patient multi-modal cohort, then fit and test the fusion jointly",
    "Train the mammogram model on more sites with normal images",
    "Fine-tune the image backbones instead of frozen features",
    "Pathology foundation-model features for slides",
  ], TEALT, TEAL, 14);
  s.addNotes("Close the technical part by naming the limits and the concrete plan. A same-patient cohort through a hospital collaboration is the key next step for the fusion.");
}

// 14 Demo
{
  const s = pres.addSlide({ masterName: "DARK" });
  s.addText("Live demo", { x: 0.8, y: 0.7, w: 11.7, h: 1.0, fontFace: "Cambria", fontSize: 44, bold: true, color: WHITE, isTextBox: true, margin: 0 });
  const steps = ["Overview: the pathway and how each stage was validated", "Person work-up: answers → combined probability → BI-RADS band → printable report",
    "Ultrasound: heat map, then 'Run the lesion finder'", "Lymph nodes: attention map, reveal the pathologist's outline",
    "Tissue RNA: genes that drove the call", "Evidence: every result file"];
  s.addText(steps.map((t, i) => ({ text: t, options: { bullet: { type: "number" }, breakLine: i < steps.length - 1, paraSpaceAfter: 8 } })),
    { x: 0.8, y: 1.9, w: 7.4, h: 4.4, fontSize: 18, color: "F3E6EE", isTextBox: true, margin: 0, valign: "top" });
  s.addImage({ path: IMG("looked.png"), x: 8.5, y: 1.9, w: 4.2, h: 2.46, altText: "Per-person report: what each test looked at" });
  s.addText("Thank you. Questions?", { x: 0.8, y: 6.4, w: 11.7, h: 0.6, fontSize: 22, color: "F3C6D8", bold: true, isTextBox: true, margin: 0 });
  s.addNotes("Switch to the browser (http://127.0.0.1:8765) and follow START_HERE.md's demo script. Open one ultrasound case beforehand so the network weights are already loaded.");
}

pres.writeFile({ fileName: OUT }).then((f) => console.log("wrote", f));
