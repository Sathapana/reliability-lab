"use strict";

const $ = (id) => document.getElementById(id);
const EXAMPLES = {
  krippendorff: { name: "krippendorff_2011.csv", measurement: "ordinal" },
  sentiment: { name: "sentiment_panel.csv", measurement: "nominal" },
  human_llm_audit: { name: "human_llm_audit.csv", measurement: "ordinal" },
};
const NUMERIC = /^-?\d+(\.\d+)?(e-?\d+)?$/i;

// ------------------------------------------------------------------ worker

const worker = new Worker("worker.js?v=36662bad17", { type: "module" });
const pending = new Map();
let nextId = 1;
let engineReady = false;
let engineError = null;

function call(cmd, payload) {
  if (engineError) return Promise.resolve({ ok: false, error: engineError });
  const id = nextId++;
  return new Promise((resolve) => {
    pending.set(id, resolve);
    worker.postMessage({ id, cmd, payload });
  });
}

function setEngine(state, text) {
  $("engine").className = `pill ${state}`;
  $("engine-text").textContent = text;
}

if (typeof window.ANALYSIS_SOURCE === "string") {
  worker.postMessage({ cmd: "init", payload: { source: window.ANALYSIS_SOURCE } });
}

worker.onmessage = ({ data }) => {
  if (data.type === "status") setEngine("", data.text);
  else if (data.type === "ready") {
    engineReady = true;
    setEngine("ready", "Python ready");
    $("lib-version").textContent = data.version;
  } else if (data.type === "fatal") {
    failEngine(`Python could not start in this browser: ${data.error}`);
  } else if (data.type === "result") {
    pending.get(data.id)?.(data.result);
    pending.delete(data.id);
  }
};

worker.onerror = (event) => {
  event.preventDefault();
  failEngine("Python could not be downloaded (cdn.jsdelivr.net). Check your connection or "
    + "content blocker, then reload the page.");
};

// A failed start answers every waiting request, so no button is left hanging.
function failEngine(message) {
  engineError = message;
  setEngine("failed", "Python failed to load");
  showError(message);
  setBusy("");
  for (const resolve of pending.values()) resolve({ ok: false, error: message });
  pending.clear();
}

window.addEventListener("unhandledrejection", (event) => {
  setBusy("");
  showError(`Something went wrong: ${event.reason?.message ?? event.reason}`);
});

// ------------------------------------------------------------------ helpers

// The line under the file picker: what is loading, or what is loaded.
function setBusy(text) {
  const line = $("file-name");
  line.textContent = text;
  line.hidden = !text;
}

function showError(message) {
  const box = $("error");
  box.textContent = message;
  box.hidden = !message;
}

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else node.setAttribute(k, v);
  }
  for (const child of children) node.append(child);
  return node;
}

function fmt(x, digits = 3) {
  if (x === null || x === undefined) return "–";
  if (typeof x === "number") return x.toFixed(digits);
  return String(x);
}

function fmtSigned(x, digits = 3) {
  if (x === null || x === undefined) return "–";
  if (typeof x === "number") return `${x > 0 ? "+" : ""}${x.toFixed(digits)}`;
  return String(x);
}

function renderTable(target, frame, emptyText = "Nothing to show.") {
  target.replaceChildren();
  if (!frame) return;
  if (!frame.rows.length) {
    target.append(el("p", { class: "table-empty muted" }, emptyText));
    return;
  }
  // A column with nothing in any row only pushes the others off screen.
  const kept = frame.columns.map((_, j) => j).filter((j) => frame.rows.some((r) => r[j] !== null));
  frame = {
    columns: kept.map((j) => frame.columns[j]),
    rows: frame.rows.map((r) => kept.map((j) => r[j])),
  };
  const numeric = frame.columns.map((_, j) =>
    frame.rows.every((r) => r[j] === null || typeof r[j] === "number"));
  // Counts stay whole; a column with any fraction gets four decimals throughout.
  const whole = frame.columns.map((_, j) =>
    numeric[j] && frame.rows.every((r) => r[j] === null || Number.isInteger(r[j])));
  const head = el("tr", {}, ...frame.columns.map((c, j) =>
    el("th", numeric[j] ? { class: "num", scope: "col" } : { scope: "col" }, c)));
  const body = frame.rows.map((row) => el("tr", {}, ...row.map((v, j) => {
    const cls = [numeric[j] ? "num" : "", v === null ? "null" : ""].join(" ").trim();
    return el("td", cls ? { class: cls } : {}, fmt(v, whole[j] ? 0 : 4));
  })));
  target.append(el("table", {}, el("thead", {}, head), el("tbody", {}, ...body)));
}

function renderMatrix(title, rowLabels, colLabels, matrix, digits = 1) {
  const max = Math.max(...matrix.flat(), 1e-9);
  const head = el("tr", {}, el("th", {}, ""), ...colLabels.map((v) => el("th", { scope: "col" }, v)));
  const rows = matrix.map((row, i) => el("tr", {}, el("th", { scope: "row" }, rowLabels[i]),
    ...row.map((x) => {
      const share = x / max;
      const td = el("td", { class: "cell" }, digits === 0 ? String(Math.round(x)) : x.toFixed(digits));
      // Capped so the text colour stays readable on the darkest cell in both themes.
      td.style.background = `rgba(var(--heat), ${(0.06 + 0.49 * share).toFixed(3)})`;
      return td;
    })));
  return el("div", { class: "matrix" }, el("h3", { class: "sub" }, title),
    el("table", {}, el("thead", {}, head), el("tbody", {}, ...rows)));
}

function fillSelect(select, columns, chosen, optional = false) {
  select.replaceChildren();
  if (optional) select.append(el("option", { value: "" }, "(none)"));
  for (const c of columns) select.append(el("option", { value: c }, c));
  select.value = chosen ?? "";
}

function setAsOptions(values) {
  $("as-options").replaceChildren(el("option", { value: "missing" }),
    ...values.map((v) => el("option", { value: v })));
}

function splitValues(text) {
  return text.split(",").map((t) => t.trim()).filter(Boolean);
}

function guessMeasurement(values) {
  return values.length && values.every((v) => NUMERIC.test(v)) ? "ordinal" : "nominal";
}

function syncControls() {
  const design = $("design").value;
  const isAlignment = design === "human_llm_alignment";
  $("consensus-wrap").hidden = !isAlignment;

  // Alignment always uses paired unit resampling; disable non-unit schemes.
  const schemeSel = $("scheme");
  for (const opt of schemeSel.options) {
    if (opt.value === "two_way" || opt.value === "kalpha") {
      opt.disabled = isAlignment;
    }
  }
  if (isAlignment && (schemeSel.value === "two_way" || schemeSel.value === "kalpha")) {
    schemeSel.value = "units";
  }

  // BCa is available for the units scheme only.
  const methodSel = $("method");
  const allowBca = schemeSel.value === "units";
  for (const opt of methodSel.options) {
    if (opt.value === "bca") opt.disabled = !allowBca;
  }
  if (!allowBca && methodSel.value === "bca") {
    methodSel.value = "percentile";
  }
  methodSel.disabled = schemeSel.value === "none";

  if (!running) $("run").textContent = isAlignment ? "Compute alignment" : "Compute alpha";
}

// ------------------------------------------------------------------ loading

let tableName = "";
let running = false;
let lastRun = null; // the settings behind the results on the page
let latestLoad = 0;

// Returns whether the table is ready to run: false on an error, or when another
// table was picked while this one waited for Python.
async function loadTable(name, bytes, measurement) {
  const load = ++latestLoad;
  showError("");
  setBusy(engineReady
    ? `Opening ${name}…`
    : `Opening ${name} as soon as Python has loaded (${$("engine-text").textContent})`);
  const ext = (name.match(/\.[^.]+$/) || [".csv"])[0].toLowerCase();
  const res = await call("inspect", { ext, bytes });
  if (load !== latestLoad) return false;
  if (!res.ok) {
    setBusy("");
    showError(res.error);
    return false;
  }
  tableName = name;
  setBusy(`${name} · ${res.n_rows.toLocaleString()} rows`);
  lastRun = null;
  $("run-status").textContent = "";
  const g = res.guesses;
  fillSelect($("unit"), res.columns, g.unit);
  fillSelect($("rater"), res.columns, g.rater);
  fillSelect($("value"), res.columns, g.value);
  fillSelect($("status"), res.columns, g.status, true);
  fillSelect($("model_id"), res.columns, g.model_id, true);
  fillSelect($("condition_id"), res.columns, g.condition_id, true);
  $("design").value = res.design || "human_panel";
  $("consensus").value = res.consensus || "";
  $("values").value = res.values.join(", ");
  setAsOptions(res.values);
  $("measurement").value = measurement || guessMeasurement(res.values);
  $("mapping").disabled = false;
  $("settings").disabled = false;
  $("run").disabled = running;
  syncControls();
  $("output").hidden = true;
  $("empty").hidden = false;
  $("start").hidden = true;
  renderTable($("preview"), res.preview);
  return true;
}

async function refreshValues() {
  const res = await call("values", { value: $("value").value, status: $("status").value });
  if (res.ok) {
    $("values").value = res.values.join(", ");
    setAsOptions(res.values);
  }
}

$("file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (file) await loadTable(file.name, await file.arrayBuffer());
});

const drop = $("drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", async (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  const file = e.dataTransfer.files[0];
  if (file) await loadTable(file.name, await file.arrayBuffer());
});

document.querySelectorAll("[data-example]").forEach((button) => {
  button.addEventListener("click", async () => {
    const key = button.dataset.example;
    const ex = EXAMPLES[key];
    const text = window.EXAMPLE_DATA?.[key];
    if (!text) {
      showError("The example data did not load; reload the page.");
      return;
    }
    const bytes = new TextEncoder().encode(text).buffer;
    if (await loadTable(ex.name, bytes, ex.measurement)) await compute();
  });
});

$("value").addEventListener("change", refreshValues);
$("status").addEventListener("change", refreshValues);
$("design").addEventListener("change", syncControls);
$("scheme").addEventListener("change", syncControls);

// ------------------------------------------------------------------ reading and plot

// Rows of a {columns, rows} frame as objects.
function records(frame) {
  return frame.rows.map((row) => Object.fromEntries(frame.columns.map((c, j) => [c, row[j]])));
}

const isNum = (x) => typeof x === "number";
const POLICY_NAMES = {
  as_missing: "failed attempts as missing",
  as_category: "failed attempts as their own category",
  sensitivity_pessimistic: "pessimistic for failed attempts",
  sensitivity_optimistic: "optimistic for failed attempts",
};
const policyName = (name) => POLICY_NAMES[name] ?? name;

// Which side of zero a paired interval for the gap lies on; null without an interval.
function gapSide(row) {
  if (!isNum(row.gap_low) || !isNum(row.gap_high)) return null;
  if (row.gap_high < 0) return "below";
  return row.gap_low > 0 ? "above" : "includes";
}

function alignmentReading(r) {
  const pct = r.summary.interval ? Math.round(r.summary.interval.confidence * 100) : null;
  const rows = records(r.estimates);
  const lines = [];
  for (const row of rows.filter((x) => x.estimate === "as_missing").slice(0, 4)) {
    const side = gapSide(row);
    if (side === null) continue;
    const who = row.llm_coder;
    lines.push({
      below: `${who} agrees with the humans less than they agree with each other: the paired ${pct}% interval for the gap is below zero.`,
      above: `${who} agrees with the humans more than they agree with each other: the paired ${pct}% interval for the gap is above zero.`,
      includes: `This sample does not show whether ${who} agrees with the humans less or more than they agree with each other: the paired ${pct}% interval for the gap includes zero. That is not evidence that the two are equal.`,
    }[side]);
    const moved = rows.filter((x) => x.llm_coder === who && x.estimate !== "as_missing"
      && gapSide(x) !== null && gapSide(x) !== side);
    if (moved.length) {
      lines.push(`The answer depends on how failed attempts are treated. ${moved.map((x) =>
        `Under ${x.estimate} the interval is ${fmtSigned(x.gap_low)} to ${fmtSigned(x.gap_high)}${{ below: ", below zero", above: ", above zero", includes: ", which includes zero" }[gapSide(x)]}.`).join(" ")}`);
    }
  }
  return lines;
}

function alphaReading(r) {
  const iv = r.summary.interval;
  const lines = [];
  if (iv && isNum(iv.low) && isNum(iv.high)) {
    const pct = Math.round(iv.confidence * 100);
    const inside = [0.667, 0.8].filter((c) => iv.low < c && iv.high >= c).map((c) => c.toFixed(3));
    if (inside.length) {
      lines.push(`The ${pct}% interval includes ${inside.join(" and ")}, so this sample does not settle which side of ${inside.length > 1 ? "them" : "it"} alpha is on.`);
    } else if (iv.low >= 0.8) {
      lines.push(`The whole ${pct}% interval is at or above 0.800, the customary level for relying on the data.`);
    } else if (iv.high < 0.667) {
      lines.push(`The whole ${pct}% interval is below 0.667, the customary minimum for even tentative conclusions.`);
    } else {
      lines.push(`The whole ${pct}% interval is between 0.667 and 0.800, the customary range for tentative conclusions only.`);
    }
  }
  const alphas = records(r.estimates).map((x) => x.alpha).filter(isNum);
  const [low, high] = [Math.min(...alphas), Math.max(...alphas)];
  if (alphas.length > 1 && fmt(low) !== fmt(high)) {
    lines.push(`Depending on how failed attempts are treated, alpha is between ${fmt(low)} and ${fmt(high)}.`);
  }
  return lines;
}

function renderReading(lines) {
  $("reading").replaceChildren(...lines.map((t) => el("p", {}, t)));
}

function alignmentPlot(r) {
  const s = r.summary;
  const rows = [];
  const human = s.interval?.human_pairwise;
  if (isNum(s.alpha_human_human)) {
    rows.push({ label: "Humans with each other", point: s.alpha_human_human, low: human?.low, high: human?.high, reference: true });
  }
  for (const x of records(r.estimates).filter((e) => e.estimate === "as_missing" && isNum(e.alpha_llm_human))) {
    rows.push({ label: `${x.llm_coder} with humans`, point: x.alpha_llm_human, low: x.llm_human_low, high: x.llm_human_high });
  }
  for (const x of r.consensus_estimates ? records(r.consensus_estimates) : []) {
    if (x.estimate === "as_missing" && isNum(x.alpha_consensus)) {
      rows.push({ label: `${x.llm_coder} with ${s.consensus_coder}`, point: x.alpha_consensus, low: x.low, high: x.high });
    }
  }
  return {
    rows,
    cutoffs: [],
    caption: "Krippendorff's alpha, averaged over pairs of coders, failed attempts as missing. Overlapping intervals do not settle the comparison: the paired gap does.",
  };
}

function alphaPlot(r) {
  const rows = records(r.estimates).filter((x) => isNum(x.alpha))
    .map((x) => ({ label: policyName(x.estimate), point: x.alpha, low: x.low, high: x.high }));
  const same = rows.every((x) => ["point", "low", "high"].every((k) => x[k] === rows[0][k]));
  return {
    rows: same && rows.length > 1 ? [{ ...rows[0], label: "every missing-data policy" }] : rows,
    cutoffs: [0.667, 0.8],
    caption: "Krippendorff's alpha by missing-data policy. Dashed lines: his customary cut-offs, 0.667 for tentative conclusions and 0.800 for relying on the data. They are conventions, not tests.",
  };
}

// Point and interval per row on a shared axis that ends at 1, perfect agreement.
// Every number is also printed beside its row and in the tables below.
function renderPlot({ rows, cutoffs, caption }) {
  const figure = $("plot");
  figure.replaceChildren();
  if (!rows.length) return;
  const lowest = Math.min(0.6, ...rows.flatMap((x) => [x.point, x.low]).filter(isNum));
  const min = Math.max(-1, Math.floor(lowest * 5 - 0.05) / 5);
  const at = (x) => `${(100 * (Math.max(x, min) - min)) / (1 - min)}%`;
  const step = 1 - min > 1 ? 0.5 : 0.2;
  const ticks = [];
  for (let t = 1; t >= min - 1e-9; t -= step) ticks.push(t);
  const mark = (cls, styles) => {
    const node = el("span", { class: cls });
    Object.assign(node.style, styles);
    return node;
  };
  const body = rows.map((x) => {
    const hasInterval = isNum(x.low) && isNum(x.high);
    const track = el("span", { class: "plot-track", "aria-hidden": "true" },
      ...ticks.map((t) => mark("plot-grid", { left: at(t) })),
      ...cutoffs.filter((c) => c > min).map((c) => mark("plot-cutoff", { left: at(c) })));
    if (hasInterval) track.append(mark("plot-bar", { left: at(x.low), width: `calc(${at(x.high)} - ${at(x.low)})` }));
    track.append(mark("plot-dot", { left: at(x.point) }));
    return el("div", { class: x.reference ? "plot-row reference" : "plot-row" },
      el("span", { class: "plot-label" }, x.label), track,
      el("span", { class: "plot-value" }, el("strong", {}, fmt(x.point)),
        hasInterval ? ` (${fmt(x.low)} to ${fmt(x.high)})` : ""));
  });
  const axis = el("span", { class: "plot-track" }, ...ticks.map((t) => {
    const tick = mark("plot-tick", { left: at(t) });
    tick.textContent = (Math.round(t * 10) / 10).toFixed(1);
    return tick;
  }));
  figure.append(...body,
    el("div", { class: "plot-row plot-axis", "aria-hidden": "true" }, el("span", {}), axis, el("span", {})),
    el("figcaption", {}, caption));
}

// ------------------------------------------------------------------ analysis

function renderMessages(r, undefinedReason) {
  const messages = $("messages");
  messages.replaceChildren();
  if (undefinedReason) {
    messages.append(el("div", { class: "note warn" }, el("strong", {}, "Alpha is undefined: "),
      undefinedReason));
  }
  if (r.warnings.length) {
    messages.append(el("div", { class: "note warn" }, el("strong", {}, "Warnings"),
      el("ul", {}, ...r.warnings.map((w) => el("li", {}, el("code", {}, w.category), ` ${w.message}`)))));
  }
  if (r.notes.length) {
    messages.append(el("details", { class: "note info notes" },
      el("summary", {}, `How this was computed (${r.notes.length} notes)`),
      el("ul", {}, ...r.notes.map((n) => el("li", {}, n)))));
  }
}

function renderAlignmentResult(r) {
  const s = r.summary;
  const hasHumans = s.n_humans > 0;
  $("alpha-title").textContent = hasHumans ? "LLM–human alignment" : "Consensus alignment";
  $("alpha-sub").textContent = `· ${s.measurement} · ${s.primary_llm || "LLM"} · failed attempts as missing`;
  $("alpha").textContent = s.alpha === null ? "undefined" : s.alpha.toFixed(3);

  const iv = s.interval;
  if (iv) {
    const pct = Math.round(iv.confidence * 100);
    const methodLabel = iv.method_used && iv.method_used !== iv.method
      ? `${iv.method}→${iv.method_used}`
      : iv.method;
    const parts = [
      `${pct}% interval `,
      el("strong", {}, `${fmt(iv.low)} to ${fmt(iv.high)}`),
      ` · ${iv.scheme}, ${methodLabel}, ${iv.n_resamples.toLocaleString()} resamples`,
    ];
    $("interval").replaceChildren(el("span", {}, ...parts));
  } else {
    $("interval").textContent = "No interval requested";
  }

  const facts = [];
  if (s.alpha_human_human !== null) facts.push(["Human pairwise", fmt(s.alpha_human_human)]);
  if (s.alignment_gap !== null) {
    const gap = iv?.alignment_gap;
    const range = gap && gap.low !== null && gap.high !== null
      ? ` (${fmtSigned(gap.low)} to ${fmtSigned(gap.high)})` : "";
    facts.push(["Alignment gap", el("span", {}, fmtSigned(s.alignment_gap), el("small", {}, range))]);
  }
  if (s.has_consensus) facts.push(["Consensus alpha", fmt(s.alpha_consensus)]);
  if (s.mean_shift !== null) facts.push(["Mean shift", fmtSigned(s.mean_shift)]);
  facts.push(["Units", s.n_units.toLocaleString()]);
  facts.push(["Humans / LLMs", `${s.n_humans} / ${s.n_llms}`]);
  $("facts").replaceChildren(...facts.map(([k, v]) =>
    el("div", {}, el("dt", {}, k), el("dd", {}, v instanceof Node ? v : String(v)))));

  renderReading(alignmentReading(r));
  renderPlot(alignmentPlot(r));
  renderMessages(r, null);

  $("tab-estimates").textContent = "Alignment";
  $("tab-units").textContent = "Human panel units";
  $("tab-coverage").textContent = "Coverage";
  $("tab-influence").textContent = "LLM–human pairs";
  $("tab-coincidence").textContent = "Confusion";

  $("hint-estimates").textContent = "Averaged 2-coder LLM–human alpha compared against the human pairwise baseline (alignment_gap = alpha_llm_human − alpha_human_human). Human and LLM ratings are never pooled.";
  $("hint-units").textContent = "Human panel units ranked by their share of human observed disagreement (share_of_disagreement). Adjudicate from the top.";
  $("hint-coverage").textContent = "Per coder across human, consensus, and LLM roles: how many units each rated, and how attempts ended.";
  $("hint-influence").textContent = "Per-pair 2-coder alpha between each LLM judge and each individual human coder, alongside human–human pairs.";
  $("hint-coincidence").textContent = "Status-aware confusion matrices: rows are observed reference ratings; columns are LLM outcomes, including abstentions and errors.";

  renderTable($("t-estimates"), r.estimates);
  if (r.consensus_estimates) {
    $("t-consensus-title").textContent = `Consensus alignment (reference: ${s.consensus_coder})`;
    renderTable($("t-consensus"), r.consensus_estimates);
    $("t-consensus-wrap").hidden = false;
  } else {
    $("t-consensus").replaceChildren();
    $("t-consensus-wrap").hidden = true;
  }

  renderTable($("t-units"), r.per_unit, "The coders agree on every unit they share: nothing to adjudicate.");
  renderTable($("t-coverage"), r.coverage);
  renderTable($("t-influence"), r.influence);
  if (r.human_pairs) {
    renderTable($("t-human-pairs"), r.human_pairs);
    $("t-human-pairs-wrap").hidden = false;
  } else {
    $("t-human-pairs").replaceChildren();
    $("t-human-pairs-wrap").hidden = true;
  }

  const matrices = (r.confusion || []).map((m) =>
    renderMatrix(m.title, m.rows, m.cols, m.matrix, 0));
  $("t-coincidence").replaceChildren(...matrices);
}

function renderAlphaResult(r) {
  const s = r.summary;
  $("alpha-title").textContent = "Krippendorff's alpha";
  $("alpha").textContent = s.alpha === null ? "undefined" : s.alpha.toFixed(3);
  $("alpha-sub").textContent = `· ${s.design} · ${s.measurement} · failed attempts as missing`;
  const iv = s.interval;
  if (iv) {
    const methodLabel = iv.method_used && iv.method_used !== iv.method
      ? `${iv.method}→${iv.method_used}`
      : iv.method;
    $("interval").replaceChildren(
      el("span", {}, `${Math.round(iv.confidence * 100)}% interval `,
        el("strong", {}, `${fmt(iv.low)} to ${fmt(iv.high)}`),
        ` · ${iv.scheme}, ${methodLabel}, ${iv.n_resamples.toLocaleString()} resamples`),
    );
  } else {
    $("interval").textContent = "No interval requested";
  }

  const facts = [
    ["Units", s.n_units.toLocaleString()], ["Coders", s.n_coders],
    ["Ratings", s.n_ratings.toLocaleString()],
    ["Coding density", fmt(s.coding_density, 2)], ["Observed agreement", fmt(s.observed_agreement)],
  ];
  $("facts").replaceChildren(...facts.map(([k, v]) =>
    el("div", {}, el("dt", {}, k), el("dd", {}, v instanceof Node ? v : String(v)))));

  renderReading(alphaReading(r));
  renderPlot(alphaPlot(r));
  renderMessages(r, s.undefined_reason);

  $("tab-estimates").textContent = "Estimates";
  $("tab-units").textContent = "Units to adjudicate";
  $("tab-coverage").textContent = "Coverage";
  $("tab-influence").textContent = "Coder influence";
  $("tab-coincidence").textContent = "Coincidences";

  $("hint-estimates").innerHTML = "One row per missing-data policy. <code>as_missing</code> treats failed attempts as missing, the classic treatment.";
  $("hint-units").innerHTML = "Units ranked by their share of the observed disagreement (<code>share_of_disagreement</code>). Adjudicate from the top.";
  $("hint-coverage").textContent = "Per coder: how many units they rated, and how their attempts ended.";
  $("hint-influence").textContent = "Leave-one-coder-out jackknife: alpha without each coder. A large positive influence means that coder agrees with the others most.";
  $("hint-coincidence").textContent = "Observed coincidences against those expected by chance. Alpha rises when the observed matrix is heavier on the diagonal than the expected one.";

  $("t-consensus").replaceChildren();
  $("t-consensus-wrap").hidden = true;
  $("t-human-pairs").replaceChildren();
  $("t-human-pairs-wrap").hidden = true;

  renderTable($("t-estimates"), r.estimates);
  renderTable($("t-units"), r.per_unit, "The coders agree on every unit they share: nothing to adjudicate.");
  renderTable($("t-coverage"), r.coverage);
  if (r.influence) renderTable($("t-influence"), r.influence);
  else $("t-influence").replaceChildren(el("p", { class: "hint" }, "The coder jackknife needs at least 3 coders."));
  const c = r.coincidence;
  $("t-coincidence").replaceChildren(
    renderMatrix("Observed", c.values, c.values, c.observed, 1),
    renderMatrix("Expected by chance", c.values, c.values, c.expected, 1));
}

function renderResult(r) {
  if (r.mode === "alignment") renderAlignmentResult(r);
  else renderAlphaResult(r);

  for (const [id, text, type] of [["dl-json", r.report_json, "application/json"],
    ["dl-md", r.report_md, "text/markdown"]]) {
    const link = $(id);
    if (link.href) URL.revokeObjectURL(link.href);
    link.href = URL.createObjectURL(new Blob([text], { type }));
  }
  $("code").textContent = r.python_code;
  $("empty").hidden = true;
  $("output").hidden = false;
}

// Each run says so next to the button, since a repeat with the same settings and
// seed gives the same numbers and would otherwise look like nothing happened.
let runCount = 0;
let lastRunText = "";

function reportRun(params, res) {
  const line = $("run-status");
  if (!res.ok) {
    line.className = "run-status failed";
    line.textContent = "Not computed: the message above the results says why.";
    $("error").scrollIntoView({ behavior: "smooth", block: "nearest" });
    return;
  }
  runCount += 1;
  const key = JSON.stringify(params);
  const time = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  const alpha = res.summary.alpha === null ? "undefined" : res.summary.alpha.toFixed(3);
  let text;
  if (res.mode === "alignment") {
    const gap = res.summary.alignment_gap === null ? "" : ` (gap ${fmtSigned(res.summary.alignment_gap)})`;
    text = `Run ${runCount} at ${time}: alignment ${alpha}${gap}.`;
  } else {
    text = `Run ${runCount} at ${time}: alpha ${alpha}.`;
  }
  if (lastRun === key) {
    text += " Same settings as the previous run, so the same result: the seed fixes the resamples.";
  }
  lastRun = key;
  line.className = "run-status";
  line.textContent = text;
  lastRunText = text;
  const hero = document.querySelector(".hero");
  hero.classList.remove("updated");
  void hero.offsetWidth; // restart the highlight
  hero.classList.add("updated");
  const box = hero.getBoundingClientRect();
  if (box.bottom < 0 || box.top > window.innerHeight) {
    hero.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function readParams() {
  return {
    file_name: tableName,
    unit: $("unit").value,
    rater: $("rater").value,
    value: $("value").value,
    status: $("status").value || null,
    model_id: $("model_id").value || null,
    condition_id: $("condition_id").value || null,
    design: $("design").value,
    consensus: $("consensus").value.trim() || null,
    measurement: $("measurement").value,
    values: splitValues($("values").value),
    abstain_as: $("abstain").value,
    inapplicable_as: $("inapplicable").value,
    scheme: $("scheme").value,
    method: $("method").value,
    n_resamples: Number($("resamples").value) || 1000,
    seed: Number($("seed").value) || 0,
  };
}

async function compute() {
  if (running) return;
  showError("");
  const button = $("run");
  const load = latestLoad;
  let computed = false;
  running = true;
  button.disabled = true;
  button.classList.add("working");
  button.textContent = "Computing…";
  setEngine("busy", "Computing…");
  try {
    const params = readParams();
    const res = await call("run", params);
    if (load !== latestLoad) return; // another table was picked meanwhile
    if (res.ok) renderResult(res);
    else showError(res.error);
    reportRun(params, res);
    computed = res.ok;
  } finally {
    running = false;
    button.disabled = false;
    button.classList.remove("working");
    syncControls();
    if (!engineError) setEngine("ready", "Python ready");
    if (computed) noteStale(); // a setting may have changed during the run
  }
}

// Says so when the controls no longer match the results on the page.
function noteStale() {
  if (running || lastRun === null || $("output").hidden) return;
  const stale = JSON.stringify(readParams()) !== lastRun;
  $("output").classList.toggle("stale", stale);
  $("run-status").className = "run-status";
  $("run-status").textContent = stale
    ? "Settings changed: the results are from the previous run. Compute again to update them."
    : lastRunText;
}

$("run").addEventListener("click", compute);
for (const id of ["mapping", "settings"]) {
  $(id).addEventListener("input", noteStale);
  $(id).addEventListener("change", noteStale);
}

$("copy-code").addEventListener("click", async () => {
  const button = $("copy-code");
  try {
    await navigator.clipboard.writeText($("code").textContent);
    button.textContent = "Copied";
  } catch {
    // An embedded page may be denied the clipboard: select the code instead.
    getSelection().selectAllChildren($("code"));
    button.textContent = "Selected: press Ctrl+C or ⌘C";
  }
  setTimeout(() => { button.textContent = "Copy code"; }, 2500);
});

// ------------------------------------------------------------------ tabs

const tabs = [...document.querySelectorAll('[role="tab"]')];

function selectTab(tab) {
  for (const t of tabs) {
    t.setAttribute("aria-selected", String(t === tab));
    t.tabIndex = t === tab ? 0 : -1;
    $(t.getAttribute("aria-controls")).hidden = t !== tab;
  }
}

tabs.forEach((tab, i) => {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", (e) => {
    const next = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
    if (next === undefined) return;
    e.preventDefault();
    const target = tabs[(next + tabs.length) % tabs.length];
    selectTab(target);
    target.focus();
  });
});

if (typeof window.ANALYSIS_SOURCE !== "string") {
  failEngine("The page did not load completely (analysis_source.js); reload the page.");
}
