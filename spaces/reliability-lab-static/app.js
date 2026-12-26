"use strict";

const $ = (id) => document.getElementById(id);
const EXAMPLES = {
  krippendorff: { name: "krippendorff_2011.csv", measurement: "ordinal" },
  sentiment: { name: "sentiment_panel.csv", measurement: "nominal" },
  human_llm_audit: { name: "human_llm_audit.csv", measurement: "ordinal" },
};
const NUMERIC = /^-?\d+(\.\d+)?(e-?\d+)?$/i;

// ------------------------------------------------------------------ worker

const worker = new Worker("worker.js?v=250a5dd5ae", { type: "module" });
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

function renderTable(target, frame) {
  target.replaceChildren();
  if (!frame) return;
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
      td.style.background = `rgba(var(--heat), ${(0.08 + 0.72 * share).toFixed(3)})`;
      if (share > 0.55) td.style.color = "var(--heat-text)";
      return td;
    })));
  return el("div", { class: "matrix" }, el("h4", {}, title),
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

  const btn = $("run");
  if (!btn.disabled) {
    btn.textContent = isAlignment ? "Compute alignment" : "Compute alpha";
  }
}

// ------------------------------------------------------------------ loading

async function loadTable(name, bytes, measurement) {
  showError("");
  setBusy(engineReady
    ? `Opening ${name}…`
    : `Opening ${name} as soon as Python has loaded (${$("engine-text").textContent})`);
  const ext = (name.match(/\.[^.]+$/) || [".csv"])[0].toLowerCase();
  const res = await call("inspect", { ext, bytes });
  if (!res.ok) {
    setBusy("");
    showError(res.error);
    return;
  }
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
  syncControls();
  $("output").hidden = true;
  $("empty").hidden = false;
  renderTable($("preview"), res.preview);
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
    await loadTable(ex.name, bytes, ex.measurement);
  });
});

$("value").addEventListener("change", refreshValues);
$("status").addEventListener("change", refreshValues);
$("design").addEventListener("change", syncControls);
$("scheme").addEventListener("change", syncControls);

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
    messages.append(el("div", { class: "note info" },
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
      `${pct}% CI `,
      el("strong", {}, `${fmt(iv.low)} to ${fmt(iv.high)}`),
    ];
    if (iv.alignment_gap && (iv.alignment_gap.low !== null || iv.alignment_gap.high !== null)) {
      parts.push(
        ` · gap ${fmtSigned(s.alignment_gap)} (${pct}% paired CI `,
        el("strong", {}, `${fmtSigned(iv.alignment_gap.low)} to ${fmtSigned(iv.alignment_gap.high)}`),
        ")",
      );
    }
    parts.push(` · ${iv.scheme}, ${methodLabel}, ${iv.n_resamples.toLocaleString()} resamples`);
    $("interval").replaceChildren(el("span", {}, ...parts));
  } else {
    $("interval").textContent = "No interval requested";
  }

  const facts = [];
  if (s.alpha_human_human !== null) facts.push(["Human pairwise", fmt(s.alpha_human_human)]);
  if (s.alignment_gap !== null) facts.push(["Alignment gap", fmtSigned(s.alignment_gap)]);
  if (s.has_consensus) facts.push(["Consensus alpha", fmt(s.alpha_consensus)]);
  if (s.mean_shift !== null) facts.push(["Mean shift", fmtSigned(s.mean_shift)]);
  facts.push(["Units", s.n_units.toLocaleString()]);
  facts.push(["Humans / LLMs", `${s.n_humans} / ${s.n_llms}`]);
  $("facts").replaceChildren(...facts.map(([k, v]) =>
    el("div", {}, el("dt", {}, k), el("dd", {}, String(v)))));

  renderMessages(r, null);

  $("tab-estimates").textContent = "Alignment";
  $("tab-units").textContent = "Human panel units";
  $("tab-coverage").textContent = "Coverage";
  $("tab-influence").textContent = "LLM–human pairs";
  $("tab-coincidence").textContent = "Confusion";

  $("hint-estimates").textContent = "Averaged 2-coder LLM–human alpha compared against the human pairwise baseline (alignment_gap = alpha_llm_human − alpha_human_human). Human and LLM ratings are never pooled.";
  $("hint-units").textContent = "Human panel units ranked by their share of human observed disagreement (d_o_contribution). Adjudicate from the top.";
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

  renderTable($("t-units"), r.per_unit);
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
    el("div", {}, el("dt", {}, k), el("dd", {}, String(v)))));

  renderMessages(r, s.undefined_reason);

  $("tab-estimates").textContent = "Estimates";
  $("tab-units").textContent = "Units to adjudicate";
  $("tab-coverage").textContent = "Coverage";
  $("tab-influence").textContent = "Coder influence";
  $("tab-coincidence").textContent = "Coincidences";

  $("hint-estimates").innerHTML = "One row per missing-data policy. <code>as_missing</code> treats failed attempts as missing, the classic treatment.";
  $("hint-units").innerHTML = "Units ranked by their share of the observed disagreement (<code>d_o_contribution</code>). Adjudicate from the top.";
  $("hint-coverage").textContent = "Per coder: how many units they rated, and how their attempts ended.";
  $("hint-influence").textContent = "Leave-one-coder-out jackknife: alpha without each coder. A large positive influence means that coder agrees with the others most.";
  $("hint-coincidence").textContent = "Observed coincidences against those expected by chance. Alpha rises when the observed matrix is heavier on the diagonal than the expected one.";

  $("t-consensus").replaceChildren();
  $("t-consensus-wrap").hidden = true;
  $("t-human-pairs").replaceChildren();
  $("t-human-pairs-wrap").hidden = true;

  renderTable($("t-estimates"), r.estimates);
  renderTable($("t-units"), r.per_unit);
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
  $("empty").hidden = true;
  $("output").hidden = false;
}

// Each run says so next to the button, since a repeat with the same settings and
// seed gives the same numbers and would otherwise look like nothing happened.
let runCount = 0;
let lastRun = null;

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
  const hero = document.querySelector(".hero");
  hero.classList.remove("updated");
  void hero.offsetWidth; // restart the highlight
  hero.classList.add("updated");
  const box = hero.getBoundingClientRect();
  if (box.bottom < 0 || box.top > window.innerHeight) {
    hero.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

$("run").addEventListener("click", async () => {
  showError("");
  const button = $("run");
  button.disabled = true;
  button.textContent = "Computing…";
  setEngine("busy", "Computing…");
  try {
    const params = {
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
    const res = await call("run", params);
    if (res.ok) renderResult(res);
    else showError(res.error);
    reportRun(params, res);
  } finally {
    button.disabled = false;
    syncControls();
    setEngine(engineReady ? "ready" : "", engineReady ? "Python ready" : "Loading…");
  }
});

// ------------------------------------------------------------------ tabs

document.querySelectorAll('[role="tab"]').forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll('[role="tab"]').forEach((t) =>
      t.setAttribute("aria-selected", String(t === tab)));
    document.querySelectorAll('[role="tabpanel"]').forEach((p) => {
      p.hidden = p.dataset.panel !== tab.dataset.tab;
    });
  });
});

if (typeof window.ANALYSIS_SOURCE !== "string") {
  failEngine("The page did not load completely (analysis_source.js); reload the page.");
}
