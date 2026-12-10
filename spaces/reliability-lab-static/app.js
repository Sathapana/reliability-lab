"use strict";

const $ = (id) => document.getElementById(id);
const EXAMPLES = {
  krippendorff: { file: "examples/krippendorff_2011.csv", measurement: "ordinal" },
  sentiment: { file: "examples/sentiment_panel.csv", measurement: "nominal" },
};
const NUMERIC = /^-?\d+(\.\d+)?(e-?\d+)?$/i;

// ------------------------------------------------------------------ worker

const worker = new Worker("worker.js", { type: "module" });
const pending = new Map();
let nextId = 1;
let engineReady = false;

function call(cmd, payload) {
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

worker.onmessage = ({ data }) => {
  if (data.type === "status") setEngine("", data.text);
  else if (data.type === "ready") {
    engineReady = true;
    setEngine("ready", "Python ready");
    $("lib-version").textContent = data.version;
  } else if (data.type === "fatal") {
    setEngine("failed", "Python failed to load");
    showError(`Python could not start in this browser: ${data.error}`);
  } else if (data.type === "result") {
    pending.get(data.id)?.(data.result);
    pending.delete(data.id);
  }
};

worker.onerror = (event) => {
  event.preventDefault();
  setEngine("failed", "Python failed to load");
  showError("Python could not be downloaded (cdn.jsdelivr.net). Check your connection or "
    + "content blocker, then reload the page.");
};

// ------------------------------------------------------------------ helpers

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

function renderMatrix(title, values, matrix) {
  const max = Math.max(...matrix.flat(), 1e-9);
  const head = el("tr", {}, el("th", {}, ""), ...values.map((v) => el("th", { scope: "col" }, v)));
  const rows = matrix.map((row, i) => el("tr", {}, el("th", { scope: "row" }, values[i]),
    ...row.map((x) => {
      const share = x / max;
      const td = el("td", { class: "cell" }, x.toFixed(1));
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

// ------------------------------------------------------------------ loading

async function loadTable(name, bytes, measurement) {
  showError("");
  if (!engineReady) setEngine("busy", "Waiting for Python…");
  const ext = (name.match(/\.[^.]+$/) || [".csv"])[0].toLowerCase();
  const res = await call("inspect", { ext, bytes });
  if (!res.ok) {
    showError(res.error);
    return;
  }
  $("file-name").hidden = false;
  $("file-name").textContent = `${name} · ${res.n_rows.toLocaleString()} rows`;
  const g = res.guesses;
  fillSelect($("unit"), res.columns, g.unit);
  fillSelect($("rater"), res.columns, g.rater);
  fillSelect($("value"), res.columns, g.value);
  fillSelect($("status"), res.columns, g.status, true);
  $("values").value = res.values.join(", ");
  setAsOptions(res.values);
  $("measurement").value = measurement || guessMeasurement(res.values);
  $("mapping").disabled = false;
  $("settings").disabled = false;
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
    const ex = EXAMPLES[button.dataset.example];
    const bytes = await (await fetch(ex.file)).arrayBuffer();
    await loadTable(ex.file.split("/").pop(), bytes, ex.measurement);
  });
});

$("value").addEventListener("change", refreshValues);
$("status").addEventListener("change", refreshValues);

// ------------------------------------------------------------------ analysis

function renderResult(r) {
  const s = r.summary;
  $("alpha").textContent = s.alpha === null ? "undefined" : s.alpha.toFixed(3);
  $("alpha-sub").textContent = `· ${s.measurement} · failed attempts as missing`;
  const iv = s.interval;
  $("interval").replaceChildren(iv
    ? el("span", {}, `${Math.round(iv.confidence * 100)}% interval `,
      el("strong", {}, `${fmt(iv.low)} to ${fmt(iv.high)}`),
      ` · ${iv.scheme}, ${iv.method}, ${iv.n_resamples.toLocaleString()} resamples`)
    : "No interval requested");

  const facts = [
    ["Units", s.n_units.toLocaleString()], ["Coders", s.n_coders],
    ["Ratings", s.n_ratings.toLocaleString()],
    ["Coding density", fmt(s.coding_density, 2)], ["Observed agreement", fmt(s.observed_agreement)],
  ];
  $("facts").replaceChildren(...facts.map(([k, v]) =>
    el("div", {}, el("dt", {}, k), el("dd", {}, String(v)))));

  const messages = $("messages");
  messages.replaceChildren();
  if (s.undefined_reason) {
    messages.append(el("div", { class: "note warn" }, el("strong", {}, "Alpha is undefined: "),
      s.undefined_reason));
  }
  if (r.warnings.length) {
    messages.append(el("div", { class: "note warn" }, el("strong", {}, "Warnings"),
      el("ul", {}, ...r.warnings.map((w) => el("li", {}, el("code", {}, w.category), ` ${w.message}`)))));
  }
  if (r.notes.length) {
    messages.append(el("div", { class: "note info" },
      el("ul", {}, ...r.notes.map((n) => el("li", {}, n)))));
  }

  renderTable($("t-estimates"), r.estimates);
  renderTable($("t-units"), r.per_unit);
  renderTable($("t-coverage"), r.coverage);
  if (r.influence) renderTable($("t-influence"), r.influence);
  else $("t-influence").replaceChildren(el("p", { class: "hint" }, "The coder jackknife needs at least 3 coders."));
  const c = r.coincidence;
  $("t-coincidence").replaceChildren(
    renderMatrix("Observed", c.values, c.observed),
    renderMatrix("Expected by chance", c.values, c.expected));

  for (const [id, text, type] of [["dl-json", r.report_json, "application/json"],
    ["dl-md", r.report_md, "text/markdown"]]) {
    const link = $(id);
    if (link.href) URL.revokeObjectURL(link.href);
    link.href = URL.createObjectURL(new Blob([text], { type }));
  }
  $("empty").hidden = true;
  $("output").hidden = false;
}

$("run").addEventListener("click", async () => {
  showError("");
  const button = $("run");
  button.disabled = true;
  button.textContent = "Computing…";
  setEngine("busy", "Computing…");
  try {
    const res = await call("run", {
      unit: $("unit").value,
      rater: $("rater").value,
      value: $("value").value,
      status: $("status").value || null,
      measurement: $("measurement").value,
      values: splitValues($("values").value),
      abstain_as: $("abstain").value,
      inapplicable_as: $("inapplicable").value,
      scheme: $("scheme").value,
      n_resamples: Number($("resamples").value) || 1000,
      seed: Number($("seed").value) || 0,
    });
    if (res.ok) renderResult(res);
    else showError(res.error);
  } finally {
    button.disabled = false;
    button.textContent = "Compute alpha";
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
