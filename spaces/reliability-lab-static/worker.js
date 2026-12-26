// Runs Python (Pyodide) off the main thread, so the page stays responsive
// while the bootstrap resamples.

// A module worker: classic importScripts() of a cross-origin script is blocked in
// some embedded browsers, while import() works everywhere module workers do.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const LIBRARY = "reliability-lab==0.8.0";

const status = (text) => self.postMessage({ type: "status", text });

// The page sends analysis.py's source: a private Space answers the worker's own
// requests with 401, so the worker fetches nothing from the Space.
let receiveSource;
const source = new Promise((resolve) => { receiveSource = resolve; });

const ready = (async () => {
  status("Loading Python…");
  const pyodide = await loadPyodide();
  status("Loading numpy, pandas and scipy…");
  await pyodide.loadPackage(["numpy", "pandas", "scipy", "micropip"]);
  status(`Installing ${LIBRARY}…`);
  const micropip = pyodide.pyimport("micropip");
  await micropip.install(LIBRARY);
  pyodide.FS.writeFile("/home/pyodide/analysis.py", await source);
  const analysis = pyodide.pyimport("analysis");
  const version = pyodide.runPython("import reliability_lab; reliability_lab.__version__");
  self.postMessage({ type: "ready", version });
  return { pyodide, analysis };
})();

ready.catch((err) => self.postMessage({ type: "fatal", error: String(err) }));

self.onmessage = async ({ data }) => {
  const { id, cmd, payload } = data;
  if (cmd === "init") {
    receiveSource(payload.source);
    return;
  }
  try {
    const { pyodide, analysis } = await ready;
    let out;
    if (cmd === "inspect") {
      const path = `/tmp/upload_${id}${payload.ext}`;
      pyodide.FS.writeFile(path, new Uint8Array(payload.bytes));
      out = analysis.inspect_table(path);
      pyodide.FS.unlink(path);
    } else if (cmd === "values") {
      out = analysis.observed_values(payload.value, payload.status);
    } else if (cmd === "run") {
      out = analysis.run(JSON.stringify(payload));
    } else {
      throw new Error(`unknown command ${cmd}`);
    }
    self.postMessage({ type: "result", id, result: JSON.parse(out) });
  } catch (err) {
    self.postMessage({ type: "result", id, result: { ok: false, error: String(err) } });
  }
};
