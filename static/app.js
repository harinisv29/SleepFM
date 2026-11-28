const get = id => document.getElementById(id);
const file = get("file");
const browse = get("browse");
const demo = get("demo");
const dropzone = get("dropzone");
const analyze = get("analyze");
const status = get("status");
const analysis = get("analysis");
const retryConfig = get("retry-config");

let config;
let selected;
let busy = false;
let validated = false;

function setStatus(message, error = false) {
  status.textContent = message;
  status.dataset.error = String(error);
}

function updateControls() {
  file.disabled = browse.disabled = demo.disabled = !config || busy;
  analyze.disabled = busy || !validated || !config?.ready;
}

async function localFetch(path, options) {
  try {
    return await fetch(path, options);
  } catch {
    throw new Error("The local server could not be reached. Run launch.cmd, then try again.");
  }
}

async function request(action, selection) {
  const body = new FormData();
  if (selection.file) body.append("file", selection.file);
  else body.append("sample", selection.sample);
  const response = await localFetch("/api/" + action, {method: "POST", body});
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(typeof data?.detail === "string" ? data.detail
      : `The local app returned HTTP ${response.status}. Check the FastAPI terminal and try again.`);
  }
  if (!Array.isArray(data?.channels) || (action === "analyze" && !Number.isFinite(data.score))) {
    throw new Error("The local app returned an unexpected recording response. Restart it and try again.");
  }
  return data;
}

function showDetails(data) {
  const minutes = Math.floor(data.duration_seconds / 60);
  get("duration").textContent = `${Math.floor(minutes / 60)} h ${minutes % 60} min ${Math.floor(data.duration_seconds % 60)} s`;
  get("channel-count").textContent = `${data.channels.length} detected channels`;
  get("channels").replaceChildren(...data.channels.map(channel => {
    const item = document.createElement("li");
    item.textContent = `${channel.label} · ${channel.hz} Hz`;
    return item;
  }));
}

async function select(selection) {
  if (!config || busy) return;
  selected = selection;
  validated = false;
  busy = true;
  updateControls();
  analysis.dataset.view = "image";
  get("channels-detail").open = false;
  get("result").hidden = true;
  get("selection").hidden = !selection;
  get("source").textContent = selection?.sample
    ? selection.sample + ".rec" + (config.sample_in_training ? " · demonstration sample used in training" : "")
    : selection?.file?.name || "";

  try {
    if (!selection) {
      setStatus("Choose a recording to begin.");
      return;
    }
    setStatus("Validating recording…");
    await request("inspect", selection);
    validated = true;
    setStatus(config.ready ? "Recording is ready to analyze." : "Recording validated. Train a local model to analyze it.");
  } catch (error) {
    analysis.dataset.view = "error";
    setStatus(error.message, true);
  } finally {
    busy = false;
    updateControls();
  }
}

browse.addEventListener("click", () => {
  file.value = "";
  file.click();
});
file.addEventListener("change", () => {
  if (file.files[0]) select({file: file.files[0]});
});
demo.addEventListener("click", () => select({sample: config.sample}));

dropzone.addEventListener("dragover", event => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = browse.disabled ? "none" : "copy";
  dropzone.dataset.dragging = String(!browse.disabled);
});
dropzone.addEventListener("dragleave", event => {
  if (!dropzone.contains(event.relatedTarget)) delete dropzone.dataset.dragging;
});
dropzone.addEventListener("drop", event => {
  event.preventDefault();
  delete dropzone.dataset.dragging;
  if (browse.disabled) return;
  const files = event.dataTransfer.files;
  if (files.length > 1) {
    select(null);
    analysis.dataset.view = "error";
    setStatus("Choose one recording at a time.", true);
  } else if (files.length === 1) {
    select({file: files[0]});
  }
});

get("study").addEventListener("submit", async event => {
  event.preventDefault();
  if (analyze.disabled || busy || !selected) return;
  busy = true;
  updateControls();
  analysis.dataset.view = "working";
  get("result").hidden = true;
  get("waveform").hidden = false;
  setStatus("Analyzing recording…");
  try {
    const data = await request("analyze", selected);
    showDetails(data);
    get("group").textContent = data.group;
    get("score").textContent = `${(100 * data.score).toFixed(1)}%`;
    get("result-model").textContent = data.model;
    get("training").hidden = !data.sample_in_training;
    get("training").textContent = data.sample_in_training
      ? "This demonstration sample was included in the fitted model’s training data."
      : "";
    get("result").hidden = false;
    analysis.dataset.view = "result";
    setStatus("Analysis complete.");
  } catch (error) {
    analysis.dataset.view = "error";
    setStatus(error.message, true);
  } finally {
    get("waveform").hidden = true;
    busy = false;
    updateControls();
  }
});

async function initialize() {
  retryConfig.disabled = true;
  setStatus("Checking local model…");
  try {
    const response = await localFetch("/api/config", {cache: "no-store"});
    if (!response.ok) {
      throw new Error(`The local app returned HTTP ${response.status} while checking the model. Check the FastAPI terminal and retry.`);
    }
    const data = await response.json().catch(() => null);
    if (typeof data?.ready !== "boolean" || typeof data.model !== "string") {
      throw new Error("This server returned an unexpected configuration. Open the FastAPI app at http://127.0.0.1:8765 and retry.");
    }
    config = data;
    analysis.dataset.view = "image";
    retryConfig.hidden = true;
    demo.hidden = !config.sample;
    setStatus(config.ready ? "Choose a recording to begin." : "No trained model is installed. You can still validate a recording.");
    updateControls();
  } catch (error) {
    analysis.dataset.view = "error";
    setStatus(error.message, true);
    retryConfig.hidden = false;
  } finally {
    retryConfig.disabled = false;
  }
}
retryConfig.addEventListener("click", initialize);
initialize();

