"use strict";

// pp-conv web page: conversions, the job list, model management and the saved defaults.
// No build step and no libraries: everything comes from the service's REST API.

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

const SONG_OPERATION = "audio-song";
const OPERATION_LABELS = {
  auto: "Automatic (pictures, PDF, audio, video)",
  chords: "Chords → ChordPro (.chp)",
  "chords-split": "Chords, one file per song (.zip)",
  score: "Sheet music → MusicXML (.mxl)",
  "audio-song": "Audio → lyrics and chords (.chp)",
};
const STAGE_LABELS = {
  queued: "waiting", starting: "starting", detect: "identifying the input", plan: "planning", "download-model": "downloading the model",
  "load-model": "loading the model", "prepare-image": "preparing the picture", prompt: "reading the picture",
  generate: "writing the answer", "process-result": "processing", "align-chords": "placing the chords",
  "find-score-excerpts": "looking for score excerpts", "place-score-excerpts": "placing score excerpts",
  "finalize-chords": "finalising chord text", "score-excerpts-start": "preparing a score excerpt",
  "decode-audio": "decoding audio", "recognize-audio-chords": "recognising chords",
  "read-audio-tags": "reading audio metadata", "detect-beats": "detecting tempo and beats",
  "prepare-vocals": "preparing the singing audio", "resample-vocals": "preparing the isolated vocal track",
  "prepare-vocal-clips": "preparing audio clips", "separate-vocals": "separating the singing",
  "import-audio-model": "copying the audio model", "download-audio-model": "downloading the audio model",
  "load-whisper": "loading Whisper", "recognize-singing": "Whisper is transcribing the full recording",
  "recognize-vocals": "Whisper is transcribing the isolated vocal track",
  "recognize-vocal-clips": "Whisper is transcribing the clips",
  "prepare-lyric-review": "preparing uncertain lyrics for review", "transfer-lyric-model": "transferring the Qwen model",
  "load-lyric-model": "waiting for Qwen", "review-lyrics": "reviewing uncertain lyrics with Qwen",
  "align-lyrics": "aligning lyrics and chords",
  "score-excerpts-audiveris-export": "exporting the excerpt to MusicXML",
  "score-excerpts-abc": "converting the excerpt to ABC", "score-excerpts-done": "score excerpt converted",
  "score-excerpts-failed": "score excerpt skipped",
  write: "writing the result", preparing: "preparing", "audiveris-start": "starting Audiveris",
  "audiveris-export": "exporting MusicXML", done: "", cancelled: "",
};
const ACTIVE = new Set(["queued", "running"]);

const state = {
  caps: null,
  status: null,
  revision: 0,
  models: null,
  modelsLoadedAt: 0,
  settings: null,
  devices: null,
  token: localStorage.getItem("ppconv-token") || "",
  tab: "jobs",
  expanded: new Set(),
  openModels: new Set(), // model ids whose quantizations are shown
  details: new Map(), // job id -> {revision, data}
  previews: new Map(), // job id -> text
  online: false,
};

// ------------------------------------------------------------------------------ helpers

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function fmtBytes(bytes) {
  // Binary units, as GPU memory and Windows count them (a 16 GB card has 16 × 1024³ bytes).
  if (bytes == null) return "";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = Number(bytes);
  let unit = 0;
  while (value >= 1000 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  return (unit === 0 ? value.toFixed(0) : value.toFixed(value < 10 ? 2 : 1)) + " " + units[unit];
}

function fmtDuration(seconds) {
  if (seconds == null || !isFinite(seconds)) return "";
  seconds = Math.max(0, Math.round(seconds));
  if (seconds < 60) return seconds + " s";
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return minutes + " min " + (seconds % 60 ? (seconds % 60) + " s" : "");
  return Math.floor(minutes / 60) + " h " + (minutes % 60) + " min";
}

function fmtTime(epoch) {
  if (!epoch) return "";
  const date = new Date(epoch * 1000);
  const today = new Date().toDateString() === date.toDateString();
  return today ? date.toLocaleTimeString() : date.toLocaleString();
}

function serverNow() {
  // The server's clock, corrected for the time since the last status answer.
  if (!state.status) return Date.now() / 1000;
  return state.status.time + (performance.now() - state.statusAt) / 1000;
}

function toast(message, kind = "info", ms = 5000) {
  const box = document.createElement("div");
  box.className = "toast " + kind;
  box.textContent = message;
  $("#toasts").appendChild(box);
  setTimeout(() => box.remove(), kind === "error" ? Math.max(ms, 9000) : ms);
}

function withToken(url) {
  if (!state.token) return url;
  return url + (url.includes("?") ? "&" : "?") + "token=" + encodeURIComponent(state.token);
}

class ApiError extends Error {
  constructor(message, status, data) {
    super(message);
    this.status = status;
    this.data = data;
  }
}

let askedForToken = false;
function askToken() {
  if (askedForToken) return;
  askedForToken = true;
  const token = window.prompt("This pp-conv service needs its access token (PPCONV_TOKEN):", "");
  if (token) {
    state.token = token.trim();
    localStorage.setItem("ppconv-token", state.token);
    location.reload();
  }
}

async function api(path, { method = "GET", json, body, text = false } = {}) {
  const headers = { "X-PP-Client": "web" };
  if (state.token) headers.Authorization = "Bearer " + state.token;
  let payload = body;
  if (json !== undefined) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(json);
  }
  const response = await fetch(path, { method, headers, body: payload });
  if (response.status === 401) {
    askToken();
    throw new ApiError("a token is required", 401);
  }
  const type = response.headers.get("Content-Type") || "";
  const data = !text && type.includes("json") ? await response.json() : await response.text();
  if (!response.ok) {
    const message = (data && data.error) || (typeof data === "string" && data) || response.statusText;
    throw new ApiError(message, response.status, data);
  }
  return data;
}

function guard(action) {
  return async (...args) => {
    try {
      await action(...args);
    } catch (error) {
      toast(error.message || String(error), "error");
    }
  };
}

// ------------------------------------------------------------------------------ option forms

function choiceLabel(option, value) {
  const found = (option.values || []).find((v) => v.value === value);
  return found ? found.label : String(value);
}

function describeDefault(option, value, caps) {
  if (option.id === "model" && value == null && caps && caps.defaultModel) {
    return "automatic (GPU: " + caps.defaultModel.gpu + ", CPU: " + caps.defaultModel.cpu + ")";
  }
  if (option.id === "quant" && value == null) return "the model's default";
  if (value == null || value === "") {
    if (option.id === "threads") return "automatic";
    if (option.id === "lang") return "hun+eng";
    if (option.id === "omr_lang") return "all installed";
    return "none";
  }
  if (option.type === "flag") return value ? "on" : "off";
  if (option.type === "choice") return choiceLabel(option, value);
  return String(value);
}

class OptionForm {
  // mode "job": empty fields take the service's saved defaults (shown as the "default").
  // mode "defaults": empty fields take the built-in defaults.
  constructor(container, mode) {
    this.container = container;
    this.mode = mode;
    this.options = [];
    this.defaults = {};
    this.advanced = false;
    this.sections = null;
  }

  render(options, defaults, values = {}, sections = null) {
    this.options = options;
    this.defaults = defaults;
    this.sections = sections;
    const keep = Object.assign({}, this.read(true), values);
    this.container.innerHTML = "";
    const groups = sections || [{ title: null, options }];
    for (const section of groups) {
      const wrap = document.createElement("div");
      wrap.className = "section";
      if (section.title) {
        const title = document.createElement("div");
        title.className = "section-title";
        title.textContent = section.title;
        wrap.appendChild(title);
      }
      const byGroup = new Map();
      for (const option of section.options) {
        if (!byGroup.has(option.group)) byGroup.set(option.group, []);
        byGroup.get(option.group).push(option);
      }
      for (const [group, list] of byGroup) {
        const box = document.createElement("div");
        box.className = "group";
        box.innerHTML = '<div class="group-title">' + esc(group) + '</div><div class="fields"></div>';
        for (const option of list) box.lastChild.appendChild(this.field(option));
        wrap.appendChild(box);
      }
      this.container.appendChild(wrap);
    }
    this.write(keep);
    this.refresh();
  }

  field(option) {
    const wrap = document.createElement("div");
    wrap.className = "opt" + (option.multiline ? " wide" : "");
    wrap.dataset.id = option.id;
    if (option.advanced) wrap.dataset.advanced = "1";
    const id = "opt-" + this.mode + "-" + option.id;
    const reload = this.mode === "job" && option.scope === "server" ? '<span class="badge-reload" title="A different value loads the model again">reload</span>' : "";
    const fallback = esc(describeDefault(option, this.defaults[option.id], state.caps));
    let control;
    if (option.type === "choice" || option.type === "flag") {
      const values = option.type === "flag" ? [{ value: "true", label: "On" }, { value: "false", label: "Off" }] : option.values || [];
      control =
        '<select id="' + id + '"><option value="">Default: ' + fallback + "</option>" +
        values
          .map((v) => {
            const installed = option.id === "model" ? (v.installed ? " ✓" : " (not installed)") : "";
            const extra = v.description ? " — " + v.description : "";
            return '<option value="' + esc(v.value) + '">' + esc(v.label + installed + extra) + "</option>";
          })
          .join("") +
        "</select>";
    } else if (option.multiline) {
      const placeholder = option.requestOnly ? "" : "Default: " + describeDefault(option, this.defaults[option.id], state.caps);
      control = '<textarea id="' + id + '" placeholder="' + esc(placeholder) + '"></textarea>';
    } else {
      const number = option.type === "integer" || option.type === "number";
      const attributes = number
        ? ' type="number"' + (option.min != null ? ' min="' + option.min + '"' : "") + (option.max != null ? ' max="' + option.max + '"' : "") + (option.type === "number" ? ' step="any"' : ' step="1"')
        : ' type="text"';
      control = '<input id="' + id + '"' + attributes + ' placeholder="' + fallback + '">';
    }
    wrap.innerHTML = '<label for="' + id + '">' + esc(option.label) + " " + reload + "</label>" + control + '<span class="desc">' + esc(option.description || "") + "</span>";
    const input = wrap.querySelector("select, input, textarea");
    input.addEventListener("input", () => this.refresh());
    input.addEventListener("change", () => this.refresh());
    return wrap;
  }

  input(id) {
    return this.container.querySelector('.opt[data-id="' + CSS.escape(id) + '"] select, .opt[data-id="' + CSS.escape(id) + '"] input, .opt[data-id="' + CSS.escape(id) + '"] textarea');
  }

  parse(option, raw) {
    if (raw === "" || raw == null) return null;
    if (option.type === "flag") return raw === "true";
    if (option.type === "integer") return Number.parseInt(raw, 10);
    if (option.type === "number") return Number(raw);
    return raw;
  }

  read(includeEmpty = false) {
    const values = {};
    for (const option of this.options) {
      const input = this.input(option.id);
      if (!input) continue;
      const value = this.parse(option, option.multiline ? input.value : input.value.trim());
      if (value !== null || includeEmpty) values[option.id] = value;
    }
    return values;
  }

  write(values) {
    for (const option of this.options) {
      const input = this.input(option.id);
      if (!input) continue;
      const value = values[option.id];
      input.value = value == null ? "" : option.type === "flag" ? String(Boolean(value)) : String(value);
      if (input.tagName === "SELECT" && input.value !== (value == null ? "" : String(value)) && option.type !== "flag") {
        input.value = ""; // a saved value that is no longer offered
      }
    }
    this.refresh();
  }

  current(id) {
    const option = this.options.find((o) => o.id === id);
    const input = this.input(id);
    const own = option && input ? this.parse(option, input.value) : null;
    return own != null ? own : this.defaults[id];
  }

  refresh() {
    const model = this.current("model");
    for (const option of this.options) {
      const wrap = this.container.querySelector('.opt[data-id="' + CSS.escape(option.id) + '"]');
      if (!wrap) continue;
      let visible = !option.advanced || this.advanced;
      if (option.when) {
        for (const [key, allowed] of Object.entries(option.when)) {
          const value = this.current(key);
          if (value != null && !allowed.includes(String(value))) visible = false;
        }
      }
      wrap.hidden = !visible;
      const input = this.input(option.id);
      wrap.classList.toggle("changed", input && input.value !== "");
      if (option.id === "quant" && input) {
        for (const element of input.options) {
          const entry = (option.values || []).find((v) => v.value === element.value);
          const fits = !entry || !entry.when || model == null || entry.when.model.includes(model);
          element.disabled = !fits;
          element.hidden = !fits;
        }
        if (input.selectedOptions[0] && input.selectedOptions[0].disabled) input.value = "";
      }
    }
  }

  setAdvanced(on) {
    this.advanced = on;
    this.refresh();
  }
}

const jobForm = new OptionForm($("#job-options"), "job");
const defaultsForm = new OptionForm($("#default-options"), "defaults");
const vocalDefaultsForm = new OptionForm($("#vocal-default-options"), "vocal-default");

function optionsFor(operation) {
  return (state.caps ? state.caps.options : []).filter((o) => o.operations.includes(operation));
}

function engineSections(options) {
  // "auto" applies to every switch; the concrete operations tell the engine apart.
  const concrete = (o) => o.operations.filter((op) => op !== "auto");
  const chord = options.filter((o) => concrete(o).every((op) => op.startsWith("chords")));
  const score = options.filter((o) => concrete(o).every((op) => op === "score"));
  const audio = options.filter((o) => concrete(o).every(audioOperation));
  const common = options.filter((o) => !chord.includes(o) && !score.includes(o) && !audio.includes(o));
  return [
    { title: "Song sheets (pic2chp: chords, chords-split)", options: chord },
    { title: "Sheet music (pic2mxl: score)", options: score },
    { title: "Audio", options: audio },
    { title: "All conversions", options: common },
  ];
}

function renderJobForm() {
  if (!state.caps) return;
  const operation = $("#operation").value;
  const options = optionsFor(operation);
  jobForm.render(options, state.caps.defaults, {}, operation === "auto" ? engineSections(options) : null);
}

function renderDefaultsForm(values) {
  if (!state.caps || !state.settings) return;
  const options = state.caps.options.filter((option) => !option.requestOnly);
  const builtin = Object.assign({}, state.settings.builtin);
  defaultsForm.render(options, builtin, values || state.settings.defaults, engineSections(options));
  defaultsForm.write(values || state.settings.defaults);
}

// ------------------------------------------------------------------------------ capabilities

async function loadCapabilities() {
  const initial = !state.caps;
  state.caps = await api("/api/capabilities");
  $("#version").textContent = "v" + state.caps.version;
  const select = $("#operation");
  const saved = localStorage.getItem("ppconv-operation");
  const chosen = select.value || (!audioOperation(saved) && saved) || state.caps.defaultOperation || "auto";
  select.innerHTML = state.caps.operations
    .map((op) => '<option value="' + esc(op.id) + '">' + esc(OPERATION_LABELS[op.id] || op.id) + "</option>")
    .join("");
  select.value = state.caps.operations.some((op) => op.id === chosen) ? chosen : state.caps.operations[0].id;
  if (initial) selectOperationForFiles();
  renderJobForm();
  if (state.settings) renderDefaultsForm(defaultsForm.read(true));
  updateConvertButton();
}

// ------------------------------------------------------------------------------ conversion form

let selectedFiles = [];
let suggestedAudioOperation = false;

function audioOperation(id) {
  return id === SONG_OPERATION;
}

function isAudioFile(file) {
  const name = file.name.toLowerCase();
  const operations = state.caps?.operations || [];
  const audio = operations.find((op) => op.id === SONG_OPERATION)?.input || [];
  if (/^(audio|video)\//i.test(file.type) || audio.some((suffix) => name.endsWith(suffix))) return true;
  const pictures = operations.find((op) => op.id === "auto")?.input || [];
  return !pictures.some((suffix) => name.endsWith(suffix)) &&
    !/^(?:image\/|application\/pdf$)/i.test(file.type);
}

function selectOperationForFiles() {
  if (!state.caps || !selectedFiles.length) return;
  const select = $("#operation");
  if (selectedFiles.every(isAudioFile)) {
    if (!audioOperation(select.value)) {
      select.value = SONG_OPERATION;
      suggestedAudioOperation = true;
      $("#job-options-box").open = true;
    }
  } else if (audioOperation(select.value)) {
    select.value = state.caps.defaultOperation || "auto";
    suggestedAudioOperation = false;
  }
}

function updateConvertButton() {
  const files = $("#drop-files");
  files.textContent = selectedFiles.length ? selectedFiles.map((f) => f.name + " (" + fmtBytes(f.size) + ")").join(", ") : "";
  $("#convert-button").disabled = !selectedFiles.length || !state.caps;
  $("#convert-button").textContent = selectedFiles.length > 1 ? "Convert " + selectedFiles.length : "Convert";
}

function chooseFiles(list) {
  selectedFiles = Array.from(list || []).filter((file) => file.size > 0);
  const operation = $("#operation").value;
  selectOperationForFiles();
  if ($("#operation").value !== operation) renderJobForm();
  updateConvertButton();
}

$("#files").addEventListener("change", (event) => chooseFiles(event.target.files));
const drop = $("#drop");
drop.addEventListener("dragover", (event) => {
  event.preventDefault();
  drop.classList.add("over");
});
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("over");
  chooseFiles(event.dataTransfer.files);
});
$("#operation").addEventListener("change", () => {
  suggestedAudioOperation = false;
  const operation = $("#operation").value;
  if (!audioOperation(operation)) localStorage.setItem("ppconv-operation", operation);
  renderJobForm();
  if (operation === SONG_OPERATION) $("#job-options-box").open = true;
});
$("#show-advanced-job").addEventListener("change", (event) => jobForm.setAdvanced(event.target.checked));

$("#convert-form").addEventListener(
  "submit",
  guard(async (event) => {
    event.preventDefault();
    const operation = $("#operation").value;
    const automatic = operation === "auto" || suggestedAudioOperation;
    const pictureOperation = audioOperation(operation) ? "auto" : operation;
    const options = jobForm.read();
    const button = $("#convert-button");
    button.disabled = true;
    try {
      for (const file of selectedFiles) {
        const fileOperation = automatic ? "auto" : (isAudioFile(file) ? SONG_OPERATION : pictureOperation);
        const fileOptions = Object.fromEntries(optionsFor(fileOperation)
          .filter(({ id }) => Object.hasOwn(options, id)).map(({ id }) => [id, options[id]]));
        const form = new FormData();
        form.append("operation", fileOperation);
        form.append("options", JSON.stringify(fileOptions));
        form.append("source", "web");
        form.append("file", file, file.name);
        await api("/api/jobs", { method: "POST", body: form });
      }
      toast(selectedFiles.length + " file(s) queued", "ok", 2500);
      selectedFiles = [];
      $("#files").value = "";
    } finally {
      updateConvertButton();
    }
  }),
);

// ------------------------------------------------------------------------------ jobs

function jobElement(job) {
  const element = document.createElement("div");
  element.className = "job";
  element.dataset.id = job.id;
  const pictureFormat = (job.name.split(".").pop() || "").toLowerCase();
  const showable = ["png", "jpg", "jpeg", "gif", "webp", "bmp"].includes(pictureFormat);
  element.innerHTML =
    '<div class="job-row">' +
    '<div class="thumb">' + (showable ? '<img alt="" loading="lazy" src="' + esc(withToken("/api/jobs/" + job.id + "/input")) + '">' : esc(pictureFormat.toUpperCase() || "?")) + "</div>" +
    '<div><div class="job-name"></div><div class="job-meta"><span class="chip op"></span><span class="src"></span></div></div>' +
    '<div><div><span class="state"></span> <span class="hint stage"></span></div><div class="progress" role="progressbar" aria-label="Conversion progress"><div></div></div><div class="last-log"></div><div class="error-text"></div></div>' +
    '<div class="when"></div>' +
    '<div class="job-actions">' +
    '<a class="button-link result" target="_blank">Result</a>' +
    '<button type="button" class="small" data-act="details">Details</button>' +
    '<button type="button" class="small" data-act="cancel">Cancel</button>' +
    '<button type="button" class="small danger" data-act="remove">Remove</button>' +
    "</div></div>" +
    '<div class="job-detail" hidden></div>';
  element.querySelector('[data-act="details"]').addEventListener("click", () => toggleDetails(job.id));
  element.querySelector('[data-act="cancel"]').addEventListener(
    "click",
    guard(() => api("/api/jobs/" + job.id + "/cancel", { method: "POST" })),
  );
  element.querySelector('[data-act="remove"]').addEventListener(
    "click",
    guard(async () => {
      await api("/api/jobs/" + job.id, { method: "DELETE" });
      state.expanded.delete(job.id);
    }),
  );
  return element;
}

function operationText(job) {
  if (job.operation !== "auto") return job.operation;
  if (!job.route) return job.state === "queued" || job.state === "running" ? "auto: looking…" : "auto";
  const kind = { score: "sheet music", "audio-song": "audio", "chords-auto": "song sheet" }[job.route] || job.route;
  const output = job.state === "done" ? " → " + job.resultName.split(".").pop() : "";
  return "auto: " + kind + output;
}

function updateJob(element, job) {
  element.className = "job " + job.state;
  $(".job-name", element).textContent = job.name;
  $(".job-name", element).title = job.name;
  $(".op", element).textContent = operationText(job);
  $(".op", element).title = job.detected && job.detected.reason ? job.detected.reason : "";
  $(".src", element).textContent = job.source + (job.client ? " · " + job.client : "");
  const stateText = { queued: "Waiting", running: "Running", done: "Done", failed: "Failed", cancelled: "Cancelled" }[job.state] || job.state;
  const stateEl = $(".state", element);
  stateEl.className = "state " + job.state;
  stateEl.textContent = stateText;
  let stage = STAGE_LABELS[job.stage] ??
    (job.stage.startsWith("score-excerpts-audiveris-") ? "recognising a score excerpt" : job.stage);
  const audio = audioOperation(job.route || job.operation);
  if (job.state === "queued" && job.position) stage = "#" + job.position + " in line";
  if (job.state === "running") {
    stage = [stage, job.stageDetail, job.percent + (audio ? "% overall" : "%")].filter(Boolean).join(" · ");
  }
  $(".stage", element).textContent = stage;
  const progress = $(".progress", element);
  const percent = job.state === "queued" ? 0 : job.percent;
  progress.classList.toggle("indeterminate", audio && job.state === "running" && !job.stageDetail);
  progress.setAttribute("aria-valuenow", percent);
  progress.setAttribute("aria-valuetext", stage || stateText);
  progress.firstElementChild.style.width = percent + "%";
  $(".last-log", element).textContent = job.state === "failed" ? "" : job.lastLog || "";
  $(".error-text", element).textContent = job.state === "failed" ? job.error : "";
  const result = $(".result", element);
  result.hidden = job.state !== "done";
  if (job.state === "done") {
    result.href = withToken("/api/jobs/" + job.id + "/result");
    result.setAttribute("download", job.resultName);
    result.title = job.resultName + " (" + fmtBytes(job.resultSize) + ")";
  }
  $('[data-act="cancel"]', element).hidden = !ACTIVE.has(job.state);
  $('[data-act="details"]', element).textContent = state.expanded.has(job.id) ? "Hide" : "Details";
  updateWhen(element, job);
}

const ETA_BASIS = {
  history: "Estimated from earlier jobs of this kind on this service and from the progress so far",
  progress: "Estimated from the progress so far (no earlier job of this kind yet)",
  queue: "Estimated from the jobs ahead in the queue and from earlier jobs of this kind",
};

// The service's estimate, counted down since the status arrived; "" when it gives none.
function etaText(job) {
  if (!job.eta || !ACTIVE.has(job.state)) return "";
  const passed = (performance.now() - state.statusAt) / 1000;
  const left = fmtDuration(Math.max(1, job.eta.seconds - passed)).trim();
  if (job.state === "queued" && job.eta.startsIn != null) {
    const starts = job.eta.startsIn - passed;
    return (starts >= 1 ? "starts in ~" + fmtDuration(starts).trim() + ", " : "") + "done in ~" + left;
  }
  return "~" + left + " left";
}

function updateWhen(element, job) {
  let text = fmtTime(job.created);
  if (job.started) {
    const end = job.finished || serverNow();
    text += "<br>" + (job.finished ? "took " : "for ") + fmtDuration(end - job.started);
  } else if (job.finished) {
    text += "<br>never started";
  }
  const eta = etaText(job);
  if (eta) text += '<br><span class="eta">' + esc(eta) + "</span>";
  const when = $(".when", element);
  when.innerHTML = text;
  when.title = eta ? ETA_BASIS[job.eta.basis] || "" : "";
}

function visibleJobs() {
  const filter = $("#job-filter").value;
  const jobs = state.status ? state.status.jobs : [];
  if (!filter) return jobs;
  if (filter === "active") return jobs.filter((job) => ACTIVE.has(job.state));
  return jobs.filter((job) => job.state === filter);
}

function renderJobs() {
  const container = $("#jobs");
  const jobs = visibleJobs();
  const existing = new Map($$(".job", container).map((element) => [element.dataset.id, element]));
  $(".empty", container)?.remove();
  for (const [id, element] of existing) if (!jobs.some((job) => job.id === id)) element.remove();
  let previous = null;
  for (const job of jobs) {
    let element = existing.get(job.id);
    if (!element) element = jobElement(job);
    updateJob(element, job);
    const anchor = previous ? previous.nextSibling : container.firstChild;
    if (element !== anchor) container.insertBefore(element, anchor);
    previous = element;
    if (state.expanded.has(job.id)) refreshDetails(job);
  }
  if (!jobs.length) {
    container.insertAdjacentHTML("beforeend", '<div class="empty">No jobs' + ($("#job-filter").value ? " with this filter" : " yet") + ".</div>");
  }
  const counts = state.status ? state.status.counts : {};
  const parts = ["queued", "running", "done", "failed", "cancelled"].filter((key) => counts[key]).map((key) => counts[key] + " " + key);
  $("#job-counts").textContent = parts.join(" · ");
  const active = (counts.queued || 0) + (counts.running || 0);
  $("#tab-jobs-count").textContent = active ? String(active) : "";
}

function toggleDetails(id) {
  if (state.expanded.has(id)) state.expanded.delete(id);
  else state.expanded.add(id);
  renderJobs();
  const element = $('.job[data-id="' + CSS.escape(id) + '"]');
  if (element) $(".job-detail", element).hidden = !state.expanded.has(id);
}

const detailRequests = new Set();
async function refreshDetails(job) {
  const element = $('.job[data-id="' + CSS.escape(job.id) + '"]');
  if (!element) return;
  const box = $(".job-detail", element);
  box.hidden = false;
  const known = state.details.get(job.id);
  if (known && known.revision === job.revision) return;
  if (detailRequests.has(job.id)) return;
  detailRequests.add(job.id);
  try {
    const data = await api("/api/jobs/" + job.id);
    state.details.set(job.id, { revision: data.revision, data });
    if (data.state === "done" && data.resultName.endsWith(".chp") && !state.previews.has(job.id)) {
      state.previews.set(job.id, await api("/api/jobs/" + job.id + "/result?inline=1", { text: true }));
    }
    renderDetails(box, data);
  } catch (error) {
    box.textContent = error.message;
  } finally {
    detailRequests.delete(job.id);
  }
}

function chips(values) {
  const entries = Object.entries(values || {}).filter(([, value]) => value !== null && value !== undefined && value !== "");
  if (!entries.length) return '<span class="hint">none</span>';
  return entries.map(([key, value]) => '<span class="chip">' + esc(key) + " = " + esc(typeof value === "string" && value.length > 40 ? value.slice(0, 40) + "…" : value) + "</span>").join(" ");
}

function renderDetails(box, job) {
  const log = job.log.map((entry) => new Date(entry.time * 1000).toLocaleTimeString() + "  " + entry.message).join("\n");
  const files = job.files.length
    ? '<div class="kv">' + job.files.map((file) => '<a class="chip" target="_blank" href="' + esc(withToken("/api/jobs/" + job.id + "/files/" + file.path.split("/").map(encodeURIComponent).join("/"))) + '">' + esc(file.path) + " (" + fmtBytes(file.size) + ")</a>").join(" ") + "</div>"
    : "";
  const preview = state.previews.get(job.id);
  box.innerHTML =
    (job.detected ? "<div><h4>Detected</h4><div>" + esc(job.detected.reason || job.detected.kind) + "</div></div>" : "") +
    "<div><h4>Requested switches</h4><div class=\"kv\">" + chips(job.requestOptions) + "</div></div>" +
    "<div><h4>Effective switches</h4><div class=\"kv\">" + chips(job.options) + "</div></div>" +
    (preview != null ? '<div><h4>Result</h4><pre class="preview"></pre></div>' : "") +
    (files ? "<div><h4>Intermediate files</h4>" + files + "</div>" : "") +
    '<div><h4>Log</h4><pre class="log"></pre></div>';
  if (preview != null) $(".preview", box).textContent = preview;
  $(".log", box).textContent = log;
}

$("#job-filter").addEventListener("change", renderJobs);
$("#clear-finished").addEventListener(
  "click",
  guard(async () => {
    const result = await api("/api/jobs?state=finished", { method: "DELETE" });
    toast(result.removed.length + " finished job(s) removed", "ok", 2500);
  }),
);

// ------------------------------------------------------------------------------ runtime pill and models

function renderRuntime() {
  const pill = $("#runtime-pill");
  const text = $(".text", pill);
  if (!state.online) {
    pill.className = "runtime offline";
    text.textContent = "service not reachable";
    return;
  }
  const llm = state.status.llm;
  pill.className = "runtime " + llm.state;
  const model = llm.spec ? llm.spec.model : "";
  const device = llm.spec ? (llm.spec.devices.length ? llm.spec.devices.join(", ") : "CPU") : "";
  text.textContent = {
    stopped: "no model loaded",
    loading: "loading " + model + " on " + device + "…",
    ready: model + " ready on " + device + (llm.busy ? " · working" : ""),
    failed: "model failed to load",
  }[llm.state] || llm.state;
  pill.title = llm.error || (llm.spec ? llm.spec.model + " · " + llm.spec.deviceLabel : "Vision model");
  const downloads = (state.status.downloads || []).filter((task) => ACTIVE.has(task.state)).length;
  $("#tab-models-count").textContent = downloads ? String(downloads) : "";
}

function renderLlmFacts() {
  if (!state.status) return;
  const llm = state.status.llm;
  const spec = llm.spec;
  const rows = [["State", llm.state + (llm.busy ? " (a job is using it)" : "")]];
  if (spec) {
    rows.push(["Model", spec.model], ["Device", spec.deviceLabel || "CPU"], ["Context", spec.ctx + " tokens"]);
    if (spec.threads) rows.push(["CPU threads", spec.threads]);
    if (spec.extraArgs.length) rows.push(["Server arguments", spec.extraArgs.join(" ")]);
  }
  if (llm.startedAt) rows.push(["Started", fmtTime(llm.startedAt)]);
  if (llm.loadSeconds != null) rows.push(["Load time", llm.loadSeconds + " s"]);
  if (llm.lastUsed && llm.state === "ready") rows.push(["Last used", fmtTime(llm.lastUsed)]);
  if (llm.unloadAt) rows.push(["Unloads", "in " + fmtDuration(llm.unloadAt - serverNow()) + " if idle"]);
  else if (llm.state === "ready" && !llm.idleMinutes) rows.push(["Unloads", "never (Settings → Service)"]);
  if (llm.pid) rows.push(["Process", "llama-server, pid " + llm.pid]);
  $("#llm-facts").innerHTML = rows.map(([key, value]) => "<dt>" + esc(key) + "</dt><dd>" + esc(value) + "</dd>").join("") + (llm.error ? '<dt>Error</dt><dd><pre class="log">' + esc(llm.error) + "</pre></dd>" : "");
  $("#llm-unload").disabled = llm.state === "stopped" || llm.busy;
}

function renderDevices() {
  const data = state.devices || (state.status && state.status.devices);
  if (!data) return;
  const rows = [];
  rows.push(["llama-server", data.server || "not found"]);
  rows.push(["GPU backends", data.backends == null ? "?" : data.backends.length ? data.backends.join(", ") : "none (CPU only)"]);
  if (data.devices == null) rows.push(["Devices", "detecting…"]);
  else if (!data.devices.length) rows.push(["Devices", "no GPU visible: the CPU is used"]);
  else data.devices.forEach((d) => rows.push([d.name, d.description + " · " + d.total_mib + " MiB, " + d.free_mib + " MiB free"]));
  const machine = state.models && state.models.machine;
  if (machine && machine.ram) rows.push(["System memory", fmtBytes(machine.ram) + (machine.ramAvailable != null ? ", " + fmtBytes(machine.ramAvailable) + " free" : "")]);
  if (machine) rows.push(["CPU threads", String(machine.cpus)]);
  if (data.probedAt) rows.push(["Detected", fmtTime(data.probedAt)]);
  if (state.devices && state.devices.omr) {
    const omr = state.devices.omr;
    rows.push(["Audiveris", omr.audiveris ? omr.audiveris + " (" + omr.root + ")" : "not found: " + omr.error]);
    if (omr.audiveris) rows.push(["OCR languages", (omr.languages || []).join(", ") || "none"]);
  }
  $("#device-facts").innerHTML = rows.map(([key, value]) => "<dt>" + esc(key) + "</dt><dd>" + esc(value) + "</dd>").join("");
}

async function loadModels() {
  state.models = await api("/api/models");
  state.modelsLoadedAt = performance.now();
  renderModels();
}

const FIT_LABELS = {
  gpu: ["in GPU", "Fits in the GPU memory: fast"],
  mixed: ["GPU + RAM", "Does not fit in the GPU: partly runs on the CPU, much slower"],
  cpu: ["CPU", "No GPU: runs on the CPU from system memory (slow)"],
  no: ["too large", "Needs more memory than this machine has"],
  unknown: ["?", "The memory of this machine is not known"],
};

function fitBadge(quant) {
  if (!quant.fit) return "";
  const [text, title] = FIT_LABELS[quant.fit] || [quant.fit, ""];
  return '<span class="fit ' + esc(quant.fit) + '" title="' + esc(title + " (needs about " + fmtBytes(quant.need) + ")") + '">' + esc(text) + "</span>";
}

function quantState(quant) {
  // {text, cls, progress, action}: what the quantization is and what its main button does.
  const task = quant.task;
  if (task && ACTIVE.has(task.state)) {
    const verb = task.source === "local" ? "copying" : task.state === "queued" ? "waiting" : "downloading";
    const speed = task.speed ? " · " + fmtBytes(task.speed) + "/s" : "";
    return { text: verb + " " + task.percent.toFixed(0) + "%" + speed, cls: "run", progress: task.percent };
  }
  if (quant.installed) return { text: "installed", cls: "ok" };
  const failed = task && task.state === "failed" ? "failed: " + task.error + " · " : "";
  if (quant.local && quant.copyBytes) return { text: failed + "in the import folder", cls: failed ? "bad" : "local", action: "Copy", title: "Copy " + fmtBytes(quant.copyBytes) + " from the import folder (no download)" };
  const copied = quant.copyBytes ? " (" + fmtBytes(quant.copyBytes) + " is copied from the import folder)" : "";
  if (quant.partial) return { text: failed + "partly downloaded (" + fmtBytes(quant.partial) + ")", cls: failed ? "bad" : "", action: "Resume", title: "Download the remaining " + fmtBytes(quant.downloadBytes) + copied };
  return { text: failed + "not installed", cls: failed ? "bad" : "muted", action: "Download", title: "Download " + fmtBytes(quant.downloadBytes) + " from Hugging Face" + copied };
}

function effectiveDefault(data) {
  // The model and quantization a job uses when it sets none (saved default, else the catalogue's).
  const device = data.machine && data.machine.vram ? "gpu" : "cpu";
  const choice = data.defaultChoice || {};
  const model = choice.model || (data.defaults || {})[device];
  const preset = data.models.find((m) => m.id === model);
  const quant = choice.quant || (preset && preset.defaultQuant ? preset.defaultQuant[device] : null);
  return { model, quant };
}

function quantButtons(model, quant, isDefault, kind = "vision") {
  const status = quantState(quant);
  const buttons = [];
  const data = 'data-model="' + esc(model.id) + '" data-quant="' + esc(quant.quant) + '" data-kind="' + kind + '"';
  if (quant.task && ACTIVE.has(quant.task.state)) buttons.push('<button type="button" class="small" data-act="cancel-download" data-task="' + esc(quant.task.id) + '">Cancel</button>');
  else if (status.action) buttons.push('<button type="button" class="small primary" data-act="download" ' + data + ' title="' + esc(status.title) + '">' + esc(status.action) + "</button>");
  if (!isDefault) buttons.push('<button type="button" class="small" data-act="default" ' + data + ' title="Use this model when a job sets none">' + (kind === "whisper" ? "Set as default" : "Default") + "</button>");
  const active = quant.task && ACTIVE.has(quant.task.state);
  if (!active && (quant.installed || quant.partial)) buttons.push('<button type="button" class="small danger" data-act="delete" ' + data + ">Delete</button>");
  return buttons.join("");
}

function modelChips(model, loaded, chosen) {
  const chips = [];
  for (const quant of model.quants) {
    const status = quantState(quant);
    const isLoaded = loaded && quant.installed && loaded.endsWith("/" + quant.files[0].name);
    const isDefault = chosen.model === model.id && chosen.quant === quant.quant;
    if (status.cls === "run") chips.push('<span class="qchip run" title="' + esc(status.text) + '">' + esc(quant.quant) + " " + quant.task.percent.toFixed(0) + '%<i style="width:' + quant.task.percent + '%"></i></span>');
    else if (quant.installed) chips.push('<span class="qchip ok" title="installed' + (isLoaded ? ", loaded" : "") + (isDefault ? ", default" : "") + '">' + (isLoaded ? '<b class="dot"></b>' : "") + esc(quant.quant) + (isDefault ? " ★" : "") + "</span>");
    else if (status.cls === "local") chips.push('<span class="qchip local" title="' + esc(status.title) + '">' + esc(quant.quant) + " · import</span>");
    else if (quant.partial) chips.push('<span class="qchip" title="' + esc(status.text) + '">' + esc(quant.quant) + " · partial</span>");
  }
  return chips.join("");
}

function renderMachine(data) {
  const box = $("#machine");
  const machine = data.machine;
  if (!machine) {
    box.innerHTML = "";
    return;
  }
  const parts = [];
  if (machine.gpus.length) parts.push(machine.gpus.map((g) => esc(g.description) + " (" + esc(g.name) + ")").join(", ") + ": <b>" + esc(fmtBytes(machine.vram)) + " VRAM</b>" + (machine.vramFree != null ? ", " + esc(fmtBytes(machine.vramFree)) + " free" : ""));
  else parts.push(machine.detecting ? "looking for GPUs…" : machine.device === "cpu" ? "GPU off (device: CPU)" : "no GPU: the CPU is used");
  if (machine.ram) parts.push("<b>" + esc(fmtBytes(machine.ram)) + " RAM</b>" + (machine.ramAvailable != null ? ", " + esc(fmtBytes(machine.ramAvailable)) + " free" : ""));
  parts.push(esc(machine.cpus) + " CPU threads");
  const rec = data.recommended;
  let advice = '<span class="hint">No catalogue model fits this machine.</span>';
  if (rec) {
    const model = data.models.find((m) => m.id === rec.model);
    const quant = model && model.quants.find((q) => q.quant === rec.quant);
    const chosen = effectiveDefault(data);
    const isDefault = chosen.model === rec.model && chosen.quant === rec.quant;
    const where = { gpu: "fits in the GPU", cpu: "runs on the CPU (slow)", mixed: "partly on the CPU (slow)", unknown: "memory unknown" }[rec.fit] || rec.fit;
    const state = quant ? quantState(quant) : { text: "" };
    advice =
      '<span class="star">★</span> Recommended here: <b>' + esc(rec.label) + " · " + esc(rec.quant) + "</b> " +
      '<span class="hint">(' + esc(fmtBytes(quant ? quant.size : 0)) + ", needs ≈" + esc(fmtBytes(rec.need)) + ", " + esc(where) + ")</span> " +
      '<span class="state-text ' + esc(state.cls || "") + '">' + esc(state.text) + "</span>" +
      '<span class="buttons">' +
      (quant && state.action ? '<button type="button" class="small primary" data-act="download" data-model="' + esc(rec.model) + '" data-quant="' + esc(rec.quant) + '" title="' + esc(state.title) + '">' + esc(state.action) + "</button>" : "") +
      (isDefault ? '<span class="chip">the default</span>' : '<button type="button" class="small" data-act="default" data-model="' + esc(rec.model) + '" data-quant="' + esc(rec.quant) + '">Make it the default</button>') +
      "</span>";
  }
  box.innerHTML = '<div class="machine-line">' + parts.join(" · ") + '</div><div class="advice">' + advice + "</div>";
}

function audioModelTable(models, kind, defaultModel) {
  if (!models.length) return "";
  return '<table class="quants"><thead><tr><th>Model</th><th class="num">Size</th><th>State</th><th></th></tr></thead><tbody>' +
    models.map((model) => {
      const status = quantState(model);
      const isDefault = defaultModel === model.id;
      return '<tr class="' + (model.installed ? "installed" : "") + '">' +
        '<td class="q">' + esc(model.label) + (isDefault ? ' <span class="chip">default</span>' : "") + "</td>" +
        '<td class="num">' + esc(fmtBytes(model.size)) + '</td><td class="st ' + esc(status.cls || "") + '">' +
        esc(status.text) + (status.progress == null ? "" : '<div class="progress"><div style="width:' + status.progress + '%"></div></div>') + "</td>" +
        '<td class="acts">' + quantButtons(model, model, isDefault || kind === "vocals", kind) + "</td></tr>";
    }).join("") + "</tbody></table>";
}

function renderModels() {
  const data = state.models;
  if (!data) return;
  const whisper = data.whisper || [];
  $("#whisper-card").hidden = !whisper.length;
  $("#whisper-models").innerHTML = audioModelTable(whisper, "whisper", data.defaultWhisper);
  $("#vocal-card").hidden = !data.vocalSeparator;
  $("#vocal-model").innerHTML = audioModelTable(data.vocalSeparator ? [data.vocalSeparator] : [], "vocals");
  if (data.disk) {
    const used = (data.disk.used / data.disk.total) * 100;
    $("#models-disk").innerHTML = '<span class="disk">' + esc(fmtBytes(data.disk.free)) + " free of " + esc(fmtBytes(data.disk.total)) + '<span class="bar"><div style="width:' + used.toFixed(1) + '%"></div></span></span> · ' + esc(data.dir);
  }
  renderMachine(data);
  const loaded = state.status && state.status.llm.spec ? state.status.llm.spec.file : "";
  const chosen = effectiveDefault(data);
  const rec = data.recommended || {};
  $("#models").innerHTML = data.models
    .map((model) => {
      const tags = [];
      if (rec.model === model.id) tags.push('<span class="tag rec" title="Recommended for this machine">★ ' + esc(rec.quant) + "</span>");
      if (chosen.model === model.id) tags.push('<span class="tag" title="Used when a job sets no model">default</span>');
      if (model.kind === "ocr") tags.push('<span class="tag" title="Fixed OCR prompt: printed text only">OCR</span>');
      if (model.custom) tags.push('<span class="tag custom">added</span>');
      const chips = modelChips(model, loaded, chosen);
      const rows = model.quants
        .map((quant) => {
          const status = quantState(quant);
          const isLoaded = loaded && quant.installed && loaded.endsWith("/" + quant.files[0].name);
          const isDefault = chosen.model === model.id && chosen.quant === quant.quant;
          const isRec = rec.model === model.id && rec.quant === quant.quant;
          return (
            '<tr class="' + (quant.installed ? "installed" : "") + '">' +
            '<td class="q">' + esc(quant.quant) + (isRec ? ' <span class="star" title="Recommended">★</span>' : "") + (quant.added ? ' <span class="hint" title="Added from Hugging Face">+</span>' : "") + "</td>" +
            '<td class="num">' + esc(fmtBytes(quant.size)) + "</td>" +
            "<td>" + fitBadge(quant) + "</td>" +
            '<td class="st ' + esc(status.cls || "") + '">' + esc(status.text) + (isLoaded ? ' <span class="chip">loaded</span>' : "") + (isDefault ? ' <span class="chip">default</span>' : "") +
            (status.progress != null ? '<div class="progress"><div style="width:' + status.progress + '%"></div></div>' : "") + "</td>" +
            '<td class="acts">' + quantButtons(model, quant, isDefault) + "</td></tr>"
          );
        })
        .join("");
      const meta = [
        '<a href="https://huggingface.co/' + esc(model.hf) + (model.revision ? "/tree/" + esc(model.revision) : "") + '" target="_blank" rel="noopener">' + esc(model.hf) + "</a>",
      ];
      if (model.revision) meta.push("commit " + esc(model.revision.slice(0, 10)));
      if (model.license) meta.push(esc(model.license));
      if (model.defaultQuant) meta.push("default quantization: GPU " + esc(model.defaultQuant.gpu) + ", CPU " + esc(model.defaultQuant.cpu));
      const added = model.quants.some((q) => q.added);
      const actions = [];
      if (!model.custom) actions.push('<button type="button" class="small" data-act="more" data-repo="' + esc(model.hf) + '" title="Pin every other quantization of this repository (asks Hugging Face)">' + (added ? "Look for new quantizations" : "All quantizations…") + "</button>");
      if (model.custom) actions.push('<button type="button" class="small" data-act="more" data-repo="' + esc(model.hf) + '" title="Pin the newest commit of the repository again">Update from Hugging Face</button>');
      if (model.custom || added) actions.push('<button type="button" class="small danger" data-act="remove" data-model="' + esc(model.id) + '">' + (model.custom ? "Remove model" : "Remove added quantizations") + "</button>");
      return (
        '<details class="model" data-id="' + esc(model.id) + '"' + (state.openModels.has(model.id) ? " open" : "") + ">" +
        '<summary><span class="label">' + esc(model.label) + '</span><span class="desc">' + esc(model.description) + "</span>" +
        '<span class="chips">' + (chips || '<span class="hint">not installed</span>') + "</span>" +
        '<span class="tags">' + tags.join("") + "</span></summary>" +
        '<div class="model-body"><div class="meta hint">' + meta.join(" · ") + "</div>" +
        '<table class="quants"><thead><tr><th>Quantization</th><th class="num">Files</th><th>Here</th><th>State</th><th></th></tr></thead><tbody>' + rows + "</tbody></table>" +
        '<div class="model-actions">' + actions.join("") + "</div></div></details>"
      );
    })
    .join("");
  const other = data.other || [];
  $("#other-card").hidden = !other.length;
  $("#other-files").innerHTML = other.length
    ? '<table class="files">' + other.map((entry) => "<tr><td>" + esc(entry.path) + (entry.kind === "folder" ? "/" : "") + '</td><td class="num">' + esc(fmtBytes(entry.size)) + '</td><td class="num">' + esc(fmtTime(entry.modified)) + '</td><td class="num"><button type="button" class="small danger" data-act="delete-other" data-path="' + esc(entry.path) + '">Delete</button></td></tr>').join("") + "</table>"
    : "";
  const imports = data.importDirs && data.importDirs.length ? " Files found in the import folder (" + data.importDirs.join(", ") + ") are copied instead of downloaded." : " Mount an existing model cache at /import to copy models instead of downloading them.";
  $("#models-note").textContent = "The image contains no model. Models are downloaded on demand into the data volume and verified against the pinned SHA-256." + imports + " The memory needs are estimates. Score conversion (Audiveris) needs no model.";
  renderDevices();
}

async function modelAction(event) {
  const button = event.target.closest("button[data-act]");
  if (!button) return;
  const { act, model, quant, task, repo, kind } = button.dataset;
  const whisper = kind === "whisper";
  const vocals = kind === "vocals";
  const audioPath = vocals ? "/api/vocal-separation/model" : whisper ? "/api/whisper/models/" + encodeURIComponent(model) : "";
  let label = model + " " + quant;
  if (whisper) label = "Whisper " + (state.models.whisper.find((entry) => entry.id === model)?.label || model);
  if (vocals) label = state.models.vocalSeparator.label;
  button.disabled = true;
  try {
    if (act === "download") {
      if (audioPath) await api(audioPath, { method: "POST" });
      else await api("/api/models/download", { method: "POST", json: { model, quant } });
    }
    if (act === "cancel-download") await api("/api/models/downloads/" + task + "/cancel", { method: "POST" });
    if (act === "default") {
      const defaults = whisper ? { audio_whisper_model: model } : { model, quant };
      state.settings = await api("/api/settings", { method: "PUT", json: { defaults } });
      toast(label + " is the default now", "ok", 2500);
      renderDefaultsForm();
      await loadCapabilities();
    }
    if (act === "delete") {
      if (!window.confirm("Delete " + label + " from the model folder?")) return;
      const path = audioPath || "/api/models/" + encodeURIComponent(model) + "/" + encodeURIComponent(quant);
      await api(path, { method: "DELETE" });
      toast(label + " deleted", "ok", 2500);
    }
    if (act === "more") {
      const result = await api("/api/models/add", { method: "POST", json: { repo } });
      state.openModels.add(result.id);
      toast(result.added.length ? result.added.length + " quantization(s) available: " + result.added.join(", ") : "No other quantization in the repository", "ok", 5000);
    }
    if (act === "remove") {
      const entry = state.models.models.find((m) => m.id === model);
      const what = entry && entry.custom ? "Remove " + entry.label + " and delete its files?" : "Remove the added quantizations of " + model + " and delete their files?";
      if (!window.confirm(what)) return;
      await api("/api/models/" + encodeURIComponent(model), { method: "DELETE" });
      toast("removed", "ok", 2500);
    }
    await loadModels();
  } finally {
    button.disabled = false;
  }
}

$("#models").addEventListener("click", guard(modelAction));
$("#whisper-models").addEventListener("click", guard(modelAction));
$("#vocal-model").addEventListener("click", guard(modelAction));
$("#machine").addEventListener("click", guard(modelAction));
$("#models").addEventListener(
  "toggle",
  (event) => {
    const element = event.target;
    if (!element.matches || !element.matches("details.model")) return;
    if (element.open) state.openModels.add(element.dataset.id);
    else state.openModels.delete(element.dataset.id);
  },
  true,
);

// ------------------------------------------------------------------------------ adding a model

function renderLookup(found) {
  const box = $("#add-result");
  if (!found) {
    box.innerHTML = "";
    return;
  }
  const rows = found.quants
    .map((q) => '<tr><td class="q">' + esc(q.quant) + (q.known ? ' <span class="hint">(listed)</span>' : "") + '</td><td class="num">' + esc(fmtBytes(q.size)) + "</td><td>" + fitBadge(q) + '</td><td class="hint">' + esc(q.name) + "</td></tr>")
    .join("");
  const head = '<div class="hint">' + esc(found.repo) + " · commit " + esc(found.revision.slice(0, 10)) + " · " + found.quants.length + " quantization(s)" + (found.projectors.length ? " · projector " + esc(found.projectors[0].name) : "") + "</div>";
  if (found.problem) {
    box.innerHTML = head + '<p class="bad">Cannot be used: ' + esc(found.problem) + ".</p>";
    return;
  }
  let form;
  if (found.builtin) {
    const fresh = found.quants.filter((q) => !q.known).length;
    form = '<p>This repository is the built-in model <b>' + esc(found.builtin) + "</b>. " + (fresh ? "Adding it pins its " + fresh + " other quantization(s) at the same commit." : "Every quantization is listed already.") + "</p>" +
      (fresh ? '<div class="actions"><button type="button" class="primary" id="add-confirm">Add the quantizations</button></div>' : "");
  } else {
    const projectors = found.projectors.map((p) => '<option value="' + esc(p.name) + '">' + esc(p.name + " (" + fmtBytes(p.size) + ")") + "</option>").join("");
    form =
      '<div class="option-form"><div class="fields">' +
      '<div class="opt"><label for="add-label">Name</label><input type="text" id="add-label" value="' + esc(found.label) + '"><span class="desc">Shown in the model lists</span></div>' +
      '<div class="opt"><label for="add-description">Description</label><input type="text" id="add-description" placeholder="Added from Hugging Face"><span class="desc">A few words</span></div>' +
      '<div class="opt"><label for="add-mmproj">Projector</label><select id="add-mmproj">' + projectors + '</select><span class="desc">Reads the picture for the model</span></div>' +
      '<div class="opt"><label for="add-args">Server arguments</label><input type="text" id="add-args" placeholder="e.g. --reasoning-budget 0"><span class="desc">Extra llama-server arguments for this model</span></div>' +
      "</div></div>" +
      '<div class="actions"><button type="button" class="primary" id="add-confirm">' + (found.custom ? "Update the model" : "Add to the list") + '</button><span class="hint">Nothing is downloaded yet: choose a quantization in the list afterwards.</span></div>';
  }
  box.innerHTML = head + '<table class="quants compact"><tbody>' + rows + "</tbody></table>" + form;
  const confirm = $("#add-confirm", box);
  if (confirm) {
    confirm.addEventListener(
      "click",
      guard(async () => {
        confirm.disabled = true;
        try {
          const body = { repo: found.repo };
          if (!found.builtin) {
            body.label = $("#add-label").value;
            body.description = $("#add-description").value;
            body.mmproj = $("#add-mmproj").value;
            body.args = $("#add-args").value;
          }
          const result = await api("/api/models/add", { method: "POST", json: body });
          state.openModels.add(result.id);
          toast((found.builtin ? result.added.length + " quantization(s) added to " : "Added: ") + result.id, "ok", 3000);
          renderLookup(null);
          $("#add-repo").value = "";
          await loadModels();
          await loadCapabilities();
        } finally {
          confirm.disabled = false;
        }
      }),
    );
  }
}

$("#add-model-form").addEventListener(
  "submit",
  guard(async (event) => {
    event.preventDefault();
    const repo = $("#add-repo").value.trim();
    if (!repo) return;
    const button = $("#add-lookup");
    button.disabled = true;
    $("#add-result").innerHTML = '<span class="hint">asking Hugging Face…</span>';
    try {
      renderLookup(await api("/api/models/lookup", { method: "POST", json: { repo } }));
    } catch (error) {
      $("#add-result").innerHTML = "";
      throw error;
    } finally {
      button.disabled = false;
    }
  }),
);

$("#other-files").addEventListener(
  "click",
  guard(async (event) => {
    const button = event.target.closest('button[data-act="delete-other"]');
    if (!button) return;
    if (!window.confirm("Delete " + button.dataset.path + "?")) return;
    await api("/api/models?path=" + encodeURIComponent(button.dataset.path), { method: "DELETE" });
    await loadModels();
  }),
);
$("#llm-load").addEventListener(
  "click",
  guard(async () => {
    const result = await api("/api/llm/load", { method: "POST", json: {} });
    toast("Loading " + result.loading.model, "ok", 2500);
  }),
);
$("#llm-unload").addEventListener("click", guard(() => api("/api/llm/unload", { method: "POST" })));
async function loadLlmLog() {
  $("#llm-log").textContent = (await api("/api/llm/log?lines=400", { text: true })) || "(empty)";
  const log = $("#llm-log");
  log.scrollTop = log.scrollHeight;
}
$("#llm-log-box").addEventListener("toggle", guard(async (event) => event.target.open && loadLlmLog()));
$("#llm-log-refresh").addEventListener("click", guard(loadLlmLog));
$("#devices-refresh").addEventListener(
  "click",
  guard(async () => {
    $("#devices-refresh").disabled = true;
    try {
      state.devices = await api("/api/devices/refresh", { method: "POST" });
      renderDevices();
    } finally {
      $("#devices-refresh").disabled = false;
    }
  }),
);

// ------------------------------------------------------------------------------ settings

async function loadSettings() {
  state.settings = await api("/api/settings");
  renderDefaultsForm();
  renderVocalDefaults();
  renderServiceForm();
}

function renderVocalDefaults() {
  if (!state.caps || !state.settings) return;
  vocalDefaultsForm.render(optionsFor(SONG_OPERATION).filter((option) => option.id === "audio_vocal_filter"), state.settings.builtin);
  vocalDefaultsForm.write(state.settings.defaults);
}

$("#vocal-default-form").addEventListener("submit", guard(async (event) => {
  event.preventDefault();
  state.settings = await api("/api/settings", { method: "PUT", json: { defaults: vocalDefaultsForm.read(true) } });
  renderDefaultsForm();
  renderVocalDefaults();
  await loadCapabilities();
  toast("Vocal separation defaults saved", "ok", 2500);
}));

function renderServiceForm() {
  const box = $("#service-settings");
  const list = state.settings.serviceSettings;
  box.innerHTML = '<div class="fields">' + list
    .map((s) => {
      const value = state.settings.service[s.id];
      const control = s.type === "flag"
        ? '<select data-id="' + esc(s.id) + '"><option value="true">On</option><option value="false">Off</option></select>'
        : '<input type="number" step="1" data-id="' + esc(s.id) + '" min="' + s.min + '" max="' + s.max + '" value="' + esc(value) + '">';
      return '<div class="opt"><label>' + esc(s.label) + "</label>" + control + '<span class="desc">' + esc(s.description) + " (default " + esc(s.type === "flag" ? (s.default ? "on" : "off") : s.default) + ")</span></div>";
    })
    .join("") + "</div>";
  for (const s of list) if (s.type === "flag") $('[data-id="' + s.id + '"]', box).value = String(state.settings.service[s.id]);
}

$("#show-advanced-defaults").addEventListener("change", (event) => defaultsForm.setAdvanced(event.target.checked));
$("#defaults-save").addEventListener(
  "click",
  guard(async () => {
    state.settings = await api("/api/settings", { method: "PUT", json: { defaults: defaultsForm.read(true), replaceDefaults: true } });
    renderDefaultsForm();
    renderVocalDefaults();
    $("#defaults-state").textContent = "saved " + new Date().toLocaleTimeString();
    await loadCapabilities();
  }),
);
$("#defaults-revert").addEventListener("click", () => renderDefaultsForm(state.settings.defaults));
$("#defaults-clear").addEventListener(
  "click",
  guard(async () => {
    if (!window.confirm("Remove every saved default switch?")) return;
    state.settings = await api("/api/settings", { method: "PUT", json: { defaults: {}, replaceDefaults: true } });
    renderDefaultsForm({});
    renderVocalDefaults();
    await loadCapabilities();
  }),
);
$("#service-save").addEventListener(
  "click",
  guard(async () => {
    const service = {};
    for (const input of $$("#service-settings [data-id]")) {
      service[input.dataset.id] = input.tagName === "SELECT" ? input.value === "true" : Number.parseInt(input.value, 10);
    }
    state.settings = await api("/api/settings", { method: "PUT", json: { service } });
    renderServiceForm();
    $("#service-state").textContent = "saved " + new Date().toLocaleTimeString();
  }),
);

// ------------------------------------------------------------------------------ tabs and polling

function showTab(name) {
  state.tab = name;
  for (const button of $$(".tabs button")) button.classList.toggle("active", button.dataset.tab === name);
  for (const panel of $$(".tab-panel")) panel.classList.toggle("active", panel.id === "tab-" + name);
  history.replaceState(null, "", "#" + name);
  if (name === "models") {
    guard(loadModels)();
    guard(async () => {
      state.devices = await api("/api/devices");
      renderDevices();
    })();
  }
  if (name === "settings" && !state.settings) guard(loadSettings)();
}
for (const button of $$(".tabs button")) button.addEventListener("click", () => showTab(button.dataset.tab));

let lastModelsRevision = 0;
function applyStatus(status) {
  const wasOffline = !state.online;
  state.status = status;
  state.statusAt = performance.now();
  state.revision = status.revision;
  state.online = true;
  renderRuntime();
  renderJobs();
  if (state.tab === "models") {
    renderLlmFacts();
    if (!state.devices || !state.devices.omr) renderDevices();
    const downloading = (status.downloads || []).some((task) => ACTIVE.has(task.state));
    if (status.modelsRevision !== lastModelsRevision || (downloading && performance.now() - state.modelsLoadedAt > 900)) guard(loadModels)();
  }
  if (status.modelsRevision !== lastModelsRevision) {
    if (lastModelsRevision) guard(loadCapabilities)();
    lastModelsRevision = status.modelsRevision;
  }
  if (wasOffline && state.caps === null) guard(loadCapabilities)();
}

async function poll() {
  for (;;) {
    try {
      const wait = state.revision ? 25 : 0;
      applyStatus(await api("/api/status?since=" + state.revision + "&wait=" + wait));
    } catch (error) {
      state.online = false;
      renderRuntime();
      await new Promise((resolve) => setTimeout(resolve, error.status === 401 ? 30000 : 2000));
    }
  }
}

// Elapsed times and countdowns move every second even when nothing else changes.
setInterval(() => {
  if (!state.status) return;
  for (const job of state.status.jobs) {
    if (job.state !== "running" && !(job.state === "queued" && job.eta)) continue;
    const element = $('.job[data-id="' + CSS.escape(job.id) + '"]');
    if (element) updateWhen(element, job);
  }
  if (state.tab === "models") renderLlmFacts();
}, 1000);

(async function start() {
  const initial = (location.hash || "#jobs").slice(1);
  try {
    await loadCapabilities();
    await loadSettings();
  } catch (error) {
    toast(error.message, "error");
  }
  showTab(["jobs", "models", "settings", "api"].includes(initial) ? initial : "jobs");
  poll();
})();
