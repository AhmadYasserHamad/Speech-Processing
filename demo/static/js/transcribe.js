// Transcribe page: pick a file, record, or use a sample; choose settings; run a job.
import { $, $$, ICON, api, esc, fileSize, getInfo, isGpu, loadSettings, defaultSettings, mmss, renderChrome,
         saveSettings, settingsSummary, waitForJob } from "./common.js";

renderChrome("/transcribe");

const VIDEO_EXT = ["mp4", "mov", "mkv", "webm", "avi", "m4v"];
const state = { file: null, kind: null, duration: null, busy: false, recorder: null, recStart: 0, timer: null };
let info, settings;

function setPressed(id, on) { $(id).setAttribute("aria-pressed", on ? "true" : "false"); }
function setSwitch(id, on, disabled) {
  const sw = $(id);
  sw.setAttribute("aria-checked", on ? "true" : "false");
  sw.disabled = !!disabled;
  sw.closest(".switch-row").classList.toggle("off", !!disabled);
}

function renderSettings() {
  const beam = settings.beams > 1;
  $("#model").value = settings.model;
  const model = info.models.find((m) => m.key === settings.model);
  $("#model-desc").textContent = model ? model.description : "";
  setPressed("#dec-greedy", !beam);
  setPressed("#dec-beam", beam);
  $("#beam-box").hidden = !beam;
  $("#greedy-note").hidden = beam;
  $("#beam-width").value = Math.max(2, settings.beams);
  $("#beam-val").textContent = Math.max(2, settings.beams);
  setSwitch("#sw-lm", beam && settings.lm, !beam || !info.lm_available);
  $("#lm-d").textContent = info.lm_available
    ? "Rescores the beam's readings with a 3-gram word model (beam search only)"
    : "Not loaded on this server (start it with --lm)";
  setSwitch("#sw-alt", beam && settings.alternatives, !beam);
  setPressed("#ts-word", settings.word_timestamps);
  setPressed("#ts-seg", !settings.word_timestamps);
  $("#summary").textContent = settingsSummary(settings, info);
  saveSettings(settings);
}

function bindSettings() {
  $("#model").innerHTML = info.models.map((m) => `<option value="${esc(m.key)}">${esc(m.label)}</option>`).join("");
  $("#model").addEventListener("change", (e) => { settings.model = e.target.value; renderSettings(); });
  $("#dec-greedy").addEventListener("click", () => { settings.beams = 1; renderSettings(); });
  $("#dec-beam").addEventListener("click", () => {
    settings.beams = Math.max(2, Number($("#beam-width").value) || info.max_beams);
    renderSettings();
  });
  $("#beam-width").max = info.max_beams;
  $("#beam-width").addEventListener("input", (e) => { settings.beams = Number(e.target.value); renderSettings(); });
  $("#sw-lm").addEventListener("click", () => { settings.lm = !settings.lm; renderSettings(); });
  $("#sw-alt").addEventListener("click", () => { settings.alternatives = !settings.alternatives; renderSettings(); });
  $("#ts-word").addEventListener("click", () => { settings.word_timestamps = true; renderSettings(); });
  $("#ts-seg").addEventListener("click", () => { settings.word_timestamps = false; renderSettings(); });
  $("#reset").addEventListener("click", () => { settings = defaultSettings(info); renderSettings(); });
}

// ---------------------------------------------------------------- input tabs
function showTab(which) {
  $("#tab-upload").setAttribute("aria-selected", which === "upload");
  $("#tab-record").setAttribute("aria-selected", which === "record");
  $("#pane-upload").hidden = which !== "upload";
  $("#pane-record").hidden = which !== "record";
  if (which === "record") listMicrophones();
}

function kindOf(file) {
  const ext = (file.name.split(".").pop() || "").toLowerCase();
  if (file.type.startsWith("video/") || (VIDEO_EXT.includes(ext) && !file.type.startsWith("audio/"))) return "video";
  return "audio";
}

function setFile(file, kind) {
  state.file = file;
  state.kind = kind || kindOf(file);
  state.duration = null;
  $("#error-box").hidden = true;
  renderFileCard();
  // Read the duration in the browser (works for most formats; MKV/AVI may not report it).
  const media = document.createElement(state.kind === "video" ? "video" : "audio");
  media.preload = "metadata";
  media.src = URL.createObjectURL(file);
  media.onloadedmetadata = () => {
    if (Number.isFinite(media.duration)) { state.duration = media.duration; renderFileCard(); }
    URL.revokeObjectURL(media.src);
  };
}

function renderFileCard() {
  const card = $("#file-card");
  card.hidden = !state.file;
  $("#go").disabled = !state.file || state.busy;
  if (!state.file) return;
  const video = state.kind === "video";
  $("#file-icon").innerHTML = video ? ICON.play : '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="square"><path d="M4 10v4M8 7v10M12 4v16M16 8v8M20 11v2"/></svg>';
  $("#file-badge").textContent = state.duration ? mmss(state.duration) : "";
  $("#file-badge").hidden = !state.duration;
  $("#file-name").textContent = state.file.name;
  const parts = [video ? "Video" : "Audio"];
  if (state.duration) parts.push(mmss(state.duration));
  parts.push(fileSize(state.file.size), "audio will be converted to 16 kHz mono");
  $("#file-meta").textContent = parts.join(" · ");
  $("#file-ready").innerHTML = `${ICON.check}READY`;
}

function bindUpload() {
  $("#tab-upload").innerHTML = `${ICON.upload}Upload file`;
  $("#tab-record").innerHTML = `${ICON.mic}Record`;
  $("#tab-upload").addEventListener("click", () => showTab("upload"));
  $("#tab-record").addEventListener("click", () => showTab("record"));
  const chips = (label, list, dark) => `<span style="width:56px;text-align:right;padding-right:4px;font-size:11px;font-weight:700;letter-spacing:.12em;color:var(--muted)">${label}</span>` +
    list.map((f) => `<span class="chip${dark ? " k" : ""}">${f.toUpperCase()}</span>`).join("");
  $("#fmt-audio").innerHTML = chips("AUDIO", ["wav", "mp3", "m4a", "flac", "ogg"], false);
  $("#fmt-video").innerHTML = chips("VIDEO", ["mp4", "mov", "mkv", "webm", "avi"], true);
  $("#drop-note").textContent = `For video, the audio track is extracted automatically and the video is kept for the subtitle preview. Up to ${info.max_upload_mb} MB and ${info.max_duration_min} minutes per file.`;
  $("#file-input").addEventListener("change", (e) => { if (e.target.files[0]) setFile(e.target.files[0]); });
  const drop = $("#drop");
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("dragging"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("dragging"); }));
  drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files[0]; if (f) setFile(f); });
  $("#file-remove").innerHTML = ICON.close;
  $("#file-remove").addEventListener("click", () => { state.file = null; $("#file-input").value = ""; renderFileCard(); });
}

// ---------------------------------------------------------------- recording
async function listMicrophones() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "audioinput");
  const sel = $("#mic-select");
  const current = sel.value;
  sel.innerHTML = '<option value="">Default microphone</option>' +
    devices.filter((d) => d.deviceId && d.deviceId !== "default")
      .map((d, i) => `<option value="${esc(d.deviceId)}">${esc(d.label || `Microphone ${i + 1}`)}</option>`).join("");
  sel.value = current;
}

async function toggleRecording() {
  if (state.recorder) { state.recorder.stop(); return; }
  if (!navigator.mediaDevices || !window.MediaRecorder) {
    showError("Recording needs a browser with microphone access over HTTPS or on localhost.");
    return;
  }
  let stream;
  try {
    const deviceId = $("#mic-select").value;
    stream = await navigator.mediaDevices.getUserMedia({ audio: deviceId ? { deviceId: { exact: deviceId } } : true });
  } catch (err) {
    showError(`The microphone could not be opened (${err.message}). Allow microphone access for this page and try again.`);
    return;
  }
  listMicrophones();
  const chunks = [];
  const rec = new MediaRecorder(stream);
  rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  rec.onstop = () => {
    stream.getTracks().forEach((t) => t.stop());
    clearInterval(state.timer);
    state.recorder = null;
    const type = rec.mimeType || "audio/webm";
    const ext = type.includes("ogg") ? "ogg" : type.includes("mp4") ? "m4a" : "webm";
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
    setFile(new File(chunks, `recording-${stamp}.${ext}`, { type }), "audio");
    renderRecorder();
  };
  rec.start(250);
  state.recorder = rec;
  state.recStart = Date.now();
  state.timer = setInterval(renderRecorder, 250);
  renderRecorder();
}

function renderRecorder() {
  const on = !!state.recorder;
  $("#rec-btn").setAttribute("aria-label", on ? "Stop recording" : "Start recording");
  $("#rec-btn").innerHTML = on
    ? '<svg width="30" height="30" viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="6" width="12" height="12" fill="currentColor"/></svg>'
    : '<svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" aria-hidden="true"><rect x="9" y="3" width="6" height="12"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg>';
  $$(".ring").forEach((r) => { r.style.animationPlayState = on ? "running" : "paused"; r.style.opacity = on ? "" : "0"; });
  $("#rec-title").textContent = on ? `Recording · ${mmss((Date.now() - state.recStart) / 1000)}` : (state.file && state.kind === "audio" && state.file.name.startsWith("recording-") ? "Recorded. Tap to record again" : "Tap to start recording");
  $("#rec-sub").textContent = on ? "Tap the square to stop." : "Speak in Arabic, about 20 cm from the microphone. Tap again to stop.";
}

// ---------------------------------------------------------------- jobs
function showError(message) {
  const box = $("#error-box");
  box.textContent = message;
  box.hidden = !message;
}

function showProgress(job) {
  $("#job-box").hidden = false;
  const pct = Math.round((job.progress || 0) * 100);
  $("#job-stage").textContent = job.status === "queued" ? "Waiting for the model" : (job.stage || "Working");
  $("#job-pct").textContent = `${pct}%`;
  $("#job-bar").style.width = `${pct}%`;
}

async function run(startJob) {
  if (state.busy) return;
  state.busy = true;
  showError("");
  $("#go").disabled = true;
  $("#go").classList.add("busy");
  $("#job-box").hidden = false;
  $("#job-stage").textContent = "Uploading";
  $("#job-hint").textContent = isGpu(info) ? "" : "Running on the CPU: about 2 s of work per second of audio with greedy decoding, several times more with beam search.";
  try {
    const job = await startJob();
    await waitForJob(job.id, showProgress);
    location.href = `/result?id=${job.id}`;
  } catch (err) {
    showError(err.message);
    $("#job-box").hidden = true;
    state.busy = false;
    $("#go").classList.remove("busy");
    renderFileCard();
  }
}

function uploadJob() {
  const form = new FormData();
  form.append("file", state.file, state.file.name);
  form.append("settings", JSON.stringify(settings));
  return api("/api/jobs", { method: "POST", body: form });
}

function renderSamples() {
  const colors = ["var(--orange)", "var(--green)", "var(--violet)"];
  const box = $("#samples");
  if (!info.samples.length) { $("#samples-section").hidden = true; return; }
  box.innerHTML = info.samples.map((s, i) => `
    <button class="tile" type="button" data-sample="${esc(s.id)}" style="flex: 1 1 300px; min-height: 220px; padding: 24px; border: 0; text-align: left; background: ${colors[i % 3]}; color: var(--ink); cursor: pointer; display: flex; flex-direction: column; justify-content: space-between; gap: 16px">
      <span style="display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; width: 100%">
        <span class="tag">${esc(s.kind.toUpperCase())} · ${mmss(s.duration_s)}</span>
        <span aria-hidden="true" style="width: 44px; height: 44px; background: var(--ink); color: ${colors[i % 3]}; display: flex; align-items: center; justify-content: center">${ICON.diag}</span>
      </span>
      <span lang="ar" class="ar" style="font-weight: 800; font-size: 56px; line-height: 1.3; text-align: right; width: 100%">${esc(s.title_ar)}</span>
      <span style="display: flex; flex-direction: column; gap: 2px">
        <span class="display" style="font-weight: 800; font-size: 26px; line-height: 1.05">${esc(s.title)}</span>
        <span style="font-size: 13px">${esc(s.variety)} · ${esc(s.source)}</span>
      </span>
    </button>`).join("");
  box.querySelectorAll("[data-sample]").forEach((btn) => btn.addEventListener("click", () => {
    window.scrollTo({ top: 0, behavior: "smooth" });
    run(() => api(`/api/jobs/sample/${encodeURIComponent(btn.dataset.sample)}`, { json: settings }));
  }));
}

async function main() {
  info = await getInfo();
  settings = loadSettings(info);
  bindSettings();
  bindUpload();
  renderSettings();
  renderSamples();
  renderRecorder();
  $("#rec-btn").addEventListener("click", toggleRecording);
  $("#go").querySelector("span").innerHTML = ICON.arrow;
  $("#go").addEventListener("click", () => state.file && run(uploadJob));
  if (!isGpu(info)) {
    const note = $("#cpu-note");
    note.hidden = false;
    note.textContent = "This server runs on a CPU, so greedy decoding is the default. Beam search works but is several times slower; on a GPU (Colab) beam search with the LM takes about a second per sentence.";
  }
  if (location.hash === "#record") showTab("record");
}

main().catch((err) => showError(`Could not reach the server: ${err.message}`));
