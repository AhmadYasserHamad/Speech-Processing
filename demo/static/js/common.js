// Shared pieces of the دَوِّنْ pages: header/footer, API calls, small DOM and format helpers.

export const VERSION = "0.1.0";

export const ICON = {
  arrow: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="square" aria-hidden="true"><path d="M5 12h14M13 6l6 6-6 6"/></svg>',
  back: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="square" aria-hidden="true"><path d="M19 12H5M11 6l-6 6 6 6"/></svg>',
  diag: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="square" aria-hidden="true"><path d="M7 17L17 7M9 7h8v8"/></svg>',
  check: '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="square" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>',
  close: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="square" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>',
  upload: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="square" aria-hidden="true"><path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v4h16v-4"/></svg>',
  mic: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="square" aria-hidden="true"><rect x="9" y="3" width="6" height="12"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg>',
  play: '<svg width="20" height="20" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5v14l12-7z" fill="currentColor"/></svg>',
  pause: '<svg width="20" height="20" viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="5" width="4.5" height="14" fill="currentColor"/><rect x="13.5" y="5" width="4.5" height="14" fill="currentColor"/></svg>',
  download: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="square" aria-hidden="true"><path d="M12 4v12M6 11l6 6 6-6M5 21h14"/></svg>',
  logo: '<svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true"><rect x="1" y="10" width="3" height="8" fill="#111111"/><rect x="5" y="7" width="3" height="14" fill="#111111"/><rect x="9" y="3" width="3" height="22" fill="#111111"/><rect x="13" y="0" width="3" height="28" fill="#FF5A1F"/><rect x="17" y="5" width="3" height="18" fill="#111111"/><rect x="21" y="8" width="3" height="12" fill="#111111"/><rect x="25" y="11" width="3" height="6" fill="#111111"/></svg>',
};

// ---------------------------------------------------------------- API
// JSON replies come back parsed; anything else as the Response. raw: true always returns the
// Response (for downloads, which may themselves be JSON files).
export async function api(path, options = {}) {
  const { raw, ...opts } = options;
  if (opts.json !== undefined) {
    opts.method = opts.method || "POST";
    opts.headers = { "Content-Type": "application/json", ...(opts.headers || {}) };
    opts.body = JSON.stringify(opts.json);
    delete opts.json;
  }
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try { const body = await res.json(); if (body.detail) msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail); } catch (e) { /* not JSON */ }
    throw new Error(msg);
  }
  if (raw) return res;
  const type = res.headers.get("content-type") || "";
  return type.includes("application/json") ? res.json() : res;
}

let infoPromise = null;
export function getInfo() {
  infoPromise = infoPromise || api("/api/info");
  return infoPromise;
}

export function isGpu(info) {
  return /cuda|mps/.test(info.device || "");
}

// Poll a job until it is done (or failed); onProgress(job) after every poll.
export async function waitForJob(id, onProgress) {
  for (;;) {
    const job = await api(`/api/jobs/${id}`);
    onProgress && onProgress(job);
    if (job.status === "done") return job;
    if (job.status === "error") throw new Error(job.error || "Transcription failed");
    await new Promise((r) => setTimeout(r, 700));
  }
}

// ---------------------------------------------------------------- settings shared by pages
const SETTINGS_KEY = "dawwin.settings";
export function defaultSettings(info) {
  const gpu = isGpu(info);
  return { model: info.default_model, beams: gpu ? 5 : 1, lm: gpu && info.lm_available,
           alternatives: true, word_timestamps: true };
}
export function loadSettings(info) {
  const saved = JSON.parse(sessionStorage.getItem(SETTINGS_KEY) || "null");
  const s = { ...defaultSettings(info), ...(saved || {}) };
  if (!info.models.some((m) => m.key === s.model)) s.model = info.default_model;
  if (!info.lm_available) s.lm = false;
  return s;
}
export function saveSettings(s) { sessionStorage.setItem(SETTINGS_KEY, JSON.stringify(s)); }

export function settingsSummary(s, info) {
  const dec = s.beams > 1 ? `Beam search (${s.beams})` : "Greedy decoding";
  const lm = s.beams > 1 && s.lm ? " · LM on" : "";
  const ts = s.word_timestamps ? " · word timestamps" : " · sentence timestamps";
  const model = info ? info.models.find((m) => m.key === s.model) : null;
  return (model ? model.label + " · " : "") + dec + lm + ts;
}

// Results the user has seen this session, for the Evaluate page's "model output" picker.
const RECENT_KEY = "dawwin.recent";
export function rememberResult(job) {
  const r = job.result;
  const list = JSON.parse(localStorage.getItem(RECENT_KEY) || "[]").filter((x) => x.id !== job.id);
  list.unshift({ id: job.id, name: job.name, duration: r.duration_s,
                 segments: r.segments.map((s) => ({ start: s.start, end: s.end, text: segmentText(s) })) });
  localStorage.setItem(RECENT_KEY, JSON.stringify(list.slice(0, 12)));
}
export function updateRemembered(id, segments) {
  const list = JSON.parse(localStorage.getItem(RECENT_KEY) || "[]");
  const item = list.find((x) => x.id === id);
  if (!item) return;
  item.segments = segments.map((s) => ({ start: s.start, end: s.end, text: segmentText(s) }));
  localStorage.setItem(RECENT_KEY, JSON.stringify(list));
}
export function recentResults() { return JSON.parse(localStorage.getItem(RECENT_KEY) || "[]"); }

export function segmentText(seg) {
  return seg.words && seg.words.length ? seg.words.map((w) => w.text).join(" ") : (seg.text || "");
}

// ---------------------------------------------------------------- formatting
export const two = (n) => String(n).padStart(2, "0");
export function mmss(t) { t = Math.max(0, t || 0); return `${Math.floor(t / 60)}:${two(Math.floor(t % 60))}`; }
export function mmss2(t) { t = Math.max(0, t || 0); return `${two(Math.floor(t / 60))}:${two(Math.floor(t % 60))}`; }
export function srtTime(t) {
  t = Math.max(0, t || 0);
  const ms = Math.round(t * 1000);
  return `${two(Math.floor(ms / 3600000))}:${two(Math.floor(ms / 60000) % 60)}:${two(Math.floor(ms / 1000) % 60)},${String(ms % 1000).padStart(3, "0")}`;
}
export function fileSize(bytes) {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}
export function pct(x) { return x == null ? "–" : `${Math.round(x * 100)}`; }
export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
export function $(sel, root = document) { return root.querySelector(sel); }
export function $$(sel, root = document) { return [...root.querySelectorAll(sel)]; }
export function html(strings, ...values) {
  return strings.reduce((out, s, i) => out + s + (i < values.length ? values[i] : ""), "");
}
export function download(blob, filename) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}

// ---------------------------------------------------------------- header / footer
const APP_NAV = [["/transcribe", "01", "Transcribe"], ["/live", "02", "Live"], ["/evaluate", "03", "Evaluate"]];
const LANDING_NAV = [["#features", "Features"], ["#formats", "Formats"], ["/live", "Live mode"], ["/evaluate", "Evaluate"]];

export function renderChrome(active) {
  const header = document.getElementById("site-header");
  const landing = active === "landing";
  const nav = landing
    ? LANDING_NAV.map(([href, label]) => `<a class="nav" href="${href}">${label}</a>`).join("")
    : APP_NAV.map(([href, n, label]) => `<a class="nav" href="${href}"${href === active ? ' aria-current="page"' : ""}><span class="n">${n}</span>${label}</a>`).join("");
  header.className = "site-header";
  header.innerHTML = `<div class="bar">
    <a class="brand" href="/">${ICON.logo}<span style="display:flex;flex-direction:column"><span class="name" lang="ar">دَوِّنْ</span><span class="sub">Speech to Text</span></span></a>
    <nav class="site-nav" aria-label="${landing ? "Landing" : "Main"}">${nav}</nav>
    <div class="model-badge" id="model-badge" title="Model and device"><span class="dot"></span><span>Whisper-small</span></div>
    ${landing ? `<div class="header-cta"><a class="btn orange cut" href="/transcribe" style="min-height:48px;padding:0 24px;font-size:13px">Open the app ${ICON.arrow}</a></div>` : ""}
  </div>`;
  const footer = document.getElementById("site-footer");
  footer.className = "site-footer";
  footer.innerHTML = `<div class="bar"><span>Speech Recognition System - Speech to Text (STT) · Alexandria University, Speech Processing</span><span>Version ${VERSION}</span></div>`;
  getInfo().then((info) => {
    const model = info.models.find((m) => m.key === info.default_model);
    const badge = document.getElementById("model-badge");
    badge.classList.toggle("cpu", !isGpu(info));
    badge.innerHTML = `<span class="dot"></span><span>${esc(model ? model.label : "Whisper-small")} · ${esc((info.device || "").toUpperCase())}</span>`;
    badge.title = (model ? model.description + ". " : "") + (isGpu(info) ? "Running on a GPU." : "Running on the CPU: greedy decoding is the practical setting.");
  }).catch(() => {});
}
