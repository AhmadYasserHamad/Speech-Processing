// Result page: player with generated subtitles, waveform, editable transcript, readings, exports.
import { $, $$, ICON, api, download, esc, getInfo, mmss, mmss2, pct, rememberResult, renderChrome,
         segmentText, srtTime, updateRemembered, waitForJob } from "./common.js";

renderChrome("/transcribe");

const id = new URLSearchParams(location.search).get("id");
const EDITS_KEY = `dawwin.edits.${id}`;
let info, job, result, segs, media, duration = 0, cues = [];
let LOW = 0.7, MID = 0.85;
const ui = { tab: "t", conf: true, sel: null, editing: false, search: "", readingSeg: 0, stopAt: null, cc: true };

// ---------------------------------------------------------------- data helpers
function words(s) { return segs[s].words || []; }
function hasTimes() { return segs.some((s) => (s.words || []).some((w) => w.start != null)); }
function visibleWords(seg) { return (seg.words || []).filter((w) => w.text); }
function fullText() { return segs.map((s) => segmentText({ ...s, words: visibleWords(s) })).filter(Boolean).join("\n"); }

function save() {
  sessionStorage.setItem(EDITS_KEY, JSON.stringify(segs));
  updateRemembered(id, segs.map((s) => ({ ...s, words: visibleWords(s) })));
  cues = buildCues();
}

// Subtitle cues: at most ~84 characters / 6 s, split between words (mirrors demo/exports.py).
function buildCues() {
  const out = [];
  for (const seg of segs) {
    const ws = visibleWords(seg);
    if (!ws.length || ws[0].start == null) {
      const text = ws.length ? ws.map((w) => w.text).join(" ") : (seg.words && seg.words.length ? "" : seg.text);
      if (text) out.push({ start: seg.start, end: seg.end, text });
      continue;
    }
    let cur = [];
    const flush = (last) => {
      out.push({ start: cur[0].start, end: last ? seg.end : cur[cur.length - 1].end, text: cur.map((w) => w.text).join(" ") });
      cur = [];
    };
    for (const w of ws) {
      if (cur.length) {
        const text = cur.concat([w]).map((x) => x.text).join(" ");
        if (text.length > 84 || w.end - cur[0].start > 6) flush(false);
      }
      cur.push(w);
    }
    if (cur.length) flush(true);
  }
  return out;
}

function wrapTwoLines(text) {
  if (text.length <= 42) return text;
  const ws = text.split(" ");
  let best = 1, diff = Infinity;
  for (let k = 1; k < ws.length; k++) {
    const d = Math.abs(ws.slice(0, k).join(" ").length - ws.slice(k).join(" ").length);
    if (d < diff) { best = k; diff = d; }
  }
  return ws.slice(0, best).join(" ") + "\n" + ws.slice(best).join(" ");
}

function level(c) { return c == null ? "unknown" : c < LOW ? "low" : c < MID ? "medium" : "high"; }

// ---------------------------------------------------------------- header + run details
function renderHeader() {
  const r = result;
  document.title = `${job.name} · دَوِّنْ`;
  $("#back").innerHTML = `${ICON.back}New transcription`;
  $("#title").textContent = job.name;
  $("#done-chip").innerHTML = `${ICON.check}TRANSCRIBED`;
  const s = r.settings;
  const dec = s.beams > 1 ? `Beam ${s.beams}${s.lm ? " + LM" : ""}` : "Greedy";
  const chips = [`${r.kind === "video" ? "Video" : "Audio"} · ${mmss(r.duration_s)}`, "16 kHz mono", dec,
                 r.model.label];
  $("#chips").innerHTML = chips.map((c) => `<span class="chip" style="background:transparent;letter-spacing:.04em">${esc(c)}</span>`).join("") +
    `<span class="chip k" style="letter-spacing:.04em">${r.n_words} words</span>`;
  $("#compare").innerHTML = `Compare with reference ${ICON.arrow}`;
  $("#compare").href = `/evaluate?id=${encodeURIComponent(id)}`;
  $("#to-export").innerHTML = `Export ${ICON.download}`;

  const t = r.timing;
  $("#run-summary").textContent = `${dec === "Greedy" ? "Greedy decoding" : `Beam search (${s.beams})${s.lm ? " · LM on" : ""}`} · ${s.word_timestamps ? "word" : "sentence"} timestamps · ${(t.device || "").toUpperCase()}`;
  $("#s-len").textContent = mmss(r.duration_s);
  $("#s-proc").textContent = `${t.total_s < 10 ? t.total_s.toFixed(1) : Math.round(t.total_s)} s`;
  $("#s-rtf").textContent = `${t.real_time_factor < 1 ? t.real_time_factor.toFixed(2) : t.real_time_factor.toFixed(1)}×`;
  $("#s-conf").textContent = r.confidence == null ? "–" : `${pct(r.confidence)}%`;
  const stages = [["Extract audio", t.extract_s || 0, "var(--green)"],
                  ["Sentences & features", (t.segment_s || 0) + (t.features_s || 0), "var(--violet)"],
                  ["Decode", t.decode_s || 0, "var(--ink)"],
                  ["Align & score", t.align_s || 0, "var(--orange)"]];
  const total = stages.reduce((a, x) => a + x[1], 0) || 1;
  $("#stage-bar").innerHTML = stages.map(([, v, c], i) => `<span style="width:${(100 * v / total).toFixed(1)}%;background:${c};${i < 3 ? "border-right:1.5px solid var(--ink)" : ""}"></span>`).join("");
  $("#stage-bar").setAttribute("aria-label", "Time per stage: " + stages.map(([k, v]) => `${k} ${v.toFixed(1)} s`).join(", "));
  $("#stage-legend").innerHTML = stages.map(([k, v, c]) => `<span style="display:flex;align-items:center;gap:6px"><span style="width:10px;height:10px;background:${c};border:1px solid var(--ink)"></span>${k} <b>${v.toFixed(1)} s</b></span>`).join("");
}

// ---------------------------------------------------------------- player
function setupPlayer() {
  const video = result.kind === "video";
  media = video ? $("#video") : $("#audio");
  media.hidden = !video;
  media.src = result.media_url;
  media.preload = "auto";
  $("#audio-art").hidden = video;
  if (!video) $("#audio-art").innerHTML = `<span style="display:flex;flex-direction:column;align-items:center;gap:10px"><span style="display:flex;gap:4px;align-items:center;height:60px">${[24, 44, 60, 36, 52, 28, 16].map((h, i) => `<span style="width:6px;height:${h}px;background:${i === 2 ? "var(--paper)" : i === 4 ? "var(--orange)" : "var(--green)"}"></span>`).join("")}</span><span>AUDIO · ${esc(job.name)}</span></span>`;
  duration = result.duration_s;
  $("#t-dur").textContent = mmss(duration);
  $("#play").innerHTML = ICON.play;
  $("#play").addEventListener("click", () => (media.paused ? media.play() : media.pause()));
  media.addEventListener("play", () => { $("#play").innerHTML = ICON.pause; $("#play").setAttribute("aria-label", "Pause"); tick(); });
  media.addEventListener("pause", () => { $("#play").innerHTML = ICON.play; $("#play").setAttribute("aria-label", "Play"); sync(); });
  media.addEventListener("timeupdate", sync);
  media.addEventListener("seeked", sync);
  media.addEventListener("loadedmetadata", () => { if (Number.isFinite(media.duration)) duration = media.duration; drawAxis(); sync(); });
  const speeds = [1, 1.25, 1.5, 0.75];
  $("#speed").addEventListener("click", () => {
    const next = speeds[(speeds.indexOf(media.playbackRate) + 1) % speeds.length] || 1;
    media.playbackRate = next;
    $("#speed").textContent = `${next}×`;
  });
  $("#cc").addEventListener("click", () => { ui.cc = !ui.cc; $("#cc").setAttribute("aria-pressed", ui.cc); sync(); });
  $("#mute").addEventListener("click", () => { media.muted = !media.muted; $("#mute").setAttribute("aria-pressed", media.muted); });
  $("#fullscreen").addEventListener("click", () => {
    const frame = $("#frame");
    if (document.fullscreenElement) document.exitFullscreen(); else frame.requestFullscreen && frame.requestFullscreen();
  });
  const box = $("#wave-box");
  box.addEventListener("click", (e) => {
    if (e.target.closest(".marker")) return;
    const rect = box.getBoundingClientRect();
    seek(((e.clientX - rect.left) / rect.width) * duration);
  });
  box.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight") seek(media.currentTime + 5);
    if (e.key === "ArrowLeft") seek(media.currentTime - 5);
    if (e.key === " ") { e.preventDefault(); media.paused ? media.play() : media.pause(); }
  });
  window.addEventListener("resize", drawWave);
  drawAxis();
}

function seek(t, play = false, stopAt = null) {
  media.currentTime = Math.max(0, Math.min(duration, t));
  ui.stopAt = stopAt;
  if (play) media.play();
  sync();
}

function tick() {
  sync();
  if (!media.paused) requestAnimationFrame(tick);
}

let lastSeg = -1, lastWord = null;
function sync() {
  const t = media ? media.currentTime : 0;
  if (ui.stopAt != null && t >= ui.stopAt) { media.pause(); ui.stopAt = null; }
  $("#t-now").textContent = mmss(t);
  const x = duration ? (100 * t / duration) : 0;
  $("#playhead").style.left = `${x}%`;
  $("#playhead-knob").style.left = `${x}%`;
  $("#wave-box").setAttribute("aria-valuenow", Math.round(t));
  drawWave();
  // current sentence and word
  const s = segs.findIndex((g) => t >= g.start && t < g.end);
  if (s !== lastSeg) {
    $$(".seg-block.current").forEach((b) => b.classList.remove("current"));
    if (s >= 0 && $(`#seg-${s}`)) $(`#seg-${s}`).classList.add("current");
    $$("#timeline span").forEach((span, i) => { span.style.background = i === s ? "var(--green)" : "var(--night-4)"; });
    lastSeg = s;
  }
  let wordKey = null;
  if (s >= 0) {
    const w = words(s).findIndex((wd) => wd.start != null && t >= wd.start && t < wd.end);
    if (w >= 0) wordKey = `w-${s}-${w}`;
  }
  if (media.paused) wordKey = null;  // "now playing" only while playing
  if (wordKey !== lastWord) {
    $$(".word.playing").forEach((b) => b.classList.remove("playing"));
    if (wordKey && $(`#${wordKey}`)) $(`#${wordKey}`).classList.add("playing");
    lastWord = wordKey;
  }
  const cue = cues.find((c) => t >= c.start && t < c.end);
  const sub = $("#subtitle");
  sub.hidden = !ui.cc || !cue;
  if (cue) sub.textContent = wrapTwoLines(cue.text);
}

function drawAxis() {
  const n = 4;
  $("#axis").innerHTML = Array.from({ length: n + 1 }, (_, i) => `<span>${mmss((duration * i) / n)}</span>`).join("");
  $("#timeline").innerHTML = segs.map((g, i) => `<span style="flex:${Math.max(0.2, g.end - g.start)} 1 0;height:6px;background:var(--night-4)" title="Sentence ${i + 1}"></span>`).join("");
  $("#wave-box").setAttribute("aria-valuemax", Math.round(duration));
  drawMarkers();
  drawWave();
}

function drawWave() {
  const canvas = $("#wave");
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w) return;
  if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const peaks = result.waveform || [];
  const n = Math.max(1, Math.floor(w / 4));
  const played = duration ? media.currentTime / duration : 0;
  for (let i = 0; i < n; i++) {
    const a = Math.floor((i / n) * peaks.length), b = Math.max(a + 1, Math.floor(((i + 1) / n) * peaks.length));
    let p = 0;
    for (let k = a; k < b && k < peaks.length; k++) p = Math.max(p, peaks[k]);
    const bh = Math.max(4, p * (h - 6));
    ctx.fillStyle = (i + 0.5) / n <= played ? "#5CFF85" : "#34413A";
    ctx.fillRect(i * 4, (h - bh) / 2, 2, bh);
  }
}

function drawMarkers() {
  const box = $("#markers");
  const items = [];
  segs.forEach((g, s) => (g.words || []).forEach((wd, w) => {
    if (wd.text && !wd.edited && wd.confidence != null && wd.confidence < LOW) items.push({ s, w, t: wd.start != null ? wd.start : g.start, wd });
  }));
  box.innerHTML = items.map((m) => `<button type="button" class="marker" data-s="${m.s}" data-w="${m.w}" aria-label="Low-confidence word ${esc(m.wd.text)} at ${mmss(m.t)}" title="${esc(m.wd.text)} · ${pct(m.wd.confidence)}%" style="position:absolute;top:0;left:${duration ? (100 * m.t / duration).toFixed(2) : 0}%;width:12px;height:12px;margin-left:-6px;background:var(--orange);border:0;padding:0;cursor:pointer"></button>`).join("");
  box.querySelectorAll(".marker").forEach((b) => b.addEventListener("click", () => selectWord(+b.dataset.s, +b.dataset.w, true)));
  $("#low-note").textContent = items.length
    ? `${items.length} low-confidence word${items.length > 1 ? "s" : ""} · click a marker to jump to it`
    : "No low-confidence words";
}

// ---------------------------------------------------------------- transcript
function wordClass(wd) {
  const cls = ["word"];
  if (wd.edited) cls.push("fixed");
  else if (wd.confidence != null && wd.confidence < LOW) cls.push("low");
  else if (wd.confidence != null && wd.confidence < MID) cls.push("mid");
  if (ui.search && wd.text.includes(ui.search)) cls.push("hit");
  return cls.join(" ");
}

function renderSegments() {
  const box = $("#segments");
  box.classList.toggle("no-conf", !ui.conf);
  box.innerHTML = segs.map((g, s) => {
    const ws = (g.words && g.words.length) ? g.words : null;
    const body = ws
      ? ws.map((wd, w) => wd.text
          ? `<button class="${wordClass(wd)}${ui.sel && ui.sel.s === s && ui.sel.w === w ? " selected" : ""}" type="button" id="w-${s}-${w}" data-s="${s}" data-w="${w}" aria-label="${esc(wd.text)}, ${wd.confidence == null ? "corrected" : pct(wd.confidence) + "% confidence"}">${esc(wd.text)}</button>`
          : `<button class="word" type="button" id="w-${s}-${w}" data-s="${s}" data-w="${w}" aria-label="Removed word, click to restore" style="color:var(--muted);text-decoration:line-through">${esc(wd.original || "")}</button>`).join("")
      : `<span>${esc(g.text || "")}</span>`;
    const flags = [];
    if (g.fallback) flags.push("every beam repeated itself; greedy reading used");
    if (g.finished === false) flags.push("cut at the length limit");
    const flagHtml = flags.length ? `<span class="seg-flags" dir="ltr">${flags.join(" · ")}</span>` : "";
    const panel = ui.sel && ui.sel.s === s ? altPanel(s, ui.sel.w) : "";
    return `<div style="display:flex;flex-direction:column;gap:6px">
      <article class="seg-block" id="seg-${s}" dir="rtl" lang="ar">
        <button class="ts" type="button" dir="ltr" data-seek="${g.start}" aria-label="Play from ${mmss2(g.start)}">${mmss2(g.start)}</button>
        <div style="flex:1;min-width:0;display:flex;flex-direction:column;gap:2px"><p>${body || '<span class="muted" dir="ltr" style="font-family:var(--mono);font-size:13px">(no speech recognised)</span>'}</p>${flagHtml}</div>
      </article>${panel}</div>`;
  }).join("");
  box.querySelectorAll(".word").forEach((b) => b.addEventListener("click", () => {
    const s = +b.dataset.s, w = +b.dataset.w;
    if (!words(s)[w].text) { restoreWord(s, w); return; }
    selectWord(s, w, true);
  }));
  box.querySelectorAll("[data-seek]").forEach((b) => b.addEventListener("click", () => seek(+b.dataset.seek, true)));
  bindAltPanel();
  lastSeg = -1; lastWord = null;
  sync();
}

function selectWord(s, w, play) {
  ui.sel = { s, w };
  ui.editing = false;
  ui.readingSeg = s;
  renderSegments();
  const wd = words(s)[w];
  if (play && wd.start != null) seek(wd.start, true, wd.end + 0.05);
  else if (play) seek(segs[s].start);
  const el = $(`#w-${s}-${w}`);
  if (el) el.scrollIntoView({ block: "nearest", behavior: "smooth" });
  if (ui.tab === "n") renderReadings();
}

function altPanel(s, w) {
  const wd = words(s)[w];
  if (!wd) return "";
  const lv = level(wd.confidence);
  const lvBg = { low: "var(--orange)", medium: "var(--yellow)", high: "var(--green)", unknown: "var(--night-muted)" }[lv];
  const alts = (wd.alternatives || []).slice();
  const current = wd.text;
  if (!alts.some((a) => a.text === wd.original_text) && wd.original_text) alts.unshift({ text: wd.original_text, share: null });
  const rows = alts.length > 1 ? alts.map((a) => {
    const inUse = a.text === current;
    const label = a.text ? esc(a.text) : '<span style="font-family:var(--mono);font-size:13px;color:var(--night-muted)">(leave the word out)</span>';
    const p = a.share == null ? null : Math.round(a.share * 100);
    return `<div class="alt-row${inUse ? " in" : ""}">
      <span lang="ar" dir="rtl" class="ar" style="font-size:20px;line-height:1.6;text-align:right">${label}</span>
      <span aria-hidden="true" class="bar10"><span style="width:${p ?? 0}%;background:${inUse ? "var(--green)" : "var(--night-muted)"}"></span></span>
      <span style="font-size:13px;font-weight:700;text-align:right">${p == null ? "–" : p + "%"}</span>
      ${inUse ? '<span style="justify-self:end;padding:4px 8px;background:var(--green);color:var(--ink);font-size:11px;font-weight:700;letter-spacing:.06em">IN TRANSCRIPT</span>'
              : `<button class="dk dkbtn" type="button" data-use="${esc(a.text)}">Use this</button>`}
    </div>`;
  }).join("") : `<span style="font-size:13px;color:var(--night-muted);line-height:1.5">${result.settings.beams > 1
      ? "Every reading the beam kept agrees on this word."
      : "Greedy decoding keeps one reading, so there are no alternatives. Choose beam search on the Transcribe page to see the words the model weighed."}</span>`;
  const time = wd.start != null ? `at ${mmss(wd.start)}.${Math.floor((wd.start % 1) * 10)}` : `in sentence ${s + 1}`;
  const edit = ui.editing
    ? `<form id="edit-form" style="display:flex;gap:8px;flex-wrap:wrap" dir="rtl"><input id="edit-input" lang="ar" dir="rtl" value="${esc(current)}" style="flex:1 1 200px;min-height:40px;padding:0 10px;border:1.5px solid var(--green);background:var(--night-2);color:var(--night-ink);font-family:var(--arabic);font-size:18px"><button class="dkbtn" type="submit" style="justify-self:auto">Save</button></form>`
    : `<div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;padding-top:4px;border-top:1px solid var(--night-4)">
        <span style="font-size:12px;color:var(--night-muted)">${wd.edited ? `Corrected. The model wrote <span class="ar" lang="ar">${esc(wd.original_text)}</span>.` : "Or type your own correction."}</span>
        <span style="display:flex;gap:4px">${wd.edited ? '<button class="dk" type="button" id="undo-word" style="min-height:40px;padding:0 12px;border:0;background:transparent;color:var(--night-ink);font-size:12px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;cursor:pointer">Undo</button>' : ""}
        <button class="dk" type="button" id="edit-word" style="display:flex;align-items:center;gap:8px;min-height:40px;padding:0 12px;border:0;background:transparent;color:var(--green);font-size:12px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;cursor:pointer"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" aria-hidden="true"><path d="M4 20h4L19 9l-4-4L4 16z"/><path d="M13.5 6.5l4 4"/></svg>Edit word</button></span>
      </div>`;
  return `<div class="alt-panel" role="dialog" aria-label="Alternatives for ${esc(current)}">
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding-right:48px">
      <span style="font-size:11px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--night-muted)">Alternatives for</span>
      <span lang="ar" class="ar" style="font-size:24px;line-height:1.4;font-weight:700">${esc(current)}</span>
      ${wd.confidence == null ? "" : `<span style="padding:3px 8px;background:${lvBg};color:var(--ink);font-size:11px;font-weight:700;letter-spacing:.06em;text-transform:uppercase">${pct(wd.confidence)}% · ${lv}</span>`}
      <span style="font-size:12px;color:var(--night-muted)">${time}</span>
      <button class="dk" type="button" id="close-alt" aria-label="Close alternatives" style="position:absolute;top:12px;right:12px;width:40px;height:40px;border:1px solid var(--night-4);background:transparent;color:var(--night-ink);display:flex;align-items:center;justify-content:center;cursor:pointer">${ICON.close}</button>
    </div>
    <div style="display:flex;flex-direction:column;gap:4px">${rows}</div>
    ${edit}
  </div>`;
}

function setWord(s, w, text) {
  const wd = words(s)[w];
  wd.original_text = wd.original_text ?? wd.text;
  wd.text = text;
  wd.edited = text !== wd.original_text;
  save();
}

function restoreWord(s, w) { const wd = words(s)[w]; setWord(s, w, wd.original_text ?? wd.text); afterEdit(); }

function afterEdit() { renderSegments(); drawMarkers(); renderSubtitles(); if (ui.tab === "n") renderReadings(); }

function bindAltPanel() {
  if (!ui.sel) return;
  const { s, w } = ui.sel;
  const close = $("#close-alt");
  if (close) close.addEventListener("click", () => { ui.sel = null; renderSegments(); });
  $$("[data-use]").forEach((b) => b.addEventListener("click", () => { setWord(s, w, b.dataset.use); afterEdit(); }));
  const edit = $("#edit-word");
  if (edit) edit.addEventListener("click", () => { ui.editing = true; renderSegments(); $("#edit-input").focus(); $("#edit-input").select(); });
  const undo = $("#undo-word");
  if (undo) undo.addEventListener("click", () => restoreWord(s, w));
  const form = $("#edit-form");
  if (form) form.addEventListener("submit", (e) => {
    e.preventDefault();
    const value = $("#edit-input").value.trim().replace(/\s+/g, " ");
    ui.editing = false;
    setWord(s, w, value);
    afterEdit();
  });
}

// ---------------------------------------------------------------- subtitles + readings tabs
function renderSubtitles() {
  cues = buildCues();
  $("#tab-s").innerHTML = cues.length ? cues.map((c, i) => `<div style="display:flex;flex-direction:column;gap:4px;padding:14px 4px;border-bottom:1px solid var(--rule)">
      <button type="button" data-seek="${c.start}" style="align-self:flex-start;border:0;background:transparent;padding:0;cursor:pointer;font-size:12px;font-weight:700;font-family:var(--mono)"><span style="padding:1px 6px;background:var(--ink);color:var(--green)">${i + 1}</span> ${srtTime(c.start)} → ${srtTime(c.end)}</button>
      <span dir="rtl" lang="ar" class="ar" style="font-size:19px;line-height:1.75;white-space:pre-line">${esc(wrapTwoLines(c.text))}</span></div>`).join("")
    : '<p class="muted" style="font-size:13px">No subtitles: no speech was recognised.</p>';
  $$("#tab-s [data-seek]").forEach((b) => b.addEventListener("click", () => seek(+b.dataset.seek, true)));
}

function lcsDiff(a, b) {
  // indices of b's words that are not part of a longest common subsequence with a
  const n = a.length, m = b.length;
  const dp = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
  const keep = new Set();
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) { keep.add(j); i++; j++; } else if (dp[i + 1][j] >= dp[i][j + 1]) i++; else j++;
  }
  return b.map((_, k) => !keep.has(k));
}

function renderReadings() {
  const box = $("#tab-n");
  const s = Math.min(Math.max(0, ui.readingSeg), segs.length - 1);
  const g = segs[s];
  if (!g) { box.innerHTML = '<p class="muted">No sentences.</p>'; return; }
  const current = visibleWords(g).map((w) => w.text);
  const readings = g.readings || [];
  const nav = `<div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:6px">
      <span class="display" style="font-size:22px;font-weight:800">Sentence ${s + 1} · ${mmss2(g.start)} – ${mmss2(g.end)}</span>
      <span style="display:flex;gap:6px"><button class="sq sqbtn" type="button" id="prev-seg" aria-label="Previous sentence" ${s === 0 ? "disabled" : ""}>←</button><button class="sq sqbtn" type="button" id="next-seg" aria-label="Next sentence" ${s >= segs.length - 1 ? "disabled" : ""}>→</button></span>
    </div>`;
  let list;
  if (readings.length < 2) {
    list = `<div class="notice">${result.settings.beams > 1
      ? "Every reading the beam kept for this sentence is the same text."
      : "Greedy decoding keeps one reading per sentence. Choose beam search on the Transcribe page to see the readings the model weighed, with their share of the probability."}</div>`;
  } else {
    list = readings.map((r, k) => {
      const toks = r.text.split(" ").filter(Boolean);
      const diff = lcsDiff(current, toks);
      const chosen = r.text === current.join(" ");
      return `<div class="reading${chosen ? " chosen" : ""}">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
          <span class="display" style="font-size:22px">#${k + 1}</span>
          <span style="font-size:12px;color:var(--muted)">${Math.round(r.share * 100)}% of the beam's probability${r.confidence != null ? ` · confidence ${pct(r.confidence)}%` : ""}${r.lm_logprob != null ? ` · LM log-prob ${r.lm_logprob.toFixed(1)}` : ""}</span>
          <span style="flex:1"></span>
          ${chosen ? '<span style="padding:4px 8px;background:var(--ink);color:var(--green);font-size:11px;font-weight:700;letter-spacing:.06em">IN TRANSCRIPT</span>'
                   : `<button class="sq" type="button" data-reading="${k}" style="min-height:36px;padding:0 14px;border:1.5px solid var(--ink);background:transparent;color:var(--ink);font-size:12px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;cursor:pointer">Use this</button>`}
        </div>
        <p dir="rtl" lang="ar">${toks.map((t, i) => `<span${diff[i] ? ' class="diff"' : ' style="padding:0 3px"'}>${esc(t)}</span>`).join("")}</p>
      </div>`;
    }).join("") + '<span style="font-size:12px;color:var(--muted)">Words that differ from the transcript are highlighted. Shares come from the decoder\'s scores (plus the LM when it is on).</span>';
  }
  box.innerHTML = nav + list;
  const prev = $("#prev-seg"), next = $("#next-seg");
  prev && prev.addEventListener("click", () => { ui.readingSeg = s - 1; renderReadings(); });
  next && next.addEventListener("click", () => { ui.readingSeg = s + 1; renderReadings(); });
  $$("[data-reading]").forEach((b) => b.addEventListener("click", () => useReading(s, readings[+b.dataset.reading].text)));
}

function useReading(s, text) {
  const g = segs[s];
  const toks = text.split(" ").filter(Boolean);
  const ws = g.words || [];
  if (toks.length === ws.length) {
    toks.forEach((t, i) => { if (ws[i].text !== t) { ws[i].original_text = ws[i].original_text ?? ws[i].text; ws[i].text = t; ws[i].edited = t !== ws[i].original_text; } });
  } else {
    // Different length: spread the words evenly over the sentence (no word timings for this reading).
    const span = g.end - g.start;
    g.words = toks.map((t, i) => ({ text: t, original_text: null, edited: true, confidence: null,
      ...(hasTimes() ? { start: +(g.start + span * i / toks.length).toFixed(3), end: +(g.start + span * (i + 1) / toks.length).toFixed(3) } : {}) }));
  }
  save();
  afterEdit();
}

// ---------------------------------------------------------------- tabs, search, exports
function showTab(tab) {
  ui.tab = tab;
  $$("[data-tab]").forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === tab));
  $("#tab-t").hidden = tab !== "t";
  $("#tab-s").hidden = tab !== "s";
  $("#tab-n").hidden = tab !== "n";
  if (tab === "n") renderReadings();
}

function exportSegments() {
  return segs.map((g) => ({
    start: g.start, end: g.end, text: segmentText({ ...g, words: visibleWords(g) }), confidence: g.confidence,
    words: visibleWords(g).map((w) => ({ text: w.text, ...(w.start != null ? { start: w.start, end: w.end } : {}),
      confidence: w.edited ? null : w.confidence, ...(w.edited ? { corrected: true, model_text: w.original_text } : {}) })),
    readings: g.readings || [],
  }));
}

async function doExport(fmt) {
  $("#export-error").hidden = true;
  try {
    const { waveform, low_confidence, segments, ...meta } = result;
    const res = await api(`/api/export/${fmt}`, { json: { name: job.name, segments: exportSegments(), result: fmt === "json" ? meta : null }, raw: true });
    const stem = job.name.replace(/\.[^.]+$/, "");
    download(await res.blob(), `${stem}.${fmt}`);
  } catch (err) {
    $("#export-error").textContent = `Export failed: ${err.message}`;
    $("#export-error").hidden = false;
  }
}

async function burn() {
  const btn = $("#burn");
  if (btn.classList.contains("busy")) return;
  btn.classList.add("busy");
  $("#burn-label").innerHTML = '<span class="spinner"></span> Rendering the video with subtitles…';
  $("#export-error").hidden = true;
  try {
    const res = await api(`/api/jobs/${id}/burn`, { json: { segments: exportSegments() }, raw: true });
    download(await res.blob(), `${job.name.replace(/\.[^.]+$/, "")}_subtitled.mp4`);
  } catch (err) {
    $("#export-error").textContent = `Could not render the video: ${err.message}`;
    $("#export-error").hidden = false;
  } finally {
    btn.classList.remove("busy");
    $("#burn-label").textContent = "Download video with burned-in subtitles (MP4)";
  }
}

function bindTranscriptTools() {
  $$("[data-tab]").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
  $("#conf-toggle").addEventListener("click", () => {
    ui.conf = !ui.conf;
    $("#conf-toggle").setAttribute("aria-pressed", ui.conf);
    $("#conf-toggle").style.background = ui.conf ? "var(--orange-soft)" : "transparent";
    $("#segments").classList.toggle("no-conf", !ui.conf);
  });
  $("#tr-search").addEventListener("input", (e) => {
    ui.search = e.target.value.trim();
    $$("#segments .word").forEach((b) => b.classList.toggle("hit", !!ui.search && b.textContent.includes(ui.search)));
  });
  $("#copy").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(fullText()); $("#copy").innerHTML = ICON.check; setTimeout(() => { $("#copy").innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" aria-hidden="true"><rect x="9" y="9" width="11" height="11"/><path d="M5 15V4h11"/></svg>'; }, 1200); } catch (e) { /* clipboard blocked */ }
  });
  $$("[data-fmt]").forEach((b) => b.addEventListener("click", () => doExport(b.dataset.fmt)));
  $("#burn").hidden = result.kind !== "video";
  $("#burn").addEventListener("click", burn);
  if (!hasTimes()) $("#legend-note").textContent = "Sentence timestamps only (chosen on the Transcribe page). Click any word to see other readings or correct it.";
}

// ---------------------------------------------------------------- start
async function main() {
  if (!id) throw new Error("No transcription selected. Start one on the Transcribe page.");
  info = await getInfo();
  LOW = info.confidence_thresholds.low; MID = info.confidence_thresholds.medium;
  job = await api(`/api/jobs/${id}`);
  if (job.status !== "done") {
    $("#loading-title").textContent = job.name;
    job = await waitForJob(id, (j) => {
      $("#loading-bar").style.width = `${Math.round(j.progress * 100)}%`;
      $("#loading-stage").textContent = j.stage;
    });
  }
  result = job.result;
  const saved = JSON.parse(sessionStorage.getItem(EDITS_KEY) || "null");
  segs = saved || JSON.parse(JSON.stringify(result.segments));
  rememberResult(job);
  $("#loading").hidden = true;
  $("#content").hidden = false;
  cues = buildCues();
  renderHeader();
  setupPlayer();
  renderSegments();
  renderSubtitles();
  bindTranscriptTools();
}

main().catch((err) => {
  $("#loading-title").textContent = "Not available";
  $("#loading-error").textContent = err.message;
  $("#loading-error").hidden = false;
});
