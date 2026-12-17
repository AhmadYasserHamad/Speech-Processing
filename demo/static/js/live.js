// Live page: stream the microphone to /ws/live as 16 kHz 16-bit PCM; show final + partial text.
import { $, $$, ICON, esc, getInfo, isGpu, loadSettings, mmss2, renderChrome, waitForJob } from "./common.js";

renderChrome("/live");

const TARGET_SR = 16000;
const WORKLET = `class Capture extends AudioWorkletProcessor {
  process(inputs) { const ch = inputs[0] && inputs[0][0]; if (ch) this.port.postMessage(ch.slice(0)); return true; }
}
registerProcessor("capture", Capture);`;

const st = { ws: null, ctx: null, stream: null, node: null, running: false, paused: false, ready: false,
             pending: [], finals: [], partial: "", interval: 1, showProgress: true, elapsed: 0, lastTick: 0,
             levels: [], timer: null, stopping: false };
let info;

function setState(label, dot) {
  $("#rec-state").textContent = label;
  $("#rec-dot").style.background = dot;
  $("#rec-dot").style.animation = label === "RECORDING" ? "blink 1s steps(1) infinite" : "none";
  $("#rec-tag").style.background = label === "RECORDING" ? "var(--orange)" : "var(--night-3)";
  $("#rec-tag").style.color = label === "RECORDING" ? "var(--ink)" : "var(--night-ink)";
}

function renderButton() {
  const btn = $("#main-btn");
  if (!st.running) {
    btn.innerHTML = '<svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" aria-hidden="true"><rect x="9" y="3" width="6" height="12"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg>';
    btn.setAttribute("aria-label", "Start");
  } else if (st.paused) {
    btn.innerHTML = '<svg width="40" height="40" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5v14l12-7z" fill="currentColor"/></svg>';
    btn.setAttribute("aria-label", "Resume");
  } else {
    btn.innerHTML = '<svg width="40" height="40" viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="5" width="4.5" height="14" fill="currentColor"/><rect x="13.5" y="5" width="4.5" height="14" fill="currentColor"/></svg>';
    btn.setAttribute("aria-label", "Pause");
  }
  $("#stop").disabled = !st.running || st.stopping;
  $("#discard").disabled = !st.running || st.stopping;
}

function renderText() {
  const words = st.finals.join(" ").split(" ").filter(Boolean).length + (st.showProgress ? st.partial.split(" ").filter(Boolean).length : 0);
  $("#word-count").textContent = words;
  const finals = st.finals.map((t) => `<span class="final">${esc(t)}</span>`).join(" ");
  const partial = st.showProgress && st.partial ? ` <span class="partial">${esc(st.partial)}</span>` : "";
  $("#live-text").innerHTML = (finals + partial) + (st.running && !st.paused ? '<span class="caret" aria-hidden="true"></span>' : "");
  if (!finals && !partial && !st.running) $("#live-text").innerHTML = '<span class="muted" dir="ltr" style="font-size:18px;font-family:var(--mono)">Your words will appear here.</span>';
}

function drawBars() {
  const canvas = $("#bars");
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const n = Math.floor(w / 9);
  const lv = st.levels.slice(-n);
  for (let i = 0; i < n; i++) {
    const v = lv[i - (n - lv.length)] ?? 0;
    const bh = Math.max(4, Math.min(1, v * 6) * h);
    ctx.fillStyle = i % 11 === 5 ? "#F4F4F0" : "#5CFF85";
    ctx.fillRect(i * 9, (h - bh) / 2, 6, bh);
  }
}

function renderLevel(rms) {
  const n = 24, on = Math.min(n, Math.round(Math.min(1, rms * 8) * n));
  $("#level").innerHTML = Array.from({ length: n }, (_, i) => `<span class="${i < on ? (i > 20 ? "hot" : "on") : ""}"></span>`).join("");
  const tag = $("#level-tag");
  if (!st.running) { tag.textContent = "–"; tag.style.background = "var(--paper)"; return; }
  const label = rms < 0.01 ? "QUIET" : rms > 0.3 ? "LOUD" : "GOOD";
  tag.textContent = label;
  tag.style.background = label === "GOOD" ? "var(--green)" : "var(--yellow)";
}

function downsample(input, rate) {
  if (rate === TARGET_SR) return input;
  const ratio = rate / TARGET_SR, n = Math.floor(input.length / ratio), out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = Math.floor(i * ratio), b = Math.min(input.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    for (let k = a; k < b; k++) sum += input[k];
    out[i] = sum / Math.max(1, b - a);
  }
  return out;
}

function sendAudio(frames) {
  const pcm = new Int16Array(frames.length);
  for (let i = 0; i < frames.length; i++) pcm[i] = Math.max(-1, Math.min(1, frames[i])) * 0x7fff;
  if (st.ws && st.ws.readyState === 1) st.ws.send(pcm.buffer);
}

let buffer = [];
function onFrame(e) {
  const chunk = e.data;
  let sum = 0;
  for (let i = 0; i < chunk.length; i++) sum += chunk[i] * chunk[i];
  const rms = Math.sqrt(sum / chunk.length);
  st.levels.push(st.paused ? 0 : rms);
  if (st.levels.length > 400) st.levels.splice(0, 200);
  if (!st.ready || st.paused || st.stopping) return;
  buffer.push(downsample(chunk, st.ctx.sampleRate));
  const total = buffer.reduce((a, b) => a + b.length, 0);
  if (total >= TARGET_SR / 10) {
    const out = new Float32Array(total);
    let o = 0;
    for (const b of buffer) { out.set(b, o); o += b.length; }
    buffer = [];
    sendAudio(out);
  }
}

function loop() {
  if (!st.running) return;
  const now = performance.now();
  if (!st.paused && st.ready) st.elapsed += (now - st.lastTick) / 1000;
  st.lastTick = now;
  $("#clock").textContent = mmss2(st.elapsed);
  drawBars();
  renderLevel(st.levels[st.levels.length - 1] || 0);
  requestAnimationFrame(loop);
}

async function start() {
  $("#live-error").hidden = true;
  if (!navigator.mediaDevices || !window.AudioWorkletNode) {
    showError("Live mode needs a browser with microphone access over HTTPS or on localhost.");
    return;
  }
  try {
    const deviceId = $("#mic").value;
    st.stream = await navigator.mediaDevices.getUserMedia({ audio: { deviceId: deviceId ? { exact: deviceId } : undefined, channelCount: 1, echoCancellation: true, noiseSuppression: true } });
  } catch (err) {
    showError(`The microphone could not be opened (${err.message}). Allow microphone access for this page and try again.`);
    return;
  }
  listMics();
  const track = st.stream.getAudioTracks()[0];
  $("#mic-name").textContent = `${track.label || "Microphone"} · 16 kHz`;
  st.ctx = new AudioContext();
  await st.ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" })));
  const source = st.ctx.createMediaStreamSource(st.stream);
  st.node = new AudioWorkletNode(st.ctx, "capture");
  st.node.port.onmessage = onFrame;
  source.connect(st.node);
  Object.assign(st, { running: true, paused: false, ready: false, finals: [], partial: "", elapsed: 0, lastTick: performance.now(), stopping: false });
  buffer = [];
  openSocket();
  setState("CONNECTING", "var(--yellow)");
  $("#hint").textContent = "Loading the model…";
  $("#onair").textContent = "ON AIR";
  renderButton();
  renderText();
  loop();
}

function openSocket() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/live`);
  st.ws = ws;
  st.connected = false;
  ws.onopen = () => {
    st.connected = true;
    const settings = { ...loadSettings(info), model: $("#live-model").value };
    ws.send(JSON.stringify({ type: "start", settings, interval: st.interval }));
  };
  ws.onmessage = async (e) => {
    const msg = JSON.parse(e.data);
    if (msg.type === "ready") {
      st.ready = true;
      setState("RECORDING", "var(--ink)");
      $("#hint").textContent = "Listening. Speak in Arabic.";
    } else if (msg.type === "partial") {
      st.partial = msg.text || "";
      renderText();
    } else if (msg.type === "final") {
      st.finals.push(msg.segment.text);
      st.partial = "";
      renderText();
    } else if (msg.type === "limit") {
      $("#hint").textContent = "Two minutes reached: opening the transcript.";
      stop();
    } else if (msg.type === "job") {
      $("#hint").innerHTML = '<span class="spinner"></span> Transcribing the whole recording with your Transcribe settings…';
      try {
        await waitForJob(msg.id, (j) => { $("#hint").innerHTML = `<span class="spinner"></span> ${esc(j.stage)} · ${Math.round(j.progress * 100)}%`; });
        location.href = `/result?id=${msg.id}`;
      } catch (err) { showError(err.message); }
    } else if (msg.type === "error") {
      showError(msg.message);
    }
  };
  ws.onclose = () => {
    if (!st.running || st.stopping) return;
    showError(st.connected
      ? "The connection to the server closed."
      : "The server refused the live connection. If you started it yourself, install the demo extras (pip install -e \".[demo]\") and restart it.");
    teardown();
  };
}

function teardown() {
  st.running = false;
  st.ready = false;
  if (st.node) st.node.port.onmessage = null;
  if (st.stream) st.stream.getTracks().forEach((t) => t.stop());
  if (st.ctx) st.ctx.close();
  st.ctx = st.stream = st.node = null;
  setState("READY", "var(--night-muted)");
  renderButton();
  renderText();
  renderLevel(0);
}

function stop() {
  if (!st.running || st.stopping) return;
  st.stopping = true;
  if (buffer.length) {
    const total = buffer.reduce((a, b) => a + b.length, 0), out = new Float32Array(total);
    let o = 0;
    for (const b of buffer) { out.set(b, o); o += b.length; }
    buffer = [];
    sendAudio(out);
  }
  if (st.ws && st.ws.readyState === 1) st.ws.send(JSON.stringify({ type: "stop" }));
  setState("FINISHING", "var(--green)");
  $("#hint").innerHTML = '<span class="spinner"></span> Finishing the last sentence…';
  if (st.stream) st.stream.getTracks().forEach((t) => t.stop());
  st.paused = true;
  renderButton();
}

function discard() {
  if (st.ws && st.ws.readyState === 1) st.ws.send(JSON.stringify({ type: "discard" }));
  st.stopping = true;
  if (st.ws) st.ws.close();
  st.finals = []; st.partial = ""; st.elapsed = 0;
  teardown();
  st.stopping = false;
  $("#clock").textContent = "00:00";
  $("#hint").textContent = "Press to start. Speak in Arabic.";
  renderText();
}

function showError(message) {
  $("#live-error").textContent = message;
  $("#live-error").hidden = false;
}

async function listMics() {
  if (!navigator.mediaDevices) return;
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "audioinput" && d.deviceId && d.deviceId !== "default");
  const sel = $("#mic"), cur = sel.value;
  sel.innerHTML = '<option value="">Default microphone</option>' + devices.map((d, i) => `<option value="${esc(d.deviceId)}">${esc(d.label || `Microphone ${i + 1}`)}</option>`).join("");
  sel.value = cur;
}

async function main() {
  info = await getInfo();
  $("#live-model").innerHTML = info.models.map((m) => `<option value="${esc(m.key)}">${esc(m.label)}</option>`).join("");
  $("#live-model").value = loadSettings(info).model;
  if (!isGpu(info)) {
    $("#cpu-note").hidden = false;
    $("#cpu-note").textContent = "This server runs on a CPU, where each update takes several seconds, so the text lags behind your voice. Live mode is meant for a GPU (the Colab notebook). Use 2 s updates here.";
    st.interval = 2;
    $$("#interval button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.every === "2"));
  }
  $("#every-chip").textContent = `UPDATES EVERY ${st.interval} S`;
  $$("#interval button").forEach((b) => b.addEventListener("click", () => {
    st.interval = Number(b.dataset.every);
    $$("#interval button").forEach((x) => x.setAttribute("aria-pressed", x === b));
    $("#every-chip").textContent = `UPDATES EVERY ${b.dataset.every} S`;
    if (st.ws && st.ws.readyState === 1) st.ws.send(JSON.stringify({ type: "interval", value: st.interval }));
  }));
  $("#sw-progress").addEventListener("click", () => {
    st.showProgress = !st.showProgress;
    $("#sw-progress").setAttribute("aria-checked", st.showProgress);
    renderText();
  });
  $("#main-btn").addEventListener("click", () => {
    if (!st.running) start();
    else { st.paused = !st.paused; $("#hint").textContent = st.paused ? "Paused. Press to continue." : "Listening. Speak in Arabic."; setState(st.paused ? "PAUSED" : "RECORDING", st.paused ? "var(--yellow)" : "var(--ink)"); renderButton(); renderText(); }
  });
  $("#stop").addEventListener("click", stop);
  $("#discard").addEventListener("click", discard);
  renderButton();
  renderText();
  renderLevel(0);
  drawBars();
  listMics();
}

main().catch((err) => showError(`Could not reach the server: ${err.message}`));
