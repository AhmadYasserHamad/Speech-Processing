// Landing page: the example panels show real output (samples/showcase.json, written by
// scripts/make_demo_samples.py) and the real test-set WER (/api/results).
import { $, $$, ICON, api, esc, renderChrome } from "./common.js";

renderChrome("landing");
$$(".arr").forEach((s) => { s.outerHTML = ICON.arrow; });

// Animated equaliser bars (as in the design).
$("#eq").innerHTML = Array.from({ length: 56 }, (_, i) => {
  const a = 0.25 + 0.75 * Math.abs(Math.sin(i * 0.55) * 0.65 + Math.sin(i * 0.19 + 0.6) * 0.35);
  const h = Math.max(10, Math.round(a * 150));
  return `<span style="flex:1 1 0;height:${h}px;background:${i % 11 === 0 ? "#F4F4F0" : "#5CFF85"};transform-origin:center;animation:eq ${(0.8 + (i % 6) * 0.12).toFixed(2)}s ease-in-out ${(((i * 29) % 100) / 100).toFixed(2)}s infinite"></span>`;
}).join("");

async function showcase() {
  let data;
  try {
    const res = await fetch("/samples/showcase.json");
    data = res.ok ? await res.json() : null;
  } catch (e) { data = null; }
  if (!data) {
    $("#json-word").textContent = '{\n  "word": "…",\n  "start": 0.0,\n  "end": 0.0,\n  "confidence": 0.0,\n  "alternatives": []\n}';
    $("#json-note").textContent = "One word of a transcript, as it lands in the JSON export.";
    $("#plan-b-note").textContent = "Beam search keeps up to five readings; click a word to swap in another.";
    return;
  }
  const words = data.sentence.split(" ");
  const hl = data.word_index;
  $("#hero-words").innerHTML = words.map((w, i) => i === hl
    ? `<span style="padding:0 10px;background:var(--green);color:var(--ink);transform:rotate(-2deg)">${esc(w)}</span>`
    : `<span>${esc(w)}</span>`).join("") + '<span aria-hidden="true" style="width:4px;height:34px;background:var(--green);animation:blink 1s steps(1) infinite"></span>';
  $("#live-tile-text").textContent = words.slice(0, 3).join(" ");
  const w = data.word;
  const ar = (t) => `<span lang="ar" class="ar" style="font-size:16px">${esc(t)}</span>`;
  const conf = w.confidence < 0.7 ? `<span style="padding:1px 5px;background:var(--orange)">${w.confidence.toFixed(2)}</span>` : w.confidence.toFixed(2);
  const alts = (w.alternatives || []).filter((a) => a.text !== w.text).map((a) => `    "${ar(a.text || "")}"`).join(",\n");
  $("#json-word").innerHTML = `{\n  "word": "${ar(w.text)}",\n  "start": ${w.start.toFixed(2)},\n  "end": ${w.end.toFixed(2)},\n  "confidence": ${conf},\n  "alternatives": [\n${alts}\n  ]\n}`;
  $("#json-pos").textContent = `Word ${hl + 1} / ${words.length}`;
  $("#json-note").textContent = `A real word from ${data.model}'s transcript of the "${data.sample}" sample, as it lands in the JSON export.`;
  const colors = ["var(--orange)", "var(--green)", "var(--night-muted)"];
  $("#plan-b").innerHTML = (w.alternatives || []).slice(0, 3).map((a, i) => `<span class="plan"><span lang="ar" class="ar" style="font-size:22px;text-align:right">${esc(a.text || "—")}</span><span style="height:10px;background:var(--night-4)"><span style="display:block;width:${Math.round(a.share * 100)}%;height:100%;background:${colors[i]}"></span></span><span style="font-size:13px;text-align:right">${Math.round(a.share * 100)}%</span></span>`).join("");
  $("#plan-b-note").textContent = "Shares of the beam search's readings for this word, from the same transcript.";
}

async function testSetWer() {
  const tables = await api("/api/results");
  const e2 = tables.find((t) => t.model === "e2") || tables[0];
  const msa = e2 && e2.rows.find((r) => r.key === "msa");
  if (!msa) return;
  $("#wer-big").textContent = `${msa.wer.toFixed(1)}%`;
  $("#wer-note").textContent = `E2's word error rate on the Common Voice 16.1 MSA test set (${msa.utterances.toLocaleString("en")} utterances, light normalisation). The dialects are harder: 70–92%.`;
  const chip = (k, label, v, style) => `<span style="display:flex;align-items:center;gap:8px;padding:6px 10px;border:1.5px solid var(--ink);${style}"><span style="font-size:11px;font-weight:700">${k}</span><span style="font-size:14px">${label} ${v.toFixed(1)}%</span></span>`;
  $("#wer-chips").innerHTML = chip("S", "substitutions", msa.sub_pct, "background:var(--orange)") +
    chip("D", "deletions", msa.del_pct, "background:var(--ink);color:var(--paper)") +
    chip("I", "insertions", msa.ins_pct, "background:var(--paper)");
}

showcase();
testSetWer().catch(() => {});
