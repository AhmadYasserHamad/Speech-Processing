// Evaluate page: WER/CER and word alignment against a reference; our test-set results.
import { $, $$, ICON, api, esc, getInfo, mmss2, recentResults, renderChrome } from "./common.js";

renderChrome("/evaluate");

const OPTIONS = [
  ["remove_diacritics", "Remove diacritics", "مَرْحَبًا ← مرحبا"],
  ["unify_alef", "Unify alef forms", "أ إ آ ← ا"],
  ["taa_marbuta_to_ha", "Taa marbuta to haa", "ة ← ه"],
  ["alef_maqsura_to_ya", "Alef maqsura to yaa", "ى ← ي"],
  ["remove_punctuation", "Remove punctuation", "، . ؟"],
];
const PRESETS = {
  raw: { remove_diacritics: false, remove_punctuation: false, unify_alef: false, taa_marbuta_to_ha: false, alef_maqsura_to_ya: false },
  light: { remove_diacritics: true, remove_punctuation: true, unify_alef: false, taa_marbuta_to_ha: false, alef_maqsura_to_ya: false },
  strict: { remove_diacritics: true, remove_punctuation: true, unify_alef: true, taa_marbuta_to_ha: true, alef_maqsura_to_ya: true },
};
let options = { ...PRESETS.light };
let info, timer = null, results = [];

function renderOptions() {
  $("#norms").innerHTML = OPTIONS.map(([key, label, example]) => `
    <label class="norm${options[key] ? " on" : ""}"><input type="checkbox" data-opt="${key}"${options[key] ? " checked" : ""}>
      <span>${label} <span lang="ar" dir="rtl" class="ar" style="font-size:15px;margin-inline-start:6px">${example}</span></span></label>`).join("");
  $$("[data-opt]").forEach((cb) => cb.addEventListener("change", () => { options[cb.dataset.opt] = cb.checked; renderOptions(); schedule(); }));
  const preset = Object.entries(PRESETS).find(([, p]) => Object.keys(p).every((k) => p[k] === options[k]));
  $$("[data-preset]").forEach((b) => b.setAttribute("aria-pressed", preset && preset[0] === b.dataset.preset ? "true" : "false"));
}

function sourceOptions() {
  const recent = recentResults();
  const opts = ['<option value="">Paste your own text</option>'];
  recent.forEach((r) => {
    opts.push(`<option value="${esc(r.id)}|all">${esc(r.name)} · whole transcript</option>`);
    if (r.segments.length > 1) r.segments.forEach((s, i) => opts.push(`<option value="${esc(r.id)}|${i}">${esc(r.name)} · sentence ${i + 1} (${mmss2(s.start)} – ${mmss2(s.end)})</option>`));
  });
  $("#source").innerHTML = opts.join("");
  return recent;
}

function pickSource(value) {
  if (!value) return;
  const [rid, part] = value.split("|");
  const r = recentResults().find((x) => x.id === rid);
  if (!r) return;
  $("#hyp").value = part === "all" ? r.segments.map((s) => s.text).filter(Boolean).join(" ") : (r.segments[+part] || {}).text || "";
  // A bundled sample comes with its reference transcript.
  const sample = (info.samples || []).find((s) => s.file === r.name);
  if (sample && sample.reference) {
    const ref = part === "all" ? sample.reference : null;
    if (ref) { $("#ref").value = ref; $("#ref-note").hidden = false; $("#ref-note").textContent = `Reference: ${sample.source} transcripts of the clips in this sample.`; }
  }
  schedule();
}

function schedule() { clearTimeout(timer); timer = setTimeout(compute, 400); }

async function compute() {
  const hypothesis = $("#hyp").value, reference = $("#ref").value;
  $("#eval-error").hidden = true;
  if (!reference.trim()) { showEmpty("Add a reference to score against."); return; }
  try {
    render(await api("/api/evaluate", { json: { hypothesis, reference, options } }));
  } catch (err) {
    $("#eval-error").textContent = err.message;
    $("#eval-error").hidden = false;
  }
}

function showEmpty(note) {
  $("#wer").textContent = "–"; $("#cer").textContent = "–";
  $("#wer-note").textContent = note; $("#cer-note").textContent = "";
  ["c", "s", "d", "i"].forEach((k) => { $(`#n-${k}`).textContent = "–"; });
  $("#mix").innerHTML = ""; $("#alignment").innerHTML = ""; $("#formula").textContent = "= (S + D + I) / N";
}

function fmt(x) { return x == null ? "–" : `${x < 10 ? x.toFixed(1) : x.toFixed(1)}%`; }

function render(r) {
  const w = r.words;
  $("#wer").textContent = fmt(r.wer);
  $("#cer").textContent = fmt(r.cer);
  $("#wer-note").textContent = `${w.errors} error${w.errors === 1 ? "" : "s"} in ${w.reference} reference words`;
  $("#cer-note").textContent = `${r.chars.errors} edits in ${r.chars.reference} characters`;
  $("#n-c").textContent = w.correct; $("#n-s").textContent = w.substitutions;
  $("#n-d").textContent = w.deletions; $("#n-i").textContent = w.insertions;
  const total = w.correct + w.substitutions + w.deletions + w.insertions || 1;
  $("#mix").innerHTML = [[w.correct, "var(--green)"], [w.substitutions, "var(--orange)"], [w.deletions, "var(--ink)"], [w.insertions, "var(--violet)"]]
    .filter(([n]) => n).map(([n, c]) => `<span style="width:${100 * n / total}%;background:${c};border-left:1.5px solid var(--ink)"></span>`).join("");
  $("#formula").textContent = `= (${w.substitutions} + ${w.deletions} + ${w.insertions}) / ${w.reference} = ${fmt(r.wer)}`;
  $("#alignment").innerHTML = r.alignment.map((a) => {
    if (a.op === "equal") return `<span class="al">${esc(a.ref)}</span>`;
    if (a.op === "substitute") return `<span class="al s"><span class="top"><span class="tag1">S</span>${esc(a.ref)}</span><span>${esc(a.hyp)}</span></span>`;
    if (a.op === "delete") return `<span class="al d"><span class="top"><span class="tag1">D</span>${esc(a.ref)}</span><span>—</span></span>`;
    return `<span class="al i"><span class="top"><span class="tag1">I</span>—</span><span>${esc(a.hyp)}</span></span>`;
  }).join("") || '<span class="muted" dir="ltr" style="font-size:13px">Nothing to align.</span>';
}

// ---------------------------------------------------------------- test-set table
function renderResults(model) {
  const table = results.find((t) => t.model === model) || results[0];
  $$("#model-tabs button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.model === (table && table.model) ? "true" : "false"));
  if (!table) { $("#rt-body").innerHTML = '<tr><td colspan="6">No results found in results/.</td></tr>'; $("#rt-foot").innerHTML = ""; return; }
  const n = (x, d = 1) => (x == null ? "–" : Number(x).toFixed(d));
  $("#rt-body").innerHTML = table.rows.map((r) => `<tr><td style="font-weight:700">${esc(r.test_set)}</td><td>${esc(r.variety)}</td><td class="num">${n(r.hours, 1)}</td><td class="num">${(r.utterances || 0).toLocaleString("en")}</td><td class="num" style="font-weight:700">${n(r.wer, 2)}</td><td class="num">${n(r.cer, 2)}</td></tr>`).join("");
  const t = table.total;
  $("#rt-foot").innerHTML = `<tr><td>${esc(t.test_set)}</td><td></td><td class="num">${n(t.hours, 1)}</td><td class="num">${(t.utterances || 0).toLocaleString("en")}</td><td class="num">${n(t.wer, 2)}</td><td class="num">${n(t.cer, 2)}</td></tr>`;
}

async function loadResults() {
  results = await api("/api/results");
  const labels = Object.fromEntries(info.models.map((m) => [m.key, m.label]));
  $("#model-tabs").innerHTML = results.map((t) => `<button type="button" data-model="${esc(t.model)}" aria-pressed="false">${esc(labels[t.model] || t.model.toUpperCase())}</button>`).join("");
  $$("#model-tabs button").forEach((b) => b.addEventListener("click", () => renderResults(b.dataset.model)));
  renderResults(results.length ? results[0].model : null);
}

async function main() {
  info = await getInfo();
  renderOptions();
  $$("[data-preset]").forEach((b) => b.addEventListener("click", () => { options = { ...PRESETS[b.dataset.preset] }; renderOptions(); schedule(); }));
  $("#compute").querySelector("span").innerHTML = ICON.arrow;
  $("#compute").addEventListener("click", compute);
  $("#hyp").addEventListener("input", schedule);
  $("#ref").addEventListener("input", () => { $("#ref-note").hidden = true; schedule(); });
  $("#ref-file").addEventListener("change", async (e) => {
    const f = e.target.files[0];
    if (f) { $("#ref").value = (await f.text()).trim(); schedule(); }
  });
  sourceOptions();
  $("#source").addEventListener("change", (e) => pickSource(e.target.value));
  const id = new URLSearchParams(location.search).get("id");
  if (id && recentResults().some((r) => r.id === id)) { $("#source").value = `${id}|all`; pickSource(`${id}|all`); }
  showEmpty("Add a reference to score against.");
  loadResults().catch(() => {});
}

main();
