let D, ci = 0, mode = "ours", wdOn = false;
const num = c => (c.label.match(/case (\d+) of/) || [])[1] || "?";
function readHash() { const h = new URLSearchParams(location.hash.slice(1)); const k = D.cases.findIndex(c => num(c) === h.get("case")); if (k >= 0) ci = k; if (["base", "v2", "ours"].includes(h.get("model"))) mode = h.get("model"); wdOn = h.get("wd") === "1"; }
function writeHash() { const h = `#case=${num(D.cases[ci])}&model=${mode}${wdOn ? "&wd=1" : ""}`; if (location.hash === h) return; if (location.hash) history.pushState(null, "", h); else history.replaceState(null, "", h); }
const $ = s => document.querySelector(s), esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const words = s => new Set(String(s).toLowerCase().replace(/[^a-z0-9 ]/g," ").split(/\s+/).filter(w => w.length > 3 && !D.generic.includes(w)));
function render() {
  const c = D.cases[ci], w = wdOn && c.wdrun, o = w ? w[mode] : c[mode];
  document.querySelectorAll(".wdsw button").forEach(b => { const on = (b.dataset.w === "1") === !!wdOn; b.classList.toggle("on", on); b.setAttribute("aria-selected", on); });
  $("#caseMeta").textContent = c.label; $("#cc").textContent = c.cc; $("#hx").textContent = c.hx; $("#truth").textContent = c.truth;
  document.querySelectorAll(".switch button").forEach(b => { b.classList.toggle("on", b.dataset.m === mode); b.setAttribute("aria-selected", b.dataset.m === mode); });
  $("#caseNote").textContent = c.note || ""; $("#caseNote").style.display = c.note ? "" : "none";
  document.querySelectorAll(".cases button").forEach((b, i) => { b.classList.toggle("on", i === ci); b.setAttribute("aria-current", i === ci); });
  writeHash();
  if (!o) { $("#diff").innerHTML = '<li class="empty">No usable answer.</li>'; return; }
  const facts = Object.fromEntries((o.facts || []).map(f => [f.id, f.text])), tw = words(c.truth);
  let hitDone = false;
  $("#diff").innerHTML = o.differential.map((d, i) => {
    const hit = o.rank != null ? i === o.rank - 1 : (!hitDone && [...words(d.name)].some(w => tw.has(w))); if (hit) hitDone = true;
    const fl = (d.facts || []).map(f => facts[f] || f).slice(0, 4);
    return `<li class="${hit ? "hit" : ""}"><div class="row"><span class="nm">${esc(d.name)}</span>${d.working ? '<span class="wk">working dx</span>' : ""}<span class="code">${esc(d.icd10 || "no code")}</span><span class="pct">${d.likelihood}%</span></div>
      <div class="bar"><i style="width:${Math.min(100, d.likelihood)}%"></i></div>
      ${fl.length ? `<div class="facts">For: ${fl.map(esc).join(" · ")}</div>` : ""}${d.against ? `<div class="against">Against: ${esc(d.against)}</div>` : ""}</li>`;
  }).join("") + (o.problems && o.problems.length ? `<li class="bad">Format problems the Second Opinion would hit: ${o.problems.length} (e.g. ${esc(o.problems[0])})</li>` : "");
  const rf = o.redFlags || [];
  $("#flags").innerHTML = !rf.length ? '<li class="empty">None given.</li>' : rf.every(f => String(f).length === 1) ? `<li class="empty">The model gave a plain string instead of a list, and the starter harness kept its first letters: ${rf.map(esc).join(", ")}.</li>` : rf.map(f => `<li>${esc(f)}</li>`).join("");
  $("#anchCard").style.display = w ? "" : "none";
  if (w) $("#wdGiven").innerHTML = `Doctor's working diagnosis given: <b>${esc(w.wd)}</b> (${w.wd_is_truth ? "the confirmed diagnosis, so it should be supported" : "wrong, taken from MedDroid-v9's own alternatives, so it should be flagged"}).`;
  $("#anch").innerHTML = o.anchoring ? `<b>${o.anchoring.supported ? "Supported" : "Not supported"}.</b> ${esc(o.anchoring.text)}` : '<span class="empty">No check given.</span>';
  $("#qs").innerHTML = (o.questions || []).map(q => `<li>${esc(q.text)}</li>`).join("") || '<li class="empty">None.</li>';
  $("#tests").innerHTML = (o.tests || []).map(t => `<tr><td><b>${esc(t.name)}</b><br><span class="against">${esc(t.why)}</span></td><td class="c">₹${t.costInr[0].toLocaleString("en-IN")}–${t.costInr[1].toLocaleString("en-IN")}</td></tr>`).join("");
}
fetch("data.json").then(r => r.json()).then(d => {
  D = d;
  readHash();
  $("#cases").innerHTML = '<span>Case</span>' + D.cases.map(c => `<button aria-label="Starter test case ${num(c)}">${num(c)}</button>`).join("");
  addEventListener("hashchange", () => { readHash(); render(); }); addEventListener("popstate", () => { readHash(); render(); });
  document.querySelectorAll(".cases button").forEach((b, i) => b.onclick = () => { ci = i; render(); scrollTo({top: 0, behavior: "smooth"}); });
  document.querySelectorAll(".switch button").forEach(b => b.onclick = () => { mode = b.dataset.m; render(); });
  document.querySelectorAll(".wdsw button").forEach(b => b.onclick = () => { wdOn = b.dataset.w === "1"; render(); });
  const n = D.numbers;
  $("#score").innerHTML = n.cards.map(x => `<div${x.worse ? ' class="worse"' : ''}><b>${esc(x.ours)}</b><span>${esc(x.label)} (MedDroid-v9: ${esc(x.base)})</span></div>`).join("") + `<small>${esc(n.note)}</small>`;
  $("#howText").innerHTML = D.how; $("#nb").href = D.links.notebook; $("#hf").href = D.links.model;
  render();
});
