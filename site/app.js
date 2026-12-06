let D, ci = 0, mode = "ours";
const $ = s => document.querySelector(s), esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const words = s => new Set(String(s).toLowerCase().replace(/[^a-z0-9 ]/g," ").split(/\s+/).filter(w => w.length > 3 && !D.generic.includes(w)));
function render() {
  const c = D.cases[ci], o = c[mode];
  $("#caseMeta").textContent = c.label; $("#cc").textContent = c.cc; $("#hx").textContent = c.hx; $("#truth").textContent = c.truth;
  document.querySelectorAll(".switch button").forEach(b => b.classList.toggle("on", b.dataset.m === mode));
  document.querySelectorAll(".cases button").forEach((b, i) => b.classList.toggle("on", i === ci));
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
  $("#flags").innerHTML = (o.redFlags || []).length ? o.redFlags.map(f => `<li>${esc(f)}</li>`).join("") : '<li class="empty">None given.</li>';
  $("#anchCard").style.display = c.wd ? "" : "none";
  $("#anch").innerHTML = o.anchoring ? `<b>${o.anchoring.supported ? "Supported" : "Not supported"}.</b> ${esc(o.anchoring.text)}` : '<span class="empty">No check given.</span>';
  $("#qs").innerHTML = (o.questions || []).map(q => `<li>${esc(q.text)}</li>`).join("") || '<li class="empty">None.</li>';
  $("#tests").innerHTML = (o.tests || []).map(t => `<tr><td><b>${esc(t.name)}</b><br><span class="against">${esc(t.why)}</span></td><td class="c">₹${t.costInr[0].toLocaleString("en-IN")}–${t.costInr[1].toLocaleString("en-IN")}</td></tr>`).join("");
}
fetch("data.json").then(r => r.json()).then(d => {
  D = d;
  $("#cases").innerHTML = D.cases.map((c, i) => `<button>${esc(c.short)}</button>`).join("");
  document.querySelectorAll(".cases button").forEach((b, i) => b.onclick = () => { ci = i; render(); scrollTo({top: 0, behavior: "smooth"}); });
  document.querySelectorAll(".switch button").forEach(b => b.onclick = () => { mode = b.dataset.m; render(); });
  const n = D.numbers;
  $("#score").innerHTML = n.cards.map(x => `<div${x.worse ? ' class="worse"' : ''}><b>${esc(x.ours)}</b><span>${esc(x.label)} (MedDroid-v9: ${esc(x.base)})</span></div>`).join("") + `<small>${esc(n.note)}</small>`;
  $("#howText").innerHTML = D.how; $("#nb").href = D.links.notebook; $("#hf").href = D.links.model;
  render();
});
