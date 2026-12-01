"use strict";
// Knapsack dashboard: vanilla JS, hand-built SVG, no CDN, works offline.

const S = { meta: null, corpus: null, questions: [], comp: null, sel: null, tab: "xray", detail: null,
  ui: { qid: null, task: "", bi: 2, solver: "synergy", order: "edges", skel: true }, ab: null, abB: 2000, sweep: null, metric: "acc_d", rects: [], tm: null, seq: 0 };
const $ = (q, el = document) => el.querySelector(q);
const $$ = (q, el = document) => [...el.querySelectorAll(q)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const KC = { code: "#3987e5", docs: "#2fb344", tool: "#a78bfa", memory: "#fab219", other: "#8f8e86" };
const fmt = (n) => Math.round(n).toLocaleString("en-US");
const usd = (x) => "$" + (x < 0.1 ? x.toFixed(4) : x.toFixed(2));
const pct = (x) => `${Math.round(x * 100)}%`;
const trunc = (s, n) => (String(s).length > n ? String(s).slice(0, n - 1) + "…" : String(s));
const kbadge = (k) => `<span class="kb" style="background:${KC[k] || KC.other}">${k}</span>`;

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail || body));
  return body;
}
const post = (p, d = {}) => api(p, { method: "POST", body: JSON.stringify(d) });
function toast(msg, bad = false) {
  const t = $("#toast"); t.textContent = msg; t.className = "toast" + (bad ? " bad" : "");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.add("hidden"), 4500);
}

// ------------------------------------------------------------------ boot
async function boot() {
  await loadWorkspace();
  $$("#tabs button").forEach((b) => b.addEventListener("click", () => { S.tab = b.dataset.tab; renderTab(); }));
  renderTab();
}
async function loadWorkspace() {
  [S.meta, S.corpus, S.questions] = await Promise.all([api("/api/meta"), api("/api/corpus"), api("/api/questions")]);
  const w = S.meta.workspace;
  $("#wschip").textContent = `${w.name} · ${fmt(w.chunks)} chunks · ${(w.tokens / 1000).toFixed(1)}k tokens`;
  S.tm = null; S.comp = null; S.sel = null; S.detail = null; S.ab = null; S.sweep = null;
  const prefer = S.questions.find((q) => q.type === "multihop") || S.questions[0];
  S.ui.qid = prefer ? prefer.id : null; S.ui.task = "";
  S.ui.bi = Math.max(0, S.meta.presets.indexOf(2000));
}
function renderTab() {
  $$("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === S.tab));
  ({ xray: renderXray, ab: renderAB, corpus: renderCorpus, how: renderHow })[S.tab]();
}

// ------------------------------------------------------------------ treemap
function squarify(items, x, y, w, h) {
  const out = [];
  let rest = items.filter((i) => i.value > 0);
  const total = rest.reduce((s, i) => s + i.value, 0);
  if (!total || w <= 0 || h <= 0) return out;
  const k = (w * h) / total;
  rest = rest.map((i) => ({ ...i, area: i.value * k }));
  const worst = (row, area, side) => { const mx = Math.max(...row.map((r) => r.area)), mn = Math.min(...row.map((r) => r.area)); return Math.max((side * side * mx) / (area * area), (area * area) / (side * side * mn)); };
  while (rest.length) {
    const side = Math.min(w, h);
    let row = [rest[0]], area = rest[0].area, i = 1;
    while (i < rest.length) {
      const nr = [...row, rest[i]], na = area + rest[i].area;
      if (worst(nr, na, side) <= worst(row, area, side)) { row = nr; area = na; i++; } else break;
    }
    if (w >= h) { const rw = area / h; let cy = y; for (const r of row) { const rh = r.area / rw; out.push({ ...r, x, y: cy, w: rw, h: rh }); cy += rh; } x += rw; w -= rw; }
    else { const rh = area / w; let cx = x; for (const r of row) { const rw = r.area / rh; out.push({ ...r, x: cx, y, w: rw, h: rh }); cx += rw; } y += rh; h -= rh; }
    rest = rest.slice(row.length);
  }
  return out;
}
function layoutTreemap(W = 1000, H = 420) {
  const files = new Map();
  S.corpus.chunks.forEach((c) => { if (!files.has(c.path)) files.set(c.path, { path: c.path, kind: c.kind, items: [], value: 0 }); const f = files.get(c.path); f.items.push(c); f.value += c.tokens; });
  const fr = squarify([...files.values()].sort((a, b) => b.value - a.value), 0, 0, W, H);
  const tiles = [], labels = [];
  for (const f of fr) {
    const pad = 1.2, hdr = f.w > 120 && f.h > 46 ? 12 : 0;
    if (hdr) labels.push({ x: f.x + 4, y: f.y + 10, text: trunc(f.path.split("/").pop(), Math.floor(f.w / 6)), w: f.w });
    squarify(f.items.slice().sort((a, b) => b.tokens - a.tokens).map((c) => ({ c, value: c.tokens })), f.x + pad, f.y + pad + hdr, f.w - 2 * pad, f.h - 2 * pad - hdr).forEach((t) => tiles.push(t));
  }
  return { tiles, labels, files: fr, W, H };
}
const STOPS = [[0, [34, 34, 38]], [0.12, [46, 62, 88]], [0.35, [58, 111, 176]], [0.65, [224, 160, 48]], [1, [255, 209, 90]]];
function heat(r) {
  for (let i = 1; i < STOPS.length; i++) if (r <= STOPS[i][0]) { const [a, ca] = STOPS[i - 1], [b, cb] = STOPS[i], t = (r - a) / (b - a); return `rgb(${ca.map((v, j) => Math.round(v + (cb[j] - v) * t)).join(",")})`; }
  return "rgb(255,209,90)";
}

// ------------------------------------------------------------------ X-ray
function renderXray() {
  const u = S.ui, P = S.meta.presets;
  $("#view").innerHTML = `
    <div class="panel"><div class="controls">
      <label>Task (a benchmark question)<select id="qSel"><option value="">: type my own task :</option>${S.questions.map((q) => `<option value="${q.id}" ${q.id === u.qid ? "selected" : ""}>${q.type} · ${esc(trunc(q.text, 80))}</option>`).join("")}</select></label>
      <label>…or your own task<input type="text" id="task" value="${esc(u.task)}" placeholder="e.g. how do retries work in the auth module?"></label>
      <label>Solver<select id="solver">${S.meta.solvers.map((s) => `<option value="${s.name}" ${s.name === u.solver ? "selected" : ""}>${esc(s.title)}</option>`).join("")}</select></label>
      <label>Order<select id="order">${S.meta.orders.map((o) => `<option ${o === u.order ? "selected" : ""}>${o}</option>`).join("")}</select></label>
      <label style="flex-direction:row;display:flex;gap:6px;align-items:center"><input type="checkbox" id="skel" ${u.skel ? "checked" : ""}> allow outlines</label>
    </div>
    <div style="display:grid;grid-template-columns:auto 1fr auto;gap:12px;align-items:center;margin-top:12px"><b>Budget</b><input type="range" id="budget" min="0" max="${P.length - 1}" value="${u.bi}"><b id="blabel"></b></div>
    </div>
    <div id="stats"></div>
    <div class="split"><div>
      <div class="panel"><h2>The corpus, as the compiler sees it</h2>
        <div class="legend"><span>tile size = tokens · colour = relevance to this task</span><span><i style="background:rgb(46,62,88)"></i>low</span><span><i style="background:rgb(58,111,176)"></i>some</span><span><i style="background:rgb(224,160,48)"></i>high</span>
          <span><b style="color:#fff">▭</b> included in full</span><span><b style="color:#fff">▭̶</b> outline only</span><span class="ok">◻ evidence found</span><span class="no">◻ evidence missed</span></div>
        <div class="tm" id="tm"></div></div>
      <div class="panel"><h2>What went in, and why</h2><div class="scroll" id="picks"></div></div>
      <div class="panel"><h2>What was left out (best candidates first)</h2><div class="scroll" id="excl"></div></div>
    </div><div><div class="panel detail" id="detail"></div></div></div>`;
  $("#qSel").addEventListener("change", (e) => { u.qid = e.target.value || null; if (u.qid) { u.task = ""; $("#task").value = ""; } compile(); });
  let tt; $("#task").addEventListener("input", (e) => { u.task = e.target.value; if (u.task.trim()) { u.qid = null; $("#qSel").value = ""; } clearTimeout(tt); tt = setTimeout(compile, 350); });
  $("#solver").addEventListener("change", (e) => { u.solver = e.target.value; compile(); });
  $("#order").addEventListener("change", (e) => { u.order = e.target.value; compile(); });
  $("#skel").addEventListener("change", (e) => { u.skel = e.target.checked; compile(); });
  $("#budget").addEventListener("input", (e) => { u.bi = +e.target.value; $("#blabel").textContent = fmt(P[u.bi]) + " tokens"; clearTimeout(renderXray._t); renderXray._t = setTimeout(compile, 90); });
  $("#blabel").textContent = fmt(P[u.bi]) + " tokens";
  drawTreemap();
  compile();
}
function drawTreemap() {
  if (!S.tm) S.tm = layoutTreemap();
  const { tiles, labels, files, W, H } = S.tm;
  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  for (const t of tiles) svg += `<rect class="t" data-id="${esc(t.c.id)}" x="${t.x.toFixed(1)}" y="${t.y.toFixed(1)}" width="${Math.max(t.w, 0).toFixed(1)}" height="${Math.max(t.h, 0).toFixed(1)}" fill="#222226"><title>${esc(t.c.name)}</title></rect>`;
  for (const f of files) svg += `<rect x="${f.x.toFixed(1)}" y="${f.y.toFixed(1)}" width="${f.w.toFixed(1)}" height="${f.h.toFixed(1)}" fill="none" stroke="${KC[f.kind] || KC.other}" stroke-opacity=".55" stroke-width="1.3" pointer-events="none"/>`;
  for (const l of labels) svg += `<text x="${l.x.toFixed(1)}" y="${l.y.toFixed(1)}">${esc(l.text)}</text>`;
  $("#tm").innerHTML = svg + "</svg>";
  S.rects = $$("#tm rect.t");
  S.rects.forEach((r) => r.addEventListener("click", () => select(r.dataset.id)));
}
function paintTreemap() {
  const c = S.comp; if (!c || !S.rects.length) return;
  const picks = new Map(c.selection.picks.map((p) => [p.id, p]));
  const gold = new Set((c.groups || []).flatMap((g) => g.chunks.map((x) => x.id)));
  const chunks = new Map(S.corpus.chunks.map((x) => [x.id, x]));
  for (const r of S.rects) {
    const id = r.dataset.id, sc = c.scores[id], rel = sc ? sc[0] : 0, p = picks.get(id);
    r.setAttribute("fill", heat(p ? Math.max(rel, 0.3) : rel));
    r.setAttribute("fill-opacity", p ? (p.variant === "full" ? 1 : 0.7) : 0.42);
    let stroke = "#151514", sw = 0.6, dash = "";
    if (p) { stroke = "#ffffff"; sw = 1.4; if (p.variant === "skeleton") dash = "3 2"; }
    if (gold.has(id)) { stroke = p ? "#3ddc6b" : "#ff4d6d"; sw = 2.4; dash = p && p.variant === "skeleton" ? "3 2" : p ? "" : "4 2"; }
    if (id === S.sel) { stroke = "#fff7a8"; sw = 2.6; dash = ""; }
    r.setAttribute("stroke", stroke); r.setAttribute("stroke-width", sw); r.setAttribute("stroke-dasharray", dash);
    const ch = chunks.get(id);
    $("title", r).textContent = `${ch.name} · ${ch.path}\n${ch.tokens} tokens · relevance ${rel.toFixed(2)}${p ? ` · INCLUDED (${p.variant})` : ""}${gold.has(id) ? " · evidence for this question" : ""}`;
  }
  const selected = S.rects.find((r) => r.dataset.id === S.sel);      // draw the selection ring on top of its neighbours
  if (selected) selected.parentNode.appendChild(selected);
}

async function compile() {
  const u = S.ui, seq = ++S.seq;
  if (!u.qid && !u.task.trim()) { $("#stats").innerHTML = '<div class="panel muted">Pick a question or type a task.</div>'; return; }
  try {
    const r = await post("/api/compile", { question_id: u.qid, task: u.task, budget: S.meta.presets[u.bi], solver: u.solver, allow_skeleton: u.skel, order: u.order });
    if (seq !== S.seq || S.tab !== "xray") return;
    S.comp = r; paintStats(); paintTreemap(); paintTables(); paintDetail();
  } catch (e) { toast(e.message, true); }
}
function paintStats() {
  const c = S.comp, sel = c.selection, used = c.packed.tokens;
  const nfull = sel.picks.filter((p) => p.variant === "full").length, nskel = sel.picks.length - nfull;
  const byKind = {};
  const kinds = new Map(S.corpus.chunks.map((x) => [x.id, x.kind]));
  c.packed.items.forEach((it) => (byKind[kinds.get(it.id)] = (byKind[kinds.get(it.id)] || 0) + it.tokens));
  const total = c.dump_tokens;
  const ev = c.groups ? `${c.groups.filter((g) => g.satisfied).length}/${c.groups.length}` : "n/a";
  const evok = c.groups && c.groups.every((g) => g.satisfied);
  const rd = c.reading;
  const ratio = c.cost.dump / Math.max(c.cost.selected, 1e-9);
  const bar = Object.entries(byKind).map(([k, t]) => `<i style="width:${(t / total) * 100}%;background:${KC[k]}" title="${k}: ${fmt(t)} tokens"></i>`).join("")
    + `<i style="width:${Math.max(0, (c.budget - used) / total) * 100}%;background:#3a3a36" title="unused budget"></i>`;
  $("#stats").innerHTML = `<div class="tiles">
      <div class="tile"><div class="v">${fmt(used)} <span class="muted small">of ${fmt(c.budget)} tokens</span></div><div class="l">${(used / total * 100).toFixed(1)}% of the ${fmt(total)}-token corpus</div></div>
      <div class="tile"><div class="v">${sel.picks.length} <span class="muted small">chunks</span></div><div class="l">${nfull} in full · ${nskel} as outlines · ${c.solver}</div></div>
      <div class="tile"><div class="v ${c.groups ? (evok ? "ok" : "no") : ""}">${c.groups ? (evok ? "✓ " : "✗ ") + ev : "n/a"}</div><div class="l">${c.groups ? "evidence groups present in the context" : "free-form task: no ground truth"}</div></div>
      <div class="tile"><div class="v">${rd ? `${pct(rd["sim-distractible"].p)} · ${pct(rd["sim-focused"].p)}` : "n/a"}</div><div class="l">expected accuracy: distractible · focused reader (simulated)</div></div>
      <div class="tile"><div class="v">${usd(c.cost.selected)} <span class="muted small">vs ${usd(c.cost.dump)}</span></div><div class="l">per question, ${ratio >= 1.05 ? ratio.toFixed(1) + "× cheaper than dumping the corpus" : "about the same as dumping the corpus"}</div></div>
    </div>
    <div class="panel" style="padding:10px 16px"><div class="small muted">Your context vs the whole corpus (${fmt(total)} tokens)</div><div class="bar" style="height:16px">${bar}</div>
      <div class="legend">${Object.keys(KC).filter((k) => byKind[k]).map((k) => `<span><i style="background:${KC[k]}"></i>${k} ${fmt(byKind[k])}</span>`).join("")}<span><i style="background:#3a3a36"></i>unused budget</span><span>empty: left out</span></div>
      ${c.question ? `<div class="ev"><span class="small muted" style="align-self:center">Evidence needed (answer: <b>${esc(trunc(c.question.answer, 60))}</b>):</span>${c.groups.map((g) => `<span class="evc ${g.satisfied ? "ok" : "no"}">${g.satisfied ? "✓" : "✗"} ${g.chunks.map((x) => esc(x.name + " (" + x.path.split("/").pop() + ")")).join(" or ")}${g.level === "skeleton" ? " · outline is enough" : ""}</span>`).join("")}</div>` : ""}</div>`;
}
function paintTables() {
  const c = S.comp, ch = new Map(S.corpus.chunks.map((x) => [x.id, x]));
  const rows = c.packed.items.map((it) => ({ it, p: c.selection.picks.find((p) => p.id === it.id) }));
  $("#picks").innerHTML = `<table><thead><tr><th class="num">#</th><th>chunk</th><th>as</th><th class="num">tokens</th><th class="num">rel</th><th>why</th></tr></thead><tbody>
    ${rows.map(({ it, p }, i) => `<tr class="click ${it.id === S.sel ? "sel" : ""}" data-id="${esc(it.id)}"><td class="num muted">${i + 1}</td><td>${kbadge(ch.get(it.id).kind)}<b>${esc(ch.get(it.id).name)}</b><div class="small muted">${esc(ch.get(it.id).path)}</div></td>
      <td><span class="pill ${it.variant}">${it.variant === "skeleton" ? "outline" : "full"}</span></td><td class="num">${it.tokens}</td><td class="num">${it.rel.toFixed(2)}</td><td class="small muted">${esc(p ? p.why : "")}</td></tr>`).join("")}</tbody></table>`;
  const ex = c.selection.excluded;
  $("#excl").innerHTML = ex.length ? `<table><thead><tr><th>chunk</th><th class="num">rel</th><th class="num">tokens</th><th>why not</th></tr></thead><tbody>${ex.map((e) => `<tr class="click ${e.id === S.sel ? "sel" : ""}" data-id="${esc(e.id)}"><td><b>${esc(e.name)}</b><div class="small muted">${esc(e.path)}</div></td><td class="num">${e.rel.toFixed(2)}</td><td class="num">${e.tokens}</td><td class="small muted">${esc(e.why)}</td></tr>`).join("")}</tbody></table>` : '<p class="muted">Nothing relevant was left out.</p>';
  $$("#picks tr.click, #excl tr.click").forEach((r) => r.addEventListener("click", () => select(r.dataset.id)));
}
async function select(id) {
  S.sel = id; S.detail = null; paintTreemap(); paintTables(); paintDetail();
  try { S.detail = await api("/api/chunk/" + encodeURIComponent(id)); } catch (e) { toast(e.message, true); }
  if (S.sel === id) paintDetail();
}
function paintDetail() {
  const el = $("#detail"); if (!el) return;
  const c = S.comp, id = S.sel;
  if (!id || !c) { el.innerHTML = '<h2>Why is a chunk in, or out?</h2><p class="muted">Click any tile, row or candidate. You will see its three relevance signals, what it depends on, and the exact reason the solver gave it.</p>'; return; }
  const p = c.selection.picks.find((x) => x.id === id), ex = c.selection.excluded.find((x) => x.id === id), sc = c.scores[id] || [0, 0, 0, 0], d = S.detail;
  const included = new Set(c.selection.picks.map((x) => x.id));
  const bar = (n, v) => `<div class="sig"><span>${n}</span><span class="rb"><i style="width:${v * 100}%"></i></span><span>${v.toFixed(2)}</span></div>`;
  el.innerHTML = `<h2>${esc(id.split("#").pop())}</h2><div class="small muted">${esc(id)}</div>
    <p style="margin-top:8px">${p ? `<span class="pill ${p.variant}">included · ${p.variant === "skeleton" ? "outline" : "full text"}</span>` : '<span class="pill out">left out</span>'} ${d ? kbadge(d.kind) + `${d.tokens} tokens` + (d.skel_tokens ? ` (outline ${d.skel_tokens})` : "") : ""}</p>
    <div class="drow"><span class="k">verdict</span><span>${esc(p ? p.why : ex ? ex.why : "not relevant enough to be a candidate")}</span></div>
    ${p ? `<div class="drow"><span class="k">value per token</span><span>${p.density}</span></div><div class="drow"><span class="k">picked</span><span>#${p.order} in the greedy order</span></div>` : ""}
    <div style="margin:10px 0 4px" class="small muted">Relevance signals</div>${bar("fused", sc[0])}${bar("BM25", sc[1])}${bar("n-gram vec", sc[2])}${bar("via graph", sc[3])}
    ${d && d.deps.length ? `<div style="margin:10px 0 4px" class="small muted">Depends on</div>${d.deps.map((x) => `<div class="small"><a data-go="${esc(x.id)}">${esc(x.name)}</a> <span class="muted">· weight ${x.weight}</span> ${included.has(x.id) ? '<span class="ok">✓ in context</span>' : '<span class="warn">not in context</span>'}</div>`).join("")}` : ""}
    ${d && d.used_by.length ? `<div style="margin:10px 0 4px" class="small muted">Used by</div>${d.used_by.slice(0, 8).map((x) => `<div class="small"><a data-go="${esc(x.id)}">${esc(x.name)}</a> ${included.has(x.id) ? '<span class="ok">✓ in context</span>' : ""}</div>`).join("")}` : ""}
    ${d ? `<div style="margin:10px 0 4px" class="small muted">${p && p.variant === "skeleton" ? "Outline sent to the model" : "Text"}</div><pre>${esc(p && p.variant === "skeleton" ? d.skeleton : d.text)}</pre>` : '<p class="muted">loading…</p>'}`;
  $$("[data-go]", el).forEach((a) => a.addEventListener("click", () => select(a.dataset.go)));
}

// ------------------------------------------------------------------ A/B
async function renderAB() {
  $("#view").innerHTML = `<p class="lede">The same ${S.questions.length} auto-generated questions, answered from three different contexts. <b>Evidence</b> is an objective measure (is the needed chunk in the context?). <b>Accuracy</b> is the expected rate for two
    <i>simulated</i> readers (a distractible 32k-window model and a strong long-context one; their behaviour is documented in the README), so treat it as a model of the effect, not a measurement of a real model.</p>
    <div class="panel"><div class="controls" style="grid-template-columns:auto auto 1fr"><label>Budget<select id="abB">${S.meta.presets.filter((p) => p <= 32000).map((p) => `<option value="${p}" ${p === S.abB ? "selected" : ""}>${fmt(p)} tokens</option>`).join("")}</select></label><button class="primary" id="abRun">Run A/B</button><span class="muted small" id="abNote"></span></div></div>
    <div id="abOut"><p class="muted">Running…</p></div><div class="panel chart" id="sweepBox"><p class="muted">Loading the budget sweep…</p></div><div id="claudeBox"></div>`;
  $("#abB").addEventListener("change", (e) => { S.abB = +e.target.value; runAB(); });
  $("#abRun").addEventListener("click", runAB);
  runAB(); loadSweep(); paintClaude();
}
async function runAB() {
  try { S.ab = await post("/api/ab", { budget: S.abB }); if (S.tab === "ab") paintAB(); } catch (e) { toast(e.message, true); }
}
function paintAB() {
  const a = S.ab, [dump, topk, kn] = a.strategies, D = "sim-distractible", F = "sim-focused";
  const ratio = dump.cost[F] / kn.cost[F];
  const mark = (row) => (row.p[D] >= 0.5 ? `<span class="cell c-ok">✓ ${pct(row.p[D])}</span>` : row.in_context ? `<span class="cell c-part">◐ ${pct(row.p[D])}</span>` : `<span class="cell c-no">✗ ${pct(row.p[D])}</span>`);
  $("#abOut").innerHTML = `<div class="verdict">${kn.label} answers ${pct(kn.accuracy[D])} (distractible reader) or ${pct(kn.accuracy[F])} (focused reader) of ${a.n} questions for ${usd(kn.cost[F])} each. Dumping the whole ${fmt(dump.tokens / 1000 * 1000)}-token corpus: ${pct(dump.accuracy[D])} and ${pct(dump.accuracy[F])} for ${usd(dump.cost[F])}, which is ${ratio.toFixed(1)}× the cost.</div>
    <div class="panel"><table><thead><tr><th>strategy</th><th class="num">tokens / question</th><th class="num">evidence in context</th><th class="num">accuracy: distractible</th><th class="num">accuracy: focused</th><th class="num">$ / question</th></tr></thead><tbody>
      ${a.strategies.map((s) => `<tr><td><b>${esc(s.label)}</b></td><td class="num">${fmt(s.tokens)}</td><td class="num">${pct(s.in_context)}</td><td class="num"><b>${pct(s.accuracy[D])}</b></td><td class="num"><b>${pct(s.accuracy[F])}</b></td><td class="num">${usd(s.cost[F])}</td></tr>`).join("")}</tbody></table>
      <p class="small muted" style="margin-top:8px">Evidence in context ignores any reader. The two accuracy columns come from the simulated readers: the distractible one truncates at 32k tokens and loses accuracy to irrelevant text and to evidence buried in the middle.</p></div>
    <div class="panel"><h2>Question by question <span class="muted small">(distractible reader: ✓ answered, ◐ evidence present but unlikely to be used, ✗ evidence missing)</span></h2>
      <div class="scroll" style="max-height:480px"><table><thead><tr><th>question</th>${a.strategies.map((s) => `<th>${esc(s.label)}</th>`).join("")}</tr></thead><tbody>
      ${a.strategies[0].per_question.map((r, i) => `<tr class="click" data-q="${r.id}"><td><span class="pill out">${a.questions[r.id].type}</span>${esc(trunc(a.questions[r.id].text, 90))}</td>${a.strategies.map((s) => `<td>${mark(s.per_question[i])}</td>`).join("")}</tr>`).join("")}</tbody></table></div></div>`;
  $$("#abOut tr.click").forEach((r) => r.addEventListener("click", () => { S.ui.qid = r.dataset.q; S.ui.task = ""; S.ui.bi = Math.max(0, S.meta.presets.indexOf(S.abB)); S.tab = "xray"; renderTab(); }));
}
async function loadSweep() {
  try {
    S.sweep = await api("/api/sweep");
    if (S.tab !== "ab") return;
    paintSweep();
    if (S.sweep.computing) setTimeout(loadSweep, 2000);
  } catch (e) { toast(e.message, true); }
}
function paintSweep() {
  const sw = S.sweep, W = 760, H = 290, L = 46, R = 16, T = 18, B = 40, bs = sw.budgets, x0 = Math.log(bs[0]), x1 = Math.log(sw.dump.tokens * 1.12);
  const X = (b) => L + ((Math.log(b) - x0) / (x1 - x0)) * (W - L - R), Y = (v) => T + (1 - v) * (H - T - B);
  const val = (s, i) => (S.metric === "evidence" ? s.in_context[i] : s.accuracy[S.metric === "acc_d" ? "sim-distractible" : "sim-focused"][i]);
  const dv = S.metric === "evidence" ? sw.dump.in_context : sw.dump.accuracy[S.metric === "acc_d" ? "sim-distractible" : "sim-focused"];
  const colors = { topk: "#8f8e86", density: "#fab219", synergy: "#3987e5" };
  let s = `<svg viewBox="0 0 ${W} ${H}">`;
  for (const g of [0, 0.25, 0.5, 0.75, 1]) s += `<line x1="${L}" x2="${W - R}" y1="${Y(g)}" y2="${Y(g)}" stroke="#2a2a27"/><text x="${L - 6}" y="${Y(g) + 4}" fill="#8f8e86" font-size="11" text-anchor="end">${pct(g)}</text>`;
  for (const b of bs) s += `<text x="${X(b)}" y="${H - 20}" fill="#8f8e86" font-size="11" text-anchor="middle">${b >= 1000 ? b / 1000 + "k" : b}</text>`;
  s += `<text x="${(L + W - R) / 2}" y="${H - 4}" fill="#8f8e86" font-size="11" text-anchor="middle">token budget (log scale)</text>`;
  s += `<line x1="${L}" x2="${W - R}" y1="${Y(dv)}" y2="${Y(dv)}" stroke="#d03b3b" stroke-dasharray="5 4" stroke-opacity=".7"/><circle cx="${X(sw.dump.tokens)}" cy="${Y(dv)}" r="5" fill="#d03b3b"/><text x="${X(sw.dump.tokens) - 8}" y="${Y(dv) - 9}" fill="#ff8b8b" font-size="11" text-anchor="end">dump everything (${fmt(sw.dump.tokens / 1000)}k tokens): ${pct(dv)}</text>`;
  for (const [k, ser] of Object.entries(sw.series)) {
    s += `<polyline fill="none" stroke="${colors[k]}" stroke-width="2.4" points="${bs.map((b, i) => `${X(b).toFixed(1)},${Y(val(ser, i)).toFixed(1)}`).join(" ")}"/>` + bs.map((b, i) => `<circle cx="${X(b)}" cy="${Y(val(ser, i))}" r="3.4" fill="${colors[k]}"><title>${ser.label} @ ${b}: ${pct(val(ser, i))}</title></circle>`).join("");
  }
  s += "</svg>";
  $("#sweepBox").innerHTML = `<div class="controls" style="grid-template-columns:1fr auto"><h2 style="margin:0">Quality vs budget</h2><div class="seg"><button data-m="evidence" class="${S.metric === "evidence" ? "on" : ""}">evidence in context</button><button data-m="acc_d" class="${S.metric === "acc_d" ? "on" : ""}">accuracy: distractible</button><button data-m="acc_f" class="${S.metric === "acc_f" ? "on" : ""}">accuracy: focused</button></div></div>${s}
    <div class="legend"><span><i style="background:#3987e5"></i>Knapsack (marginal gain, dependencies, redundancy)</span><span><i style="background:#fab219"></i>greedy by density</span><span><i style="background:#8f8e86"></i>naive top-k</span><span><i style="background:#d03b3b"></i>dump everything</span></div>
    <p class="small muted">${sw.computing ? "Still computing: this refreshes by itself. " : ""}Read it left to right: Knapsack reaches full evidence at a fraction of the budget naive top-k needs, and with a distractible reader accuracy <i>falls</i> as the context grows: more is not better.</p>`;
  $$("#sweepBox [data-m]").forEach((b) => b.addEventListener("click", () => { S.metric = b.dataset.m; paintSweep(); }));
}
function paintClaude() {
  const box = $("#claudeBox"); if (!box) return;
  if (!S.meta.claude.length) { box.innerHTML = `<div class="panel muted small">Want a real model instead of the simulated readers? Set <code>ANTHROPIC_API_KEY</code> (see the README) and a billed A/B appears here.</div>`; return; }
  box.innerHTML = `<div class="panel"><h2>A/B with a real model <span class="pill skeleton">billed</span></h2><p class="small muted">Each question is sent three times: with the whole corpus (~${fmt(S.meta.workspace.tokens / 1000)}k tokens), with naive top-k and with Knapsack. 8 questions cost roughly ${usd(8 * (S.meta.workspace.tokens + 2 * S.abB) * 4 / 1e6)} at Opus prices.</p>
    <div class="controls" style="grid-template-columns:auto auto auto 1fr"><label>Model<select id="cm">${S.meta.claude.map((c) => `<option>${esc(c.name)}</option>`).join("")}</select></label><label>Questions<input type="number" id="cn" value="8" min="1" max="20" style="width:80px"></label><button class="primary" id="cgo">Run with Claude</button><span id="cnote" class="muted small"></span></div><div id="cout"></div></div>`;
  $("#cgo").addEventListener("click", async () => {
    $("#cgo").disabled = true; $("#cnote").textContent = "Running… (this can take a minute)";
    try {
      const r = await post("/api/ab_claude", { model: $("#cm").value, budget: S.abB, n: +$("#cn").value });
      $("#cout").innerHTML = `<table><thead><tr><th>strategy</th><th class="num">tokens / question</th><th class="num">accuracy (${esc(r.reader)})</th><th class="num">$ / question</th></tr></thead><tbody>${r.strategies.map((s) => `<tr><td><b>${esc(s.label)}</b></td><td class="num">${fmt(s.tokens)}</td><td class="num"><b>${pct(s.accuracy)}</b> <span class="muted small">of ${r.n}</span></td><td class="num">${usd(s.cost)}</td></tr>`).join("")}</tbody></table>`;
      $("#cnote").textContent = "";
    } catch (e) { toast(e.message, true); $("#cnote").textContent = ""; } finally { $("#cgo").disabled = false; }
  });
}

// ------------------------------------------------------------------ corpus
function renderCorpus() {
  const s = S.corpus.summary, total = s.tokens;
  $("#view").innerHTML = `<div class="tiles"><div class="tile"><div class="v">${fmt(s.chunks)}</div><div class="l">chunks</div></div><div class="tile"><div class="v">${fmt(total)}</div><div class="l">tokens if you pasted all of it</div></div>
      <div class="tile"><div class="v">${fmt(s.edges)}</div><div class="l">dependency edges (function → settings it reads, docs → code)</div></div><div class="tile"><div class="v">${fmt(s.outlines)}</div><div class="l">chunks with a cheaper outline</div></div></div>
    <div class="split2"><div class="panel"><h2>Where the tokens are</h2><div class="bar" style="height:20px">${Object.entries(s.kinds).map(([k, v]) => `<i style="width:${v.tokens / total * 100}%;background:${KC[k]}" title="${k}"></i>`).join("")}</div>
      <table><thead><tr><th>kind</th><th class="num">chunks</th><th class="num">tokens</th><th class="num">share</th></tr></thead><tbody>${Object.entries(s.kinds).map(([k, v]) => `<tr><td>${kbadge(k)}</td><td class="num">${fmt(v.chunks)}</td><td class="num">${fmt(v.tokens)}</td><td class="num">${pct(v.tokens / total)}</td></tr>`).join("")}</tbody></table>
      <p class="small muted" style="margin-top:8px">Tool schemas are small in number but heavy in tokens, and an agent rarely needs more than a couple of them: exactly what an outline (name and description only) is for.</p></div>
      <div class="panel"><h2>Largest files</h2><div class="scroll" style="max-height:300px"><table><thead><tr><th>file</th><th class="num">chunks</th><th class="num">tokens</th></tr></thead><tbody>${s.files.slice(0, 20).map((f) => `<tr><td>${kbadge(f.kind)}${esc(f.path)}</td><td class="num">${f.chunks}</td><td class="num">${fmt(f.tokens)}</td></tr>`).join("")}</tbody></table></div></div></div>
    <div class="panel"><h2>Index your own folder</h2><p class="small muted">Python is split with the AST (functions, classes, a head of settings and imports) and linked by what each chunk reads; Markdown by heading; JSON tool lists by tool; JSONL files as notes; other text by paragraph. Questions are generated from whatever it finds (settings, defaults, FAQs, tools, notes).</p>
      <div class="form"><label>Folder path<input type="text" id="folder" placeholder="C:\\Users\\you\\Projects\\my-repo"></label><div><button class="primary" id="idx">Index it</button> <button id="demo" class="ghost">Back to the demo workspace</button> <span id="inote" class="muted small"></span></div></div></div>`;
  const go = async (folder) => {
    $("#inote").textContent = "Indexing…";
    try { const r = await post("/api/workspace", { folder }); await loadWorkspace(); toast(`Indexed ${fmt(r.workspace.chunks)} chunks, ${r.questions} questions generated`); renderTab(); }
    catch (e) { $("#inote").textContent = ""; toast(e.message, true); }
  };
  $("#idx").addEventListener("click", () => $("#folder").value.trim() && go($("#folder").value.trim()));
  $("#demo").addEventListener("click", () => go("demo"));
}

// ------------------------------------------------------------------ how
function renderHow() {
  $("#view").innerHTML = `<div class="prose"><h3>The problem</h3>
    <p>An agent that can see a repo, its docs, a pile of tool schemas and notes about the user cannot read all of it every time. The common answers are to <b>dump everything</b> (cheap to build, expensive to run, and accuracy falls as the context fills with irrelevant text) or to take the <b>top-k</b> most similar chunks (ignores what each chunk costs, whether it is a near-duplicate, and whether it is useless without something else).</p>
    <h3>Context as a knapsack</h3>
    <ul><li><b>Items</b> are chunks: a function, a settings block, a docs section, a tool schema, a note. Each has a <b>cost</b> (its estimated tokens, header included) and up to three <b>options</b>: leave it out, include an <b>outline</b> (signature; tool name and description; heading and first sentence) or the <b>full text</b>. Choosing one option per item under a token budget is a multiple-choice knapsack.</li>
    <li><b>Value</b> is how likely the chunk holds what the task needs: BM25 over identifier-aware terms, character n-gram vectors (a local stand-in for an embedding model) and relevance passed along the dependency graph (a function's settings, a docs table's code), fused and sharpened to <code>relevance⁴</code> because evidence is concentrated in a few chunks.</li>
    <li><b>Synergy.</b> The default solver is greedy by <i>marginal</i> gain per token. A function is worth little without the settings it reads, and they are worth more once it is in, so the two are pulled in together; a near-duplicate of something already chosen adds little. Plain greedy-by-density and an exact dynamic programme (on additive value) are there to compare.</li>
    <li><b>Order.</b> The context is laid out strongest-first-and-last, weakest in the middle, because models use the middle of a long context least.</li>
    <li><b>Explanations.</b> Every chunk has a verdict: why it was picked (value per token, what it completes), or why it was not (did not fit, redundant, below the cutoff).</li></ul>
    <h3>How it is measured</h3>
    <ul><li>Questions are generated from the chunks themselves (settings, multi-hop defaults, signatures, FAQs, tool lookups, notes). Their evidence is known exactly, so <b>evidence in context</b> needs no model.</li>
    <li>Accuracy comes from two simulated readers with documented profiles (window, dilution by irrelevant tokens, lost-in-the-middle). They model well-known effects; they are not measurements of a real model. With an Anthropic key you can run the same A/B against a real one.</li>
    <li>The ranker settings and the value exponent were tuned on one set of questions (seed 7); the questions you see here are a separate, held-out set (seed ${S.meta.bench_seed}).</li></ul>
    <h3>Use it as a library</h3>
    <pre>from knapsack import Workspace, compile_context
ws = Workspace.from_folder("my-repo")
r = compile_context(ws, "What is the default timeout of fetch_report()?", budget=4000)
r["context"]    # paste into the prompt: always &lt;= 4000 tokens
r["manifest"]   # every chunk, as full text or outline, and why</pre>
    <h3>Limits</h3>
    <ul><li>Token counts are estimates (a BPE-like heuristic), not a model's tokenizer; keep a margin when you are near a hard limit.</li>
    <li>Relevance is lexical and graph-based. A paraphrase with no shared words will be missed; a trained embedding model would help.</li>
    <li>Dependencies are resolved for Python (AST); for other languages only text similarity is used.</li>
    <li>The demo workspace is synthetic, so the absolute numbers are about the method, not about your repo. Index your own folder to see yours.</li></ul></div>`;
}

boot().catch((e) => toast(e.message, true));
