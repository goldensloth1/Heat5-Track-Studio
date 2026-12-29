// The editor as v1's step list (Heat 5 Track Studio 2, 2026-12-21; from NASCAR 26 Track Studio 2): a rail of steps on the
// left, the step's panel beside it, the 3D view, and the Selected inspector on the right. Each step shows its own checks (the
// validate / compare rules, H-xx = Heat 5's own) with Fix buttons, and its own tools. Every change goes through the project's
// operations (one undo step each). Heat 5 takes track limits (none), TV cameras, the grid and the sky from the base track,
// so those steps are not here.

const STEPS = [
  { id: 'overview', label: 'Overview' },
  { id: 'surfaces', label: 'Surfaces' },
  { id: 'look', label: 'Textures' },
  { id: 'ai', label: 'AI & racing line' },
  { id: 'pits', label: 'Pit road' },
  { id: 'start', label: 'Start line' },
  { id: 'info', label: 'Track details' },
  { id: 'names', label: 'Name & pictures' },
  { id: 'build', label: 'Build the track' },
];
const CHECKED = STEPS.slice(1, -1).filter((s) => s.id !== 'names');   // the 6 steps the progress bar counts (names has no checks)
const RULE_STEP = {
  'X-04': 'surfaces', 'C-02': 'surfaces', 'C-03': 'surfaces', 'C-04': 'surfaces',
  'C-05': 'look', 'C-06': 'look', 'X-07': 'look', 'X-08': 'look', 'X-10': 'look',
  'X-01': 'ai', 'X-09': 'ai', 'T-08': 'ai', 'D-01': 'ai', 'D-02': 'ai', 'D-05': 'ai', 'D-07': 'ai', 'C-01': 'ai', 'C-07': 'ai', 'H-05': 'ai',
  'X-02': 'pits', 'T-07': 'pits', 'T-11': 'pits', 'T-12': 'pits', 'T-13': 'pits', 'T-20': 'pits', 'T-14': 'info', 'H-03': 'pits', 'H-04': 'pits', 'P-40': 'pits',
  'X-03': 'start',
  'D-12': 'info', 'D-14': 'info', 'D-15': 'info',
  'X-00': 'build', 'C-09': 'build', 'H-01': 'build', 'H-02': 'build', 'H-06': 'build',
  'P-50': 'look', 'P-60': 'surfaces', 'P-61': 'surfaces', 'P-62': 'surfaces',
};
const TRACK_STEPS = new Set(['ai', 'pits', 'start']);
const SERIES = [['Cup', 'Cup Series'], ['OReilly', 'Xfinity Series'], ['Truck', 'Truck Series']];   // Xfinity is stored as OReilly
const KIND_NAME = { road: 'Road course', oval: 'Oval', short: 'Short track', superspeedway: 'Superspeedway' };
const SOURCE_NAME = { ac: 'Assetto Corsa', nr2003: 'NASCAR Racing 2003' };
const MPH = 2.23694;

let C = null;                                   // the app's context (see initSteps)
const St = { tab: 'overview', pre: [], cmp: [], cmpDone: false, timer: null, shadeBefore: 'tex', fit: null, builds: null, ai: null, paths: null };
const BUILD = { state: 'idle', log: '', started: 0, secs: 0, zip: null, mod: null, error: null, job: null, timer: null };

const h = (html) => { const t = document.createElement('template'); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
function btn(label, fn, cls = '', title = '') {
  const b = h(`<button class="${cls}" ${title ? `title="${esc(title)}"` : ''}>${label}</button>`);
  b.onclick = async () => { if (b.disabled) return; b.disabled = true; try { await fn(); } finally { b.disabled = false; } };
  return b;
}
const row = (...els) => { const r = h('<div class="row"></div>'); els.forEach((e) => r.appendChild(e)); return r; };
const stat = (k, v) => h(`<div class="stat"><span>${esc(k)}</span><b>${esc(v)}</b></div>`);
function more(label = 'More tools') { return h(`<details class="adv"><summary>${esc(label)}</summary></details>`); }
function field(label, value, onchange, o = {}) {
  const w = h(`<div class="fl"><label>${esc(label)}</label></div>`);
  let inp;
  if (o.options) {
    inp = h('<select></select>');
    for (const [v, t] of o.options) inp.appendChild(h(`<option value="${esc(v)}">${esc(t)}</option>`));
    inp.value = value ?? '';
  } else {
    inp = h(`<input type="${o.type || 'text'}" ${o.step ? `step="${o.step}"` : ''} ${o.placeholder ? `placeholder="${esc(o.placeholder)}"` : ''}>`);
    inp.value = value ?? '';
  }
  inp.onchange = () => onchange(o.type === 'number' ? (inp.value === '' ? null : parseFloat(inp.value)) : inp.value);
  w.appendChild(inp);
  return w;
}
function slider(lab, val, min, max, step, fmt, onchange, why) {
  const w = h(`<div class="sl"><div class="lab"><span>${esc(lab)}</span><b></b></div><input type="range" min="${min}" max="${max}" step="${step}"></div>`);
  const r = w.querySelector('input'), out = w.querySelector('b');
  r.value = val; out.textContent = fmt(+r.value);
  r.oninput = () => { out.textContent = fmt(+r.value); };
  r.onchange = () => onchange(+r.value);
  if (why) w.appendChild(h(`<div class="why">${esc(why)}</div>`));
  return w;
}

// ------------------------------------------------------------------------------------------------ checks
const findings = () => St.pre.concat(St.cmp);
const QUIET = new Set(['C-04']);      // seam gaps: AC tracks have thousands of tiny ones; shown in Surfaces > Gaps, never marks the step
function issues(step) {
  return findings().filter((f) => (RULE_STEP[f.rule] || 'build') === step && f.severity !== 'info' && !QUIET.has(f.rule));
}
function infos(step) { return findings().filter((f) => (RULE_STEP[f.rule] || 'build') === step && f.severity === 'info'); }
function level(step) {
  const F = issues(step);
  if (F.some((f) => f.severity === 'bad')) return 'bad';
  if (F.length) return 'warn';
  return 'ok';
}
async function recheck(withCompare) {
  if (!C.S.pid) return;
  const pid = C.S.pid;
  try {
    const r = await C.post(`/api/p/${pid}/check`, { stage: 'pre-build' });
    if (pid !== C.S.pid) return;
    St.pre = r.findings || [];
  } catch (e) { /* the rail keeps its last state */ }
  drawRail(); drawStep();
  if (withCompare || !St.cmpDone) await compareChecks();
}
// the comparison reads every surface (seams): seconds on big tracks. One at a time; when the track changed while one ran, it runs once more
function compareChecks() {
  if (St.cmpBusy) { St.cmpAgain = true; return St.cmpBusy; }
  St.cmpBusy = (async () => {
    try {
      do {
        St.cmpAgain = false;
        const pid = C.S.pid;
        if (!pid) return;
        const c = await C.post(`/api/p/${pid}/check`, { stage: 'compare' });
        if (pid !== C.S.pid) { St.cmpAgain = true; continue; }          // another project was opened meanwhile: that one's checks
        St.cmp = c.findings || []; St.cmpDone = true;
        drawRail(); drawStep();
      } while (St.cmpAgain);
    } catch (e) { /* keep the last */ } finally { St.cmpBusy = null; }
  })();
  return St.cmpBusy;
}
export function changed() {             // after any operation (edit, undo, redo, repair)
  clearTimeout(St.timer); clearTimeout(St.cmpTimer);
  St.timer = setTimeout(() => recheck(false), 500);
  // the slower half of the checks too, once nothing changed for a moment: their warnings stayed on the page after they were put right
  const pid = C.S.pid;
  St.cmpTimer = setTimeout(() => { if (pid === C.S.pid) compareChecks(); }, 2500);
  drawStep();
}

async function runFix(f, quiet) {
  try {
    const r = await C.post(`/api/p/${C.S.pid}/repair`, { fix: f.fix });
    if (r.op) { C.play(r.op.ch, false); if (!quiet) C.toast(r.op.label); } else if (!quiet) C.toast('Nothing left to change here');
    C.setHistory(r.history);
    return !!r.op;
  } catch (e) { if (!quiet) C.toast(e.message, true); return false; }
}
const canFix = (f) => f.fix && f.fix.op && f.fix.kind === 'auto';
const autoFixable = () => findings().filter((f) => canFix(f) && f.severity !== 'info' && !QUIET.has(f.rule));
function issueEl(f) {
  const el = h(`<div class="issue ${esc(f.severity)}"><span><b>${esc(f.title)}</b>: ${esc(f.text)}${f.fix && f.fix.label && !canFix(f) ? ` <i>To put it right: ${esc(f.fix.label)}.</i>` : ''}</span></div>`);
  if (canFix(f)) el.appendChild(btn('Fix', async () => {
    const did = await runFix(f);
    await recheck(true);                       // both halves: which one a rule belongs to is not in its name
    const left = did && findings().find((x) => x.rule === f.rule && x.target === f.target && x.text === f.text);
    if (left) C.toast(`${f.title}: changed what can be changed by itself, the rest needs a look (Show)`, true);
  }, '', f.fix.label || 'Fix this for me (one undo step)'));
  if (f.where || (f.target && !/^event:/.test(f.target))) el.appendChild(btn('Show', () => C.goToFinding(f)));
  return el;
}
async function fixAll() {
  const done = [];
  for (let pass = 0; pass < 2; pass++) {
    for (const f of autoFixable()) if (await runFix(f, true)) done.push(f.title);
    await recheck(true);
  }
  const left = CHECKED.filter((s) => level(s.id) === 'bad').map((s) => s.label);
  C.toast(done.length ? `Fixed ${done.length}: ${[...new Set(done)].join(', ')}.${left.length ? ' Still to do: ' + left.join(', ') : ''}`
    : (left.length ? 'Nothing more I can fix by myself: ' + left.join(', ') : 'Nothing to fix'));
}

// ------------------------------------------------------------------------------------------------ rail
function sub(id) {
  const t = C.S.docs.track, sc = C.S.docs.scene;
  const L = (t.line && t.line.points) || [];
  switch (id) {
    case 'overview': return t.info?.name || '';
    case 'surfaces': return `${Object.values(sc.nodes).filter((n) => n.collision && !n.deleted).length} pieces cars touch`;
    case 'look': return `${Object.keys(sc.materials).length} materials`;
    case 'ai': return L.length ? `${(lapLen() / 1000).toFixed(2)} km line` : 'no racing line';
    case 'pits': return `${(t.pit?.stalls || []).length} stalls`;
    case 'start': return t.sf && t.sf.l ? 'start/finish line set' : 'no start/finish line';
    case 'info': return `${Object.values(t.events || {}).filter((e) => e && e.enabled !== false).length} races`;
    case 'names': { const se = C.S.docs.settings || {}, lg = se.logos || {};
      const n = [lg.track?.image, lg.events?.Cup?.image, se.menu_picture, se.loading_picture].filter(Boolean).length;
      return `${t.info?.name || ''}${n ? ` · ${n} own picture${n > 1 ? 's' : ''}` : ''}`; }
    case 'build': return BUILD.state === 'running' ? `building… ${fmtTime((Date.now() - BUILD.started) / 1000)}` : BUILD.mod ? 'built ✓' : '';
  }
  return '';
}
function drawRail() {
  const r = document.getElementById('rail');
  if (!r || !C.S.docs) return;
  const ok = CHECKED.filter((s) => level(s.id) === 'ok').length;
  r.innerHTML = `<div class="prog">Steps checked ${ok}/${CHECKED.length}<div class="bar2"><i style="width:${ok / CHECKED.length * 100}%"></i></div></div>`;
  STEPS.forEach((s, i) => {
    const lv = i === 0 || s.id === 'build' ? '' : level(s.id);
    const b = h(`<button class="step ${lv} ${St.tab === s.id ? 'on' : ''}" title="${esc(s.label)}"><span class="n">${lv === 'ok' ? '✓' : i + 1}</span>
      <span class="l">${esc(s.label)}<small>${esc(sub(s.id))}</small></span></button>`);
    b.onclick = () => show(s.id);
    r.appendChild(b);
  });
  r.appendChild(h('<div class="sepr"></div>'));
  const sc = h(`<button class="step ${St.tab === 'scene' ? 'on' : ''}" title="Every object in the scene"><span class="n">▦</span><span class="l">All objects<small>${Object.keys(C.S.docs.scene.nodes).length} objects</small></span></button>`);
  sc.onclick = () => show('scene');
  r.appendChild(sc);
  r.appendChild(h(`<div class="legend"><div><i style="background:var(--ok)"></i>Looks good</div><div><i style="background:var(--warn)"></i>Have a look</div><div><i style="background:var(--bad)"></i>Needs fixing</div></div>`));
}

// ------------------------------------------------------------------------------------------------ switching steps
export function show(id) {
  const prev = St.tab;
  St.tab = id;
  const S = C.S;
  if (prev === 'surfaces' && id !== 'surfaces') { setShade(St.shadeBefore); if (S.vp.brush) S.vp.setBrush(null); }
  if (id === 'surfaces' && prev !== 'surfaces') { St.shadeBefore = S.vp.opt.shade; setShade('surf'); }
  if (prev === 'sky' && id !== 'sky') skyPreview(false);
  const want = TRACK_STEPS.has(id) ? 'track' : 'objects';
  if (S.mode !== want && !(id === 'scene' && S.mode === 'mesh')) C.setEditMode(want);
  document.getElementById('objtools').classList.toggle('hidden', id !== 'scene');
  const objs = id === 'scene' || id === 'look';
  document.getElementById('objpanel').classList.toggle('hidden', !objs);
  document.getElementById('stepcol').classList.toggle('objs', objs);
  document.getElementById('l-tabs').classList.toggle('hidden', id === 'look');
  const tab = id === 'look' ? 'materials' : id === 'scene' && prev !== 'scene' ? 'objects' : null;
  if (tab && S.leftTab !== tab) document.querySelector(`#l-tabs [data-tab="${tab}"]`).click();
  drawRail(); drawStep();
  document.getElementById('step').scrollTop = 0;
}
export function current() { return St.tab; }

export function setShade(v) {
  C.S.vp.setOption('shade', v);
  for (const b of document.querySelectorAll('#g-shade button')) b.classList.toggle('on', b.dataset.v === v);
}

function panel(b, id, title, intro) {
  const lv = level(id), F = issues(id);
  const pill = id === 'overview' || id === 'scene' ? '' : `<span class="pill ${lv}">${{ ok: 'Looks good', warn: 'Have a look', bad: 'Needs fixing' }[lv]}</span>`;
  b.appendChild(h(`<div class="step-head"><h2>${title}</h2>${pill}</div>`));
  if (intro) b.appendChild(h(`<p class="intro">${intro}</p>`));
  for (const f of F) b.appendChild(issueEl(f));
}
function nextBar(b, id) {
  const i = STEPS.findIndex((s) => s.id === id);
  const bar = h('<div class="nextbar"></div>');
  if (i > 0) bar.appendChild(btn('◀ ' + esc(STEPS[i - 1].label), () => show(STEPS[i - 1].id)));
  if (i < STEPS.length - 1) bar.appendChild(btn('Next: ' + esc(STEPS[i + 1].label) + ' ▶', () => show(STEPS[i + 1].id), 'primary'));
  b.appendChild(bar);
}
function drawStep() {
  const b = document.getElementById('step');
  if (!b || !C.S.docs) return;
  const keep = b.scrollTop;
  const open = [...b.querySelectorAll('details')].map((d) => d.open);
  b.innerHTML = '';
  ({ overview: tabOverview, surfaces: tabSurfaces, look: tabLook, ai: tabAI, pits: tabPits, start: tabStart, info: tabInfo, names: tabNames,
    build: tabBuild, scene: tabScene })[St.tab](b);
  [...b.querySelectorAll('details')].forEach((d, k) => { if (open[k]) d.open = true; });
  b.scrollTop = keep;
}

// ------------------------------------------------------------------------------------------------ helpers on the docs
function lapLen() {
  const P = (C.S.docs.track.line && C.S.docs.track.line.points) || [];
  let s = 0; for (let i = 0; i < P.length; i++) { const a = P[i], c = P[(i + 1) % P.length]; s += Math.hypot(c[0] - a[0], c[1] - a[1], c[2] - a[2]); }
  return s;
}
function lineLap() {
  const L = C.S.docs.track.line || {}, P = L.points || [], V = L.speed;
  if (!V || V.length !== P.length || !P.length) return null;
  let t = 0; for (let i = 0; i < P.length; i++) { const a = P[i], c = P[(i + 1) % P.length]; t += Math.hypot(c[0] - a[0], c[1] - a[1], c[2] - a[2]) / Math.max(V[i], 0.1); }
  return t;
}
async function setSettings(set) {
  try {
    const r = await C.post(`/api/p/${C.S.pid}/settings`, { set });
    if (r.op) C.play(r.op.ch, false);
    C.setHistory(r.history);
  } catch (e) { C.toast(e.message, true); }
}
function setInfo(k, v) {
  const I = C.S.docs.track.info || {};
  if (I[k] === v) return;
  const ch = { doc: 'track', path: ['info', k], new: v };
  if (k in I) ch.old = I[k];
  return C.apply('Track details: ' + k, [ch]);
}
function setEvents(ev) {
  const old = C.S.docs.track.events || {};
  return C.apply('Races', [{ doc: 'track', path: ['events'], old, new: ev }]);
}
function pick(kind, i) {
  const S = C.S;
  if (S.mode !== 'track') C.setEditMode('track');
  S.vp.te.select({ kind, i }); S.tsel = { kind, i }; C.renderProps();
  const p = S.vp.te.list(kind)[i];
  if (p) S.vp.lookAt(p, kind === 'camera' ? 60 : 40);
}
const fmtTime = (sec) => { sec = Math.max(0, Math.round(sec)); return `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, '0')}`; };

// ------------------------------------------------------------------------------------------------ 1 Overview
function tabOverview(b) {
  const t = C.S.docs.track, I = t.info || {}, sc = C.S.docs.scene, src = C.S.header?.source || {};
  b.appendChild(h(`<div class="hero"><b>${esc(I.name || C.S.header?.name || '')}</b>
    <div>${esc(KIND_NAME[I.kind] || I.kind || '')} · ${(+I.length_mi || lapLen() / 1609.34).toFixed(3)} mi · from ${esc(SOURCE_NAME[src.kind] || src.kind || 'import')}</div></div>`));
  const base = findings().find((f) => f.rule === 'H-02' && f.severity === 'info');
  const lap = lineLap();
  const tiles = h('<div class="tiles"></div>');
  for (const [k, v] of [['Length', `${(lapLen() / 1000).toFixed(2)} km`], ['AI line lap', lap ? `${lap.toFixed(1)} s` : 'worked out at build'],
    ['Pit stalls', (t.pit?.stalls || []).length], ['Objects', Object.keys(sc.nodes).length],
    ['Built inside', base ? base.text.replace(/^built inside Heat 5's /, '').replace(/ \(.*$/, '') : '…'], ['Races', Object.values(t.events || {}).filter((e) => e && e.enabled !== false).length]])
    tiles.appendChild(h(`<div><span>${esc(k)}</span><b>${esc(v)}</b></div>`));
  b.appendChild(tiles);
  const ok = CHECKED.filter((s) => level(s.id) === 'ok').length;
  b.appendChild(h(`<div class="muted small">Steps checked: ${ok} of ${CHECKED.length}</div>`));
  b.appendChild(h(`<div class="bar2"><i style="width:${ok / CHECKED.length * 100}%"></i></div>`));
  const open = CHECKED.filter((s) => level(s.id) !== 'ok');
  if (!open.length) b.appendChild(h('<div class="issue ok"><span>Every step looks good. Build the track when you are ready.</span></div>'));
  const list = h('<div class="checklist"></div>');
  for (const s of open) {
    const F = issues(s.id);
    const ck = h(`<div class="ck ${level(s.id)}"><span class="dot"></span><div class="t"><b>${esc(s.label)}</b><div>${esc(F.map((f) => f.title).join(' · '))}</div></div><span class="muted">▶</span></div>`);
    ck.onclick = () => show(s.id);
    list.appendChild(ck);
  }
  b.appendChild(list);
  const nFix = autoFixable().length;
  if (nFix) b.appendChild(btn(`Fix everything I can (${nFix})`, fixAll, 'primary big'));
  const first = open[0] || STEPS[STEPS.length - 1];
  b.appendChild(btn(`Start with: ${esc(first.label)} ▶`, () => show(first.id), nFix ? 'big' : 'primary big'));
  const m = more();
  m.appendChild(row(btn('Check everything again', () => recheck(true), '', 'Runs every check, including the comparison with the import (a few seconds)')));
  m.appendChild(row(btn('All checks in one list…', () => C.showIssues())));
  m.appendChild(h('<p class="muted small">The view shows the track as the source game draws it: the same textures, detail layers and colours. The build turns them into Heat 5 materials.</p>'));
  b.appendChild(m);
}

// ------------------------------------------------------------------------------------------------ 2 Surfaces
function tabSurfaces(b) {
  const S = C.S, t = S.docs.track, nodes = S.docs.scene.nodes;
  panel(b, 'surfaces', 'Surfaces', 'Every piece a car can touch has a surface type. It decides the grip, the sound and what counts as the track. '
    + 'The view is coloured by type: if a piece has the wrong colour, click it and choose the right type on the right.');
  const counts = {};
  for (const n of Object.values(nodes)) if (n.collision && !n.deleted) counts[n.collision] = (counts[n.collision] || 0) + 1;
  const list = h('<div class="list"></div>');
  const names = Object.keys(t.surfaces || {}).concat(Object.keys(counts).filter((k) => !(t.surfaces || {})[k]));
  import('./viewport.js').then(({ surfColor }) => {
    for (const k of names) {
      if (!counts[k]) continue;
      const c = surfColor(k).map((x) => Math.round(x * 255));
      const s = (t.surfaces || {})[k] || {};
      const li = h(`<div class="li" title="Select every ${esc(s.label || k)} piece"><span class="swatch" style="background:rgb(${c})"></span><b style="flex:1">${esc(s.label || k)}</b><span class="pill">${counts[k]}</span></div>`);
      li.onclick = () => C.select(Object.keys(nodes).filter((id) => nodes[id].collision === k && !nodes[id].deleted), false);
      list.appendChild(li);
    }
  });
  b.appendChild(list);
  b.appendChild(h('<p class="muted small">Click a row to select every piece of that type. Grey pieces are scenery only: cars pass through them.</p>'));
  const seam = more('Gaps between surfaces');
  seam.appendChild(h('<p class="muted small">Gaps between road pieces, and grass or apron lying in the road, make cars bump. The repair closes the gaps and drops overlapped grass / apron 3 cm under the road.</p>'));
  const seamF = findings().find((f) => f.rule === 'C-04');
  if (seamF) seam.appendChild(h(`<div class="muted small">Last check: ${esc(seamF.text)}</div>`));
  const out = h('<div></div>');
  const show = (r) => { if (!r) return; const rep = r.report || r; out.innerHTML = `<div class="muted small">${rep.gaps} gaps · ${rep.overlap_vertices} overlapping vertices in ${rep.overlap_meshes} meshes${rep.repaired_meshes != null ? ` · ${rep.repaired_meshes} meshes repaired` : ''}</div>`; };
  seam.appendChild(row(btn('Look for gaps', async () => show(await C.trackTool('seam_scan', {}, true))), btn('Repair them', async () => { show(await C.trackTool('seam_repair')); recheck(true); })));
  seam.appendChild(out);
  b.appendChild(seam);
  const g = more('Shape the ground');
  g.appendChild(h('<p class="muted small">A brush for the ground: click the ground in the view. Each click is one undo step; buildings and trees on it move with it.</p>'));
  const on = h(`<label class="chk"><input type="checkbox" ${S.vp.brush ? 'checked' : ''}> Brush on</label>`);
  const tb = S.tb;
  const mode = field('Brush', tb.mode, (v) => { tb.mode = v; }, { options: [['raise', 'Raise'], ['lower', 'Lower'], ['flatten', 'Flatten (to where you click)'], ['smooth', 'Smooth']] });
  g.appendChild(on); g.appendChild(mode);
  g.appendChild(slider('Size', tb.radius, 2, 80, 1, (v) => `${v} m`, (v) => { tb.radius = v; if (S.vp.brush) S.vp.setBrush({ radius: v }); }));
  g.appendChild(slider('Strength', tb.strength, 0.1, 3, 0.1, (v) => v.toFixed(1), (v) => { tb.strength = v; }, 'Metres for raise / lower; up to 1 for flatten and smooth'));
  g.appendChild(h(`<label class="chk" style="margin-top:6px"><input type="checkbox" ${tb.include_road ? 'checked' : ''}> Change the road too</label>`));
  g.lastChild.querySelector('input').onchange = (e) => { tb.include_road = e.target.checked; };
  on.querySelector('input').onchange = (e) => {
    if (e.target.checked) { C.setEditMode('track'); S.vp.setBrush({ radius: tb.radius }); }
    else { S.vp.setBrush(null); C.setEditMode('objects'); }
  };
  b.appendChild(g);
  nextBar(b, 'surfaces');
}

// ------------------------------------------------------------------------------------------------ 3 Textures
function tabLook(b) {
  const sc = C.S.docs.scene;
  const nTex = new Set(); for (const m of Object.values(sc.materials)) for (const v of Object.values(m.tex || {})) if (v) nTex.add(v);
  panel(b, 'look', 'Textures', 'The materials of the track, drawn as the source game draws them (base texture, detail layers, colour). '
    + 'Click a material below to see and change it on the right. Your edits are kept apart from the import, so you can always go back.');
  b.appendChild(stat('Materials', Object.keys(sc.materials).length));
  b.appendChild(stat('Textures', nTex.size || '—'));
  nextBar(b, 'look');
}

// ------------------------------------------------------------------------------------------------ 4 AI & racing line
// Heat 5 (studio/h5/aitune.py): speed / corner speed / wall room / smoothing go into the track itself (ghost speeds, AI line);
// passing and AI grip go into slot.txt "ai.*" lines, applied for this track only by H5TrackStudio.TrackAI.dll (an H5 Core
// plugin the build puts in the mod).
const AI_DEF = { speed: 1, corner: 1, wall_gap: 0, smooth: 0, aggression: 1, grip: 1 };
const AI_PRESETS = [['stock', 'Stock', 'As the base track has it', { ...AI_DEF }],
  ['clean', 'Clean', 'Tidy, room from the walls, careful passing', { speed: 1.0, corner: 1.0, wall_gap: 1.0, smooth: 0.4, aggression: 0.75, grip: 1.05 }],
  ['racy', 'Racy', 'A bit quicker, passes sooner', { speed: 1.02, corner: 1.03, wall_gap: 0.5, smooth: 0.3, aggression: 2.0, grip: 1.05 }],
  ['wild', 'Wild', 'Fast, on the edge, three wide', { speed: 1.04, corner: 1.05, wall_gap: 0.3, smooth: 0.2, aggression: 3.5, grip: 1.08 }]];
const pct = (v) => (v >= 1 ? '+' : '') + Math.round((v - 1) * 100) + '%';
// corner by corner (studio/h5/corners.py): settings.ai_corners = [{at: the corner's middle, f: speed factor}]
function cornerBox(s) {
  const S = C.S, box = h('<div class="box"><div class="bh"><b>Corner by corner</b><span class="pill blue">in the track</span></div></div>');
  const cs = St.ai?.corners, set = (s.ai_corners || []).filter((x) => x && x.at);
  if (!cs) { box.appendChild(h('<p class="muted small">Looking for the corners…</p>')); return box; }
  if (!cs.length) { box.appendChild(h('<p class="muted small">No corners found on the racing line.</p>')); return box; }
  const near = (c, x) => Math.hypot(c.at[0] - x.at[0], c.at[2] - x.at[2]);
  const mine = (c) => set.find((x) => near(c, x) < 80 && cs.every((o) => near(o, x) >= near(c, x)));
  const go = (i) => { St.corner = i; if (i != null) S.vp.lookAt(cs[i].at, Math.max(90, Math.min(260, cs[i].radius * 1.6))); drawStep(); };
  const put = (c, f) => { const old = mine(c), rest = set.filter((x) => x !== old); setSettings({ ai_corners: Math.abs(f - 1) < 0.005 ? rest : rest.concat([{ at: c.at, f }]) }); };
  box.appendChild(h('<p class="muted small" style="margin:0 0 6px">Click a corner to see it, then make the AI faster or slower there. The rest of the lap stays as it is.</p>'));
  const list = h('<div class="corners"></div>');
  cs.forEach((c, i) => {
    const f = mine(c)?.f || 1;
    list.appendChild(btn(`T${c.n}${f !== 1 ? ' ' + pct(f) : ''}`, () => go(i), (St.corner === i ? 'on ' : '') + (f > 1 ? 'up' : f < 1 ? 'down' : ''), `${c.name}: ${c.dir}, ${c.deg}°`));
  });
  box.appendChild(list);
  const c = cs[St.corner];
  if (c) {
    const f = mine(c)?.f || 1, mph = (v) => (c.mph ? ` · about ${Math.round(c.mph * v)} mph` : '');
    box.appendChild(slider(`${c.name} (${c.dir})`, f, 0.7, 1.2, 0.01, (v) => (v === 1 ? 'normal' : pct(v)) + mph(v), (v) => put(c, v),
      'Left = slower, less grip. Right = faster, more grip. They brake for a slower corner on their own.'));
    const n = cs.length;
    box.appendChild(row(btn('‹ Turn before', () => go((St.corner + n - 1) % n)), btn('Next turn ›', () => go((St.corner + 1) % n))));
    if (f !== 1) box.appendChild(btn(`${c.name} back to normal`, () => put(c, 1), 'full'));
  }
  if (set.length > 1 || (set.length && !(c && mine(c)))) box.appendChild(btn('All corners back to normal', () => setSettings({ ai_corners: [] }), 'full'));
  return box;
}

function tabAI(b) {
  const S = C.S, s = S.docs.settings || {}, t = S.docs.track, L = t.line || {};
  const A = Object.assign({}, AI_DEF, s.ai || {});
  panel(b, 'ai', 'AI &amp; racing line', 'How the AI drives your track: how fast, where on the road and how hard they race. The yellow line is their racing line: '
    + 'drag a point to move it (the line next to it follows). Start with a preset, then fine-tune.');
  for (const f of infos('ai')) b.appendChild(issueEl(f));
  if ((L.points || []).length < 3) { nextBar(b, 'ai'); return; }
  const setAI = (patch) => setSettings({ ai: Object.assign({}, A, patch) });
  const cur = AI_PRESETS.find((p) => Object.keys(AI_DEF).every((k) => Math.abs((p[3][k] ?? 0) - (A[k] ?? 0)) < 1e-6));
  const pres = h('<div class="seg full small"></div>');
  for (const [k, lab, tip, val] of AI_PRESETS) { const x = btn(lab, () => setAI(val), cur?.[0] === k ? 'on' : '', tip); pres.appendChild(x); }
  b.appendChild(pres);
  b.appendChild(h(`<p class="muted small" style="margin:4px 0 0">${cur ? esc(cur[2]) : 'Your own mix'}</p>`));
  const pace = h('<div class="box"><div class="bh"><b>Pace</b><span class="pill blue">in the track</span></div></div>');
  pace.appendChild(slider('AI speed', A.speed, 0.8, 1.2, 0.01, (v) => v === 1 ? 'normal' : pct(v), (v) => setAI({ speed: v }),
    'Their target speed all round the lap.'));
  pace.appendChild(slider('Corner speed', A.corner, 0.85, 1.2, 0.01, (v) => v === 1 ? 'normal' : pct(v), (v) => setAI({ corner: v }),
    'Only the slow parts of the lap: higher = more speed through corners.'));
  const lap = lineLap();
  pace.appendChild(stat('Racing line', `${(lapLen() / 1000).toFixed(3)} km · ${L.points.length} points`));
  if (lap) pace.appendChild(stat('Lap at the line speeds', `${lap.toFixed(2)} s · ${(Math.min(...L.speed) * MPH).toFixed(0)}–${(Math.max(...L.speed) * MPH).toFixed(0)} mph`));
  else pace.appendChild(stat('Speeds', 'worked out at build'));
  b.appendChild(pace);
  b.appendChild(cornerBox(s));
  const line = h('<div class="box"><div class="bh"><b>Racing line</b><span class="pill blue">in the track</span></div></div>');
  line.appendChild(slider('Room from the walls', A.wall_gap, 0, 4, 0.1, (v) => v ? `${v.toFixed(1)} m` : 'as drawn', (v) => setAI({ wall_gap: v }),
    'Keeps their line this much further from walls and the track edge.'));
  line.appendChild(slider('Smoother line', A.smooth, 0, 1, 0.05, (v) => v ? `${Math.round(v * 100)}%` : 'as drawn', (v) => setAI({ smooth: v }),
    'Irons out wobbles in the line (never off the road).'));
  line.appendChild(h('<p class="muted small" style="margin:6px 0 0">Applied when the track is built: the line drawn here stays as it is.</p>'));
  b.appendChild(line);
  const race = h('<div class="box"><div class="bh"><b>Racing</b><span class="pill blue">uses a plugin when changed</span></div></div>');
  const base = St.ai?.base || {};
  const hys = base.pass_hys && base.pass_hys[0] != null ? ` (the base track: ${(+base.pass_hys[0]).toFixed(1)}–${(+base.pass_hys[1]).toFixed(1)} s before a pass)` : '';
  race.appendChild(slider('Passing', A.aggression, 0.5, 4, 0.05, (v) => v === 1 ? 'as the base track' : `${v.toFixed(2)}×`, (v) => setAI({ aggression: v }),
    'Higher = they commit to a pass sooner and need less of a speed edge to try one; from 1.5× they stop lifting three wide.' + hys));
  race.appendChild(slider('AI grip', A.grip, 0.85, 1.3, 0.01, (v) => v === 1 ? 'normal' : pct(v), (v) => setAI({ grip: v }),
    'Extra grip only the AI gets: lets them hold their speed through corners.'));
  race.appendChild(h('<p class="muted small" style="margin:6px 0 0">These two are applied in the game by <b>H5TrackStudio.TrackAI.dll</b>, which the build puts in the mod only when you change one of them (H5 Core starts it). Other tracks are not touched.</p>'));
  b.appendChild(onDirt() ? h('<p class="muted small">Passing and AI grip can\'t be set for dirt tracks.</p>') : race);
  if (!St.ai) C.get(`/api/p/${S.pid}/ai`).then((r) => { St.ai = r; if (St.tab === 'ai') drawStep(); }).catch(() => {});
  const m = more('Edit the line by hand');
  m.appendChild(slider('Reach when dragging', S.vp.te.brush.line, 0, 150, 5, (v) => `${v} m`, (v) => { S.vp.te.brush.line = v; }));
  const st = h(`<label class="chk" style="margin:8px 0"><input type="checkbox" ${S.settle === false ? '' : 'checked'}> Put moved points on the road</label>`);
  st.querySelector('input').onchange = (e) => { S.settle = e.target.checked; };
  m.appendChild(st);
  m.appendChild(row(btn('Settle everything onto the road', () => C.trackTool('drape_all'), '', 'Every line point, stall and the start line onto the collision surface'),
    btn('Measure the edges again', () => C.trackTool('measure_widths'), '', 'Racing-surface edges measured again from the road under the whole line')));
  m.appendChild(row(btn('Even spacing', () => runFix({ fix: { kind: 'auto', op: 'resample_line' } })),
    btn('Work the speeds out again', () => runFix({ fix: { kind: 'auto', op: 'work_out_speeds' } }), '', 'Clears the line speeds: the build works them out from the line')));
  m.appendChild(h('<p class="muted small">Click a point of the line to see its width and speed, and to raise, bank or widen the road there.</p>'));
  b.appendChild(m);
  nextBar(b, 'ai');
}


// ------------------------------------------------------------------------------------------------ 5 Pit road
function baseStalls() { return St.fit?.ranked?.find((x) => x.id === St.fit.use)?.stalls || 40; }
function tabPits(b) {
  const S = C.S, p = S.docs.track.pit || {};
  panel(b, 'pits', 'Pit road', 'The light blue line is the pit lane AI line: the path the cars drive through the pits, from entry to exit. '
    + 'Drag its points to move it (each pulls its neighbours along; the reach is in More tools). The blue dots are your stalls; the '
    + 'orange boxes and white boards are what Heat 5 puts there: where each car stops and its pit sign. Drag a blue dot and its box '
    + 'follows (moving one sideways moves the whole row: Heat 5 parks every car at the same distance from the lane). '
    + 'Heat 5 uses as many stalls as the base track has: the build adds any missing ones along the pit lane.');
  for (const f of infos('pits')) b.appendChild(issueEl(f));
  let len = 0; const ln = p.lane || []; for (let i = 1; i < ln.length; i++) len += Math.hypot(ln[i][0] - ln[i - 1][0], ln[i][1] - ln[i - 1][1], ln[i][2] - ln[i - 1][2]);
  const need = baseStalls();
  b.appendChild(stat('Pit lane', ln.length > 1 ? `${len.toFixed(0)} m` : 'none'));
  b.appendChild(stat('Pit stalls', `${(p.stalls || []).length} (the base track has ${need})`));
  b.appendChild(field('The stalls are on the', p.side || 'right', (v) => C.trackSet('Pit side', ['pit', 'side'], v), { options: [['right', 'right of the pit lane'], ['left', 'left of the pit lane']] }));
  b.appendChild(h('<h4>Stalls</h4>'));
  const cnt = h(`<input type="number" value="${need}" style="width:70px">`);
  b.appendChild(row(btn('Fill the stalls to', () => C.trackTool('fill_stalls', { count: parseInt(cnt.value) || need }), 'primary', 'Evenly along the pit lane, between the first and last stall'), cnt));
  const m = more();
  m.appendChild(row(btn(`Lay out ${need} new stalls along the lane`, () => runFix({ fix: { kind: 'auto', op: 'lay_out_stalls', count: need } }))));
  m.appendChild(slider('Reach when dragging the pit lane', S.vp.te.brush.pit, 0, 60, 2, (v) => `${v} m`, (v) => { S.vp.te.brush.pit = v; }));
  m.appendChild(row(btn('Level the ground under the pit lane', () => C.trackTool('level_pit'), '', 'Smooth, level ground under the pit lane (the racing surface is not touched)')));
  m.appendChild(h('<p class="muted small">Every build checks each stall (ground under the car, nothing above it, no wall in the way) and slides a blocked one along the lane.</p>'));
  b.appendChild(m);
  if (!St.fit) loadFit();
  nextBar(b, 'pits');
}

// ------------------------------------------------------------------------------------------------ 6 Start line
function tabStart(b) {
  const S = C.S, t = S.docs.track;
  panel(b, 'start', 'Start line', 'The checkered line is where laps are timed: it should cross the whole track at the painted start line. '
    + 'Drag either end to move it. The starting grid comes from the base track, moved onto your start line.');
  const sf = t.sf;
  b.appendChild(stat('Start/finish line', sf && sf.l ? `${Math.hypot(sf.l[0] - sf.r[0], sf.l[2] - sf.r[2]).toFixed(1)} m wide` : 'none'));
  b.appendChild(row(btn(sf ? 'Put it across the track at the line start' : 'Place the line', () => runFix({ fix: { kind: 'auto', op: 'auto_sf' } }), sf ? '' : 'primary'),
    ...(sf && sf.l ? [btn('Go to the line', () => pick('sf', 0))] : [])));
  b.appendChild(h('<p class="muted small">Heat 5 times pit stops across this line too: the build extends it across the pit lane.</p>'));
  nextBar(b, 'start');
}

// ------------------------------------------------------------------------------------------------ 9 Track details
// races on dirt? the user's choice, else what the import found (the same rule as studio/h5/dirt.py)
function onDirt() {
  const own = (C.S.docs.settings || {}).h5_surface;
  return own === 'dirt' || own === 'asphalt' ? own === 'dirt' : (C.S.docs.track.info || {}).surface === 'dirt';
}
const seriesHere = () => (onDirt() ? [['Dirt', 'Dirt Series']] : SERIES);
function defaultEvent(key, I) {
  if (key === 'Dirt') {
    const mi = Math.max(+I.length_mi || 0.5, 0.1);
    const laps = mi < 0.65 ? 100 : mi < 0.85 ? 80 : Math.min(80, Math.max(10, Math.round(55 / mi)));
    return { enabled: true, name: `${I.short || I.name} ${laps}`, laps, stages: [Math.max(1, Math.round(laps * 0.3)), Math.max(2, Math.round(laps * 0.6))] };
  }
  const cup = { road: 220, short: 250, superspeedway: 500 }[I.kind] || 300;
  const miles = cup * ({ Cup: 1, OReilly: 0.6, Truck: 0.5 }[key] || 0.5);
  const laps = Math.min(key === 'Cup' ? 500 : 300, Math.max(10, Math.round(miles / Math.max(+I.length_mi || 1, 0.1))));
  const shown = Math.round(miles / 25) * 25 || Math.round(miles);
  return { enabled: true, name: `${I.short || I.name} ${shown}`, laps, stages: [Math.max(1, Math.round(laps * 0.25)), Math.max(2, Math.round(laps * 0.5))] };
}
function tabInfo(b) {
  const t = C.S.docs.track, I = t.info || {};
  panel(b, 'info', 'Track details', 'Where the track is, what kind it is, and the race each series runs here. The track gets a race in the career of every series below the first time the game starts with it. Its name and pictures are the next step.');
  for (const f of infos('info')) b.appendChild(issueEl(f));
  const g = h('<div class="grid2"></div>');
  g.appendChild(field('City', I.city, (v) => setInfo('city', v)));
  g.appendChild(field('State / region', I.state, (v) => setInfo('state', v)));
  g.appendChild(field('Country', I.country, (v) => setInfo('country', v)));
  g.appendChild(field('Kind of track', I.kind, (v) => setInfo('kind', v), { options: [['road', 'Road course'], ['oval', 'Oval (1-2 mi)'], ['short', 'Short track (under 1 mi)'], ['superspeedway', 'Superspeedway']] }));
  g.appendChild(field('Length (mi)', I.length_mi, (v) => setInfo('length_mi', v), { type: 'number', step: 0.001 }));
  g.appendChild(field('Turns', I.num_turns, (v) => setInfo('num_turns', v), { type: 'number' }));
  const se = C.S.docs.settings || {};
  const found = I.surface || (C.S.docs.track.info ? 'asphalt' : '');
  g.appendChild(field('Racing surface', se.h5_surface || '', async (v) => { await setSettings({ h5_surface: v }); drawStep(); },
    { options: [['', `As imported (${found})`], ['asphalt', 'Asphalt'], ['dirt', 'Dirt']] }));
  g.appendChild(field('Trees and grass', se.trees_3d === 'flat' || se.trees_3d === false ? 'flat' : '', (v) => setSettings({ trees_3d: v }),
    { options: [['', '3D near the track'], ['flat', 'Flat, as in the original']] }));
  g.appendChild(field('Day or night', se.time_of_day || 'day', async (v) => { await setSettings({ time_of_day: v }); drawStep(); },
    { options: [['day', 'Day'], ['night', 'Night'], ['both', 'Day and night']] }));
  b.appendChild(g);
  if (se.time_of_day === 'night') b.appendChild(h('<p class="muted small">Practice and qualifying are in the evening, the race starts at dusk and ends in the dark. The track and what stands beside it are lit like Heat 5\'s own night races, and the track\'s lamps glow.</p>'));
  if (se.time_of_day === 'both') b.appendChild(h('<p class="muted small">One zip with two tracks in the game: this one by day, and the same name with Night after it, raced under lights.</p>'));
  if (onDirt()) b.appendChild(h('<p class="muted small">A dirt track races in Heat 5\'s Dirt series (at most 24 cars) and in Cup, Xfinity and Trucks (up to 40), all with the game\'s own dirt physics: the stock cars drive like its Trucks do at Eldora. No pit stops, as on the game\'s own dirt tracks.</p>'));
  const gears = !onDirt();                   // the Dirt series brings its own setups
  if (gears) b.appendChild(h('<h4>Car setups and gearing</h4>'));
  if (gears) b.appendChild(h('<p class="muted small">Cars start from the base track\'s own setups (the same kind of track), and the build gears them for this track: top gear runs out at the end of the longest straight. Leave the box empty for that, or put in your own final-drive multiplier (above 1 = shorter gears, below 1 = taller).</p>'));
  if (gears) b.appendChild(field('Final drive × (empty = automatic)', se.gear_scale ?? '', (v) => setSettings({ gear_scale: v ? Math.min(1.5, Math.max(0.6, v)) : '' }), { type: 'number', step: 0.01 }));
  b.appendChild(h('<h4>Races</h4>'));
  const ev = t.events || {};
  const list = seriesHere();
  if (!list.some(([k]) => ev[k])) {
    b.appendChild(row(btn('Fill in a race for every series', () => setEvents(Object.assign({}, ev, Object.fromEntries(list.map(([k]) => [k, defaultEvent(k, I)])))), 'primary')));
  } else {
    b.appendChild(h('<p class="muted small">Stage 1 / Stage 2 = the lap each stage ends on (blank for no stages).</p>'));
    for (const [key, lab] of list) {
      const e = ev[key];
      const put = (patch) => setEvents(Object.assign({}, ev, { [key]: Object.assign({}, e || defaultEvent(key, I), patch) }));
      const box = h(`<div class="gate-card"><label class="chk"><input type="checkbox" ${e && e.enabled !== false ? 'checked' : ''}> <b>${esc(lab)}</b></label></div>`);
      box.querySelector('input').onchange = (x) => put({ enabled: x.target.checked });
      if (e) {
        box.appendChild(field('Race name', e.name, (v) => put({ name: v })));
        const g2 = h('<div class="grid3"></div>');
        g2.appendChild(field('Laps', e.laps, (v) => put({ laps: Math.round(v || 0) }), { type: 'number' }));
        g2.appendChild(field('Stage 1', e.stages?.[0] ?? '', (v) => put({ stages: [v || 0, e.stages?.[1] || 0].filter((x) => x > 0) }), { type: 'number' }));
        g2.appendChild(field('Stage 2', e.stages?.[1] ?? '', (v) => put({ stages: [e.stages?.[0] || 0, v || 0].filter((x) => x > 0) }), { type: 'number' }));
        box.appendChild(g2);
      }
      b.appendChild(box);
    }
  }
  nextBar(b, 'info');
}

// ------------------------------------------------------------------------------------------------ 8 Build
async function loadFit() {
  try { St.fit = await C.get(`/api/p/${C.S.pid}/donorfit`); } catch (e) { St.fit = { ranked: [], error: e.message }; }
  // the viewport draws Heat 5's own pit boxes (car spot + pit sign) from the base track's pit facts
  if (C.S.vp && C.S.vp.te) { C.S.vp.te.h5pit = St.fit.pit || null; C.S.vp.te.draw(); }
  if (['build', 'pits'].includes(St.tab)) drawStep();
}
async function loadPaths() {
  try { St.paths = (await C.get('/api/status')).paths; } catch (e) { St.paths = {}; }
  if (St.tab === 'build') drawStep();
}
async function loadMine() {
  try { St.builds = (await C.get(`/api/p/${C.S.pid}/builds`)).builds; } catch (e) { St.builds = []; }
  if (St.tab === 'build' || St.tab === 'names') drawStep();
}
function drawBuildStatus() {
  const box = document.getElementById('build-status');
  const top = document.getElementById('b-build');
  if (top) top.textContent = BUILD.state === 'running' ? `Building… ${fmtTime((Date.now() - BUILD.started) / 1000)}` : BUILD.state === 'done' && BUILD.mod ? 'Built ✓' : 'Build ▶';
  const out = document.getElementById('build-log');
  if (out && out.textContent.length !== BUILD.log.length) { out.textContent = BUILD.log; out.scrollTop = 1e9; }
  if (!box) return;
  if (BUILD.state === 'running') {
    const last = BUILD.log.trim().split('\n').filter((l) => l.startsWith('==')).pop() || 'Starting';
    box.innerHTML = `<div class="issue info" style="display:block"><b>Building</b> · ${esc(last.replace(/^=+\s*/, ''))}<br><span class="muted small">running for ${fmtTime((Date.now() - BUILD.started) / 1000)}</span></div>`;
    box.firstElementChild.appendChild(btn('Stop the build', async () => { if (BUILD.job && confirm('Stop the build?')) await C.post(`/api/job/${BUILD.job}/cancel`, {}); }, 'danger'));
  } else if (BUILD.state === 'done') {
    box.innerHTML = `<div class="issue ok" style="display:block"><b style="font-size:15px">✓ The track is ready</b> (took ${fmtTime(BUILD.secs)})<br>
      ${BUILD.zip ? `H5 Core mod zip: <code style="word-break:break-all">${esc(BUILD.zip)}</code><br>` : ''}
      Add it in the Heat 5 Mod Manager (<b>Mods Folder… &gt; Add zip</b>), then start the game.</div>`;
    if (BUILD.zip) box.firstElementChild.appendChild(btn('Fine-tune it in the Track Line Editor', () => C.openLineEditor(BUILD.zip, () => { St.builds = null; loadMine(); }), 'primary'));
    if (BUILD.zip || BUILD.mod) box.firstElementChild.appendChild(btn('Show in Explorer', () => C.post('/api/reveal', { path: BUILD.zip || BUILD.mod }).catch((e) => C.toast(e.message, true))));
  } else if (BUILD.state === 'failed') {
    box.innerHTML = `<div class="issue bad" style="display:block"><b>The build stopped</b><br>${esc(BUILD.error || '')}<br><span class="small">Open the build log below: its last lines say why.</span></div>`;
  } else box.innerHTML = '';
}
async function runBuild(full = false) {
  if (BUILD.state === 'running') return;
  Object.assign(BUILD, { state: 'running', log: '', started: Date.now(), zip: null, mod: null, error: null });
  clearInterval(BUILD.timer); BUILD.timer = setInterval(() => { drawBuildStatus(); if (St.tab !== 'build') drawRail(); }, 1000);
  drawBuildStatus();
  try {
    const { job } = await C.post(`/api/p/${C.S.pid}/build`, full ? { full: true } : {});
    BUILD.job = job;
    const j = await C.followJob(job, (lines) => { BUILD.log += lines.join('\n') + '\n'; drawBuildStatus(); });
    BUILD.secs = (Date.now() - BUILD.started) / 1000;
    if (j.status === 'done') { BUILD.state = 'done'; BUILD.zip = j.result?.zip || null; BUILD.mod = j.result?.mod || null;
      C.toast(`The track is ready in ${Math.round(BUILD.secs)} s${j.result?.reused?.length ? ' (unchanged parts reused)' : ''}`); }
    else { BUILD.state = 'failed'; BUILD.error = j.error; C.toast('The build failed', true); }
  } catch (e) { BUILD.state = 'failed'; BUILD.error = e.message; C.toast(e.message, true); }
  BUILD.job = null; clearInterval(BUILD.timer);
  St.builds = null; loadMine();
  drawBuildStatus(); drawRail(); if (St.tab === 'build') drawStep();
}
function tabBuild(b) {
  const S = C.S, s = S.docs.settings || {};
  panel(b, 'build', 'Build the track', 'Makes an H5 Core mod zip: add it in the Heat 5 Mod Manager (Mods Folder… > Add zip). '
    + 'The track gets its own place in the game and a race in ' + (onDirt() ? 'the Dirt, Cup, Xfinity and Truck careers' : 'the Cup, Xfinity and Truck careers') + ': no stock track is replaced.');
  // the one setting
  const P = St.paths;
  const ob = h(`<div class="box"><div class="bh"><b>Finished tracks go to</b></div><div class="muted small" style="word-break:break-all">${esc(P ? P.output_dir : '…')}</div></div>`);
  ob.appendChild(row(btn('Change…', async () => { const r = await C.changeOutput(); if (r) { St.paths = null; St.builds = null; loadPaths(); loadMine(); recheck(false); } }),
    ...(P && P.output_dir ? [btn('Open the folder', () => C.post('/api/reveal', { path: P.output_dir }).catch((e) => C.toast(e.message, true)))] : [])));
  if (P && P.check) {
    const found = P.check.h5_game_dir;
    ob.appendChild(h(found ? `<div style="margin-top:8px"><b>Heat 5</b><div class="muted small" style="word-break:break-all">${esc(P.h5_game_dir)}</div></div>`
      : `<div class="issue bad"><span>${esc(C.NO_GAME)}</span></div>`));
    ob.appendChild(row(btn(found ? 'Change Heat 5 folder…' : 'Choose the Heat 5 folder…', async () => { if (await C.changeGame()) { St.paths = null; St.fit = null; loadPaths(); recheck(false); } })));
  }
  b.appendChild(ob);
  if (!P) loadPaths();
  // the base track
  const fit = St.fit;
  const use = fit?.ranked?.find((x) => x.id === fit.use);
  if (fit?.checking) {
    b.appendChild(h(`<div class="issue info" style="display:block"><b>Checking which base track fits…</b> ${use ? `(best fit so far: ${esc(use.name)})` : ''}<br>
      <span class="muted small">The base track needs enough colliders for this track's collision, so the studio works the collision out first (a minute or so, once; the build reuses it).</span></div>`));
    clearTimeout(St.fitPoll);
    St.fitPoll = setTimeout(() => { if (St.tab === 'build') { St.fit = null; loadFit(); } }, 4000);
  } else if (use) b.appendChild(h(`<div class="issue info" style="display:block"><b>Built inside: ${esc(use.name)}</b> ${s.h5_donor_choice && !fit.choice_problem ? '(your choice)' : `(picked automatically${fit.why ? ': ' + esc(fit.why) : use.why?.length ? ': ' + esc(use.why.join(', ')) : ''})`}<br>
    <span class="muted small">Heat 5 has no way to make a new scene, so the track is written into a copy of a stock track (its physics, AI, grid, cameras and race settings). Its scenery is replaced by yours; the stock track itself stays as it is in the game.</span></div>`));
  else if (!fit) loadFit();
  const open = CHECKED.map((st) => [st, level(st.id)]).filter((x) => x[1] !== 'ok');
  if (!open.length) b.appendChild(h('<div class="issue ok"><span>Every step looks good.</span></div>'));
  for (const [st, lv] of open) {
    const el = h(`<div class="issue ${lv}"><span><b>${esc(st.label)}</b>: ${esc(issues(st.id)[0]?.title || '')}</span></div>`);
    el.appendChild(btn('Open', () => show(st.id)));
    b.appendChild(el);
  }
  const blocked = findings().some((f) => f.blocks && f.severity === 'bad');
  const go = btn('Build the track', () => { if (blocked && !confirm('Some checks still stop the build. Build anyway? (the build checks again and may stop)')) return; runBuild(); }, 'primary big');
  go.disabled = BUILD.state === 'running';
  b.appendChild(go);
  b.appendChild(h('<div id="build-status"></div>'));
  b.appendChild(h('<p class="muted small">The first build takes a few minutes. After that only what changed is built again: a new name or picture takes seconds, a racing line taught from your laps about a minute. You can keep working in other steps meanwhile.</p>'));
  const lg = h('<details class="adv"><summary>Build log</summary></details>');
  lg.appendChild(h(`<pre class="log" id="build-log">${esc(BUILD.log)}</pre>`));
  b.appendChild(lg);
  drawBuildStatus();
  const mine = St.builds || [];
  if (mine.length) {
    b.appendChild(h('<h4>Built</h4>'));
    b.appendChild(h('<p class="muted small">Something not right when you race it? The <b>Track Line Editor</b> fixes the finished track without building again: slow the AI in one corner, close a hole with an invisible wall, move the AI line, pit road, cameras, crowd or lights.</p>'));
    for (const z of mine) {
      const li = h(`<div class="box" style="padding:8px 10px"><div><b>${esc(z.name)}</b> <span class="tag">${esc(z.version || '?')}</span> <span class="muted small">${esc(z.built || '')} · ${(z.size / 1e6).toFixed(0)} MB</span></div><div class="muted small" style="word-break:break-all">${esc(z.zip || z.folder)}</div></div>`);
      li.appendChild(row(...(z.zip ? [btn('Track Line Editor', () => C.openLineEditor(z.zip, () => { St.builds = null; loadMine(); }))] : []),
        btn('Show in Explorer', () => C.post('/api/reveal', { path: z.zip || z.folder }).catch((e) => C.toast(e.message, true)))));
      b.appendChild(li);
    }
  } else if (St.builds === null) loadMine();
  const m = more('Build options');
  const D = (fit?.ranked || []);
  m.appendChild(field('Base track', s.h5_donor_choice || '', async (v) => { await setSettings({ h5_donor_choice: v }); St.fit = null; loadFit(); },
    { options: [['', 'Automatic (best fit)']].concat(D.map((d) => [d.id, `${d.name} · ${d.kind}${d.length_mi ? ' ' + d.length_mi.toFixed(2) + ' mi' : ''}${d.stalls ? ` · ${d.stalls} stalls` : ''}${d.proven ? ' · ports ran on it in game' : ''}`])) }));
  m.appendChild(field('Track version', s.version || '0.1.0', (v) => setSettings({ version: v.trim() })));
  m.appendChild(row(btn('Save a version of the project…', async () => {
    const label = prompt('Name for this version:', 'Version'); if (!label) return;
    try { const r = await C.post(`/api/p/${S.pid}/version`, { label }); C.toast(`Saved version ${r.version.n ?? ''}`); } catch (e) { C.toast(e.message, true); }
  }), btn('Presets and layouts…', () => C.showSettings())));
  m.appendChild(h('<p class="muted small">Full rebuild: builds every part again instead of reusing what did not change (if something looks stale in the game).</p>'));
  m.appendChild(row(btn('Full rebuild', () => { if (confirm('Build every part again (a few minutes)?')) runBuild(true); })));
  b.appendChild(m);
  nextBar(b, 'build');
}

// ------------------------------------------------------------------------------------------------ All objects
function tabScene(b) {
  b.appendChild(h('<div class="step-head"><h2>All objects</h2></div>'));
  b.appendChild(h('<p class="intro">Everything in the scene. Select an object to move, hide or delete it (W E R: move, rotate, scale on the bar over the view; G: grab it like Blender, then X / Y / Z for one axis, type metres, Enter to drop, Esc to cancel. The red / green / blue lines show the axes). '
    + 'Assets places more copies of a model; Materials changes how things look. <b>Edit mesh</b> works on one object’s vertices, edges and faces.</p>'));
}

// ------------------------------------------------------------------------------------------------ wiring
export function initSteps(ctx) {
  C = ctx;
  for (const x of document.querySelectorAll('#g-shade button')) x.onclick = () => setShade(x.dataset.v);
  document.getElementById('b-build').onclick = () => show('build');
  document.getElementById('b-fit').onclick = () => C.S.vp.frameAll();
  document.getElementById('b-top').onclick = () => C.setView(C.S.vp.view === 'top' ? 'persp' : 'top');
  document.getElementById('b-mesh').onclick = () => C.setEditMode(C.S.mode === 'mesh' ? 'objects' : 'mesh');
  document.getElementById('b-help').onclick = () => C.modal('Controls', `<table class="keys">
    <tr><th colspan="2">Moving around</th></tr>
    <tr><td>Hold right mouse, or left drag on empty space</td><td>Look around from where you are (the mouse hides and locks to the view; mouse up = look up)</td></tr>
    <tr><td>&nbsp;&nbsp;… + W A S D, Q E</td><td>Fly while you look (Shift = faster; the arrow keys and PgUp PgDn work any time)</td></tr>
    <tr><td>Alt + drag</td><td>Orbit round the point you are looking at</td></tr>
    <tr><td>Middle drag, or Shift + drag</td><td>Slide the view</td></tr>
    <tr><td>Mouse wheel</td><td>Zoom in / out on the point under the mouse</td></tr>
    <tr><td>F</td><td>Go to the selected thing</td></tr>
    <tr><th colspan="2">Editing</th></tr>
    <tr><td>Left click</td><td>Select (Ctrl + click adds; Alt + click picks the single mesh)</td></tr>
    <tr><td>Drag a handle (line point, stall, gate end…)</td><td>Move it</td></tr>
    <tr><td>W / E / R</td><td>Move / rotate / scale objects (All objects)</td></tr>
    <tr><td>H</td><td>Hide / show</td></tr>
    <tr><td>Delete</td><td>Delete (objects can be restored)</td></tr>
    <tr><td>Ctrl + D / Ctrl + G</td><td>Duplicate / group</td></tr>
    <tr><td>Tab</td><td>Edit the selected object's mesh</td></tr>
    <tr><td>Esc</td><td>Clear the selection</td></tr>
    <tr><td>Ctrl + Z / Ctrl + Y</td><td>Undo / redo</td></tr></table>`);
}
export function openSteps(header) {
  C.S.header = header;
  St.pre = []; St.cmp = []; St.cmpDone = false; St.builds = null; St.fit = null; St.ai = null; St.paths = null;
  Object.assign(BUILD, { state: 'idle', log: '', zip: null, mod: null, error: null });
  const I = C.S.docs.track.info || {}, src = header.source || {};
  document.getElementById('p-sub').textContent = `${KIND_NAME[I.kind] || I.kind || ''} · ${(+I.length_mi || 0).toFixed(2)} mi · ${SOURCE_NAME[src.kind] || src.kind || ''}`;
  setShade('tex');
  St.tab = 'overview';
  show('overview');
  recheck(true);
  loadFit();
}


// ------------------------------------------------------------------------------------------------ Track details: name, logos, menu picture
function pictureInput(name, onDone) {
  const inp = h('<input type="file" accept="image/*" style="display:none">');
  inp.onchange = () => {
    const f = inp.files[0];
    if (!f) return;
    const rd = new FileReader();
    rd.onload = async () => {
      try { const r = await C.post(`/api/p/${C.S.pid}/picture`, { name, data: rd.result }); await onDone(r); }
      catch (e) { C.toast(e.message, true); }
    };
    rd.readAsDataURL(f);
  };
  return inp;
}
const artUrl = (p) => p ? `/api/p/${C.S.pid}/art/${encodeURIComponent(p.split(/[\\/]/).pop())}?v=${Date.now() % 1e7}` : '';
// ------------------------------------------------------------------------------------------------ Name & pictures (before the build)
const PICS = [
  // key, label, what the game uses it for, size the build makes, logo (fitted, see-through) or picture (cropped to fill)
  ['track', 'Track logo', 'Track select and race menus', 'logo.png', '1024 × 256-ish, PNG with a see-through background', true],
  ['event', 'Race (event) logo', 'The race in every series the track is in', 'event_logo.png', 'PNG with a see-through background', true],
  ['menu', 'Menu picture', 'Track select screen', 'track_image.png', '1600 × 776 (cropped to fill)', false],
  ['loading', 'Loading screen', 'While the track loads (the menu picture when left empty)', 'loading.png', '1920 × 934 (cropped to fill)', false],
];
function tabNames(b) {
  const t = C.S.docs.track, I = t.info || {}, se = C.S.docs.settings || {}, lg = se.logos || {};
  panel(b, 'names', 'Name & pictures', 'What the track is called in Heat 5 and the pictures the game shows for it. Left empty, the build draws them from the name and the built track.');
  b.appendChild(field('Track name', I.name, (v) => setInfo('name', v)));
  b.appendChild(field('Short name (menus, race names)', I.short, (v) => setInfo('short', v)));
  b.appendChild(h(`<p class="muted small">The finished zip is named after the track name (<b>${esc((I.name || '').replace(/[<>:"/\\|?*]+/g, ' ').trim() || '…')}.zip</b>). Renaming it keeps the same track in the game: a new build replaces the old zip.</p>`));
  const evs = lg.events || {}, tl = lg.track || {}, ec = evs.Cup || {};
  const cur = { track: tl.image, event: ec.image, menu: se.menu_picture, loading: se.loading_picture };
  const set = {
    track: (p) => setSettings({ logos: Object.assign({}, lg, { track: Object.assign({}, tl, { image: p || undefined }) }) }),
    event: (p) => setSettings({ logos: Object.assign({}, lg, { events: Object.assign({}, evs, { Cup: Object.assign({}, ec, { image: p || undefined }) }) }) }),
    menu: (p) => setSettings({ menu_picture: p || '' }),
    loading: (p) => setSettings({ loading_picture: p || '' }),
  };
  const grid = h('<div class="pics"></div>');
  for (const [k, label, use, built, hint, logo] of PICS) {
    const mine = cur[k];
    const src = mine ? artUrl(mine) : `/api/p/${C.S.pid}/built_ui/${built}?v=${Date.now() % 1e7}`;
    const card = h(`<div class="pic-card ${logo ? 'logo' : ''}"><div class="pv"><img alt=""><span class="muted small none">${mine ? '' : 'drawn when you build'}</span></div>
      <div class="pic-t"><b>${esc(label)}</b> <span class="tag">${mine ? 'yours' : 'drawn'}</span></div>
      <div class="muted small">${esc(use)}<br>${esc(hint)}</div><div class="row"></div></div>`);
    const img = card.querySelector('img');
    img.onload = () => { card.querySelector('.none').textContent = ''; };
    img.onerror = () => { img.remove(); };
    img.src = src;
    const inp = pictureInput(k === 'track' ? 'logo_track' : k === 'event' ? 'logo_Cup' : k + '_picture', (x) => set[k](x.path));
    card.appendChild(inp);
    card.querySelector('.row').append(btn(mine ? 'Change' : 'Use my own picture', () => inp.click(), 'small'));
    if (mine) card.querySelector('.row').append(btn('Back to drawn', () => set[k](''), 'small'));
    grid.appendChild(card);
  }
  b.appendChild(grid);
  b.appendChild(h('<p class="muted small">Pictures are fitted to the size Heat 5 uses: logos keep their see-through background, the menu and loading pictures are cropped to fill. PNG, JPG, WebP, BMP or TGA.</p>'));
  if ((St.builds || []).length) {
    // already built once: only the menu art, slot and zip are made again (seconds)
    const q = btn('Rebuild the zip with these (seconds)', () => runBuild(), 'primary');
    q.disabled = BUILD.state === 'running';
    b.appendChild(row(q));
    b.appendChild(h('<p class="muted small">Then add the new zip in the Heat 5 Mod Manager again (it replaces the old one).</p>'));
  } else if (St.builds === null) loadMine();
  nextBar(b, 'names');
}
