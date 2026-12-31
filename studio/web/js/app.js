// Heat 5 Track Studio 2 page: home (projects + Track Library), editor shell (outliner, properties, history, toolbar).
// Every change goes to the server as an operation; the page applies it to its own copy only after the server accepted it.
import { get, post, dget, dput, MISSING, followJob } from './api.js';
import { initSteps, openSteps, changed as stepsChanged } from './steps.js';
import { Viewport, PREVIEW_V } from './viewport.js';
import { KIND_NAME } from './trackedit.js';

const $ = (s, el = document) => el.querySelector(s);
const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const CATEGORIES = ['surface', 'terrain', 'wall', 'barrier', 'fence', 'grandstand', 'building', 'vegetation', 'sign', 'light', 'pit', 'prop', 'sky', 'other'];
const KIND_ICON = { group: '▸', mesh: '■', placement: '◆' };

const S = { pid: null, docs: null, sel: [], open: new Set(), vp: null, hist: null, busy: false };
window.__studio = S;          // for debugging in the dev tools

function toast(msg, err) {
  const t = $('#toast');
  t.textContent = msg; t.className = 'toast' + (err ? ' err' : '');
  clearTimeout(toast.t); toast.t = setTimeout(() => t.classList.add('hidden'), err ? 6000 : 2500);
}

function modal(title, html) {
  $('#m-title').textContent = title;
  $('#m-body').innerHTML = html;
  $('#modal').classList.remove('hidden');
  return $('#m-body');
}
$('#m-close').onclick = () => $('#modal').classList.add('hidden');

// ================================================================ what's new
const mdLine = (t) => esc(t).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/`([^`]+)`/g, '<code>$1</code>').replace(/(^|[\s(])\*([^*\s][^*]*)\*/g, '$1<i>$2</i>');
const noteBody = (s) => `${s.intro ? `<p class="intro">${mdLine(s.intro)}</p>` : ''}<ul>${s.items.map((i) => (i.startsWith('# ') ? `</ul><p class="grp">${mdLine(i.slice(2))}</p><ul>` : `<li>${mdLine(i)}</li>`)).join('')}</ul>`;
function whatsNew(r, show) {
  const top = r.notes.filter((s) => show.includes(s.version)), old = r.notes.filter((s) => !show.includes(s.version));
  const m = modal(r.updated ? 'Track Studio was updated' : r.welcome ? 'Welcome to Heat 5 Track Studio' : "What's new", `<div class="wn">
    ${r.updated ? '<div class="again"><b>Your finished tracks don\'t change by themselves.</b> Open a project and press Build to get the fixes, then add the new zip in the Heat 5 Mod Manager.</div>' : ''}
    ${r.welcome ? '<p class="muted">What is in every version so far. Click the version number at the top to read this again.</p>' : ''}
    ${top.map((s) => `<h3>${esc(s.version)}${s.version === r.version ? '<span class="muted">this version</span>' : ''}</h3>${noteBody(s)}`).join('') || '<p class="muted">No notes for this version.</p>'}
    ${old.map((s) => `<details><summary>${esc(s.version)}</summary>${noteBody(s)}</details>`).join('')}
    <div class="end"><button class="primary" id="wn-ok">${r.updated || r.welcome ? 'Got it' : 'Close'}</button></div></div>`);
  m.scrollTop = 0;
  $('#wn-ok', m).onclick = () => $('#m-close').click();
}
$('#ver').onclick = async () => {
  try { const r = await get('/api/whats_new'); whatsNew(r, r.notes.map((s) => s.version)); } catch (e) { toast(e.message, true); }
};
$('#mk-shortcut').onclick = async () => {
  const b = $('#mk-shortcut'); b.disabled = true;
  try { await post('/api/shortcut'); toast('Heat 5 Track Studio is on your desktop now'); } catch (e) { toast(e.message, true); } finally { b.disabled = false; }
};
async function whatsNewOnce() {              // at the first start and after an update: once, on the home page
  const r = await get('/api/whats_new');
  if (r.show.length) whatsNew({ ...r, updated: !r.new_user, welcome: r.new_user }, r.show);
  if (r.show.length) await post('/api/whats_new/seen');
}

// ================================================================ home
async function showHome() {
  if (S.pid) { await post(`/api/p/${S.pid}/flush`).catch(() => {}); await post(`/api/p/${S.pid}/close`).catch(() => {}); }
  S.pid = null; S.docs = null;
  if (S.vp) S.vp.clear();
  location.hash = '';
  $('#editor').classList.add('hidden');
  $('#home').classList.remove('hidden');
  get('/api/status').then((s) => { $('#ver').textContent = 'v' + s.version; showPaths(s.paths); });
  loadProjects();
  loadLibrary(false);
  loadBuilds();
  loadTestDrive();
}

async function loadProjects() {
  let ps;
  try { ps = await get('/api/projects'); } catch (e) { $('#projects').innerHTML = `<div class="muted">The projects could not be listed: ${esc(e.message)}</div>`; return; }
  $('#projects').innerHTML = ps.length ? ps.map((p) => `
    <div class="card" data-id="${esc(p.id)}">
      <input type="checkbox" class="ck" data-pick="${esc(p.id)}" title="Tick to build several projects in one go">
      ${p.thumb ? `<img src="/api/p/${esc(p.id)}/thumb?${Date.now()}">` : '<img>'}
      <div><div class="t">${esc(p.name)}</div>
      <div class="s">${esc(p.source.kind || '')} ${p.source.layout ? '· ' + esc(p.source.layout) : ''}</div>
      <div class="s">changed ${esc((p.modified || '').replace('T', ' '))}</div>
      ${p.broken ? `<div class="s" style="color:var(--warn)">can't be opened: ${esc(p.broken)}</div>` : p.schema !== 2 ? '<div class="s" style="color:var(--warn)">older format</div>' : ''}</div>
    </div>`).join('') : '<div class="muted">No projects yet. Import a track from the Track Library.</div>';
  for (const c of $('#projects').querySelectorAll('.card')) c.onclick = (e) => { if (!e.target.matches('.ck')) openProject(c.dataset.id); };
  const upd = () => { const n = $('#projects').querySelectorAll('.ck:checked').length; $('#pj-build').classList.toggle('hidden', !n); $('#pj-build').textContent = `Build selected (${n})`; };
  for (const c of $('#projects').querySelectorAll('.ck')) c.onchange = upd;
  upd();
  if (!ps.length) get('/api/projects/elsewhere').then((r) => {          // a freshly downloaded studio: the old one's projects
    const n = r.found.reduce((a, f) => a + f.projects.length, 0);
    if (!n || $('#projects').querySelector('.card')) return;
    $('#projects').innerHTML = `<div class="muted">No projects in this Track Studio folder yet, but ${n} ${n > 1 ? 'were' : 'was'} found in another one on this PC. <button class="primary small" id="pj-found">Show ${n > 1 ? 'them' : 'it'}</button></div>`;
    $('#pj-found').onclick = () => findProjects();
  }).catch(() => {});
}

async function findProjects(folder) {
  const m = modal('Projects missing?', '<p class="muted">Looking for other Track Studio folders…</p>');
  let r;
  try { r = await get('/api/projects/elsewhere' + (folder ? '?folder=' + encodeURIComponent(folder) : '')); } catch (e) { m.innerHTML = `<p>${esc(e.message)}</p>`; return; }
  m.innerHTML = `<p class="muted">Projects are kept inside the Track Studio folder. If you downloaded the studio again into a new folder, your projects are still in the old one.
      Tick the ones you want: they are copied here, the old ones stay where they are.</p>
    <p class="muted small">This studio keeps its projects in ${esc(r.mine)}</p>` +
    (r.found.length ? r.found.map((f, i) => `<div class="f"><b>${esc(f.folder)}</b></div>` + f.projects.map((p) => `
      <label class="f pj"><input type="checkbox" data-f="${i}" data-id="${esc(p.id)}" ${p.have || document.querySelector('#projects .card') ? '' : 'checked'}> ${esc(p.name)} <span class="muted small">changed ${esc(p.modified.replace('T', ' '))}${p.have ? ' · already here' : ''}</span></label>`).join('')).join('')
      : `<p>${folder ? 'No projects in that folder.' : 'No other Track Studio folder with projects was found in the usual places.'}</p>`) +
    `<div class="f"><button class="primary" id="pj-bring" ${r.found.length ? '' : 'disabled'}>Copy them here</button> <button id="pj-pick">Look in another folder…</button></div><div class="log hidden" id="pj-log"></div>`;
  $('#pj-pick', m).onclick = async () => { const p = (await post('/api/browse', { kind: 'folder', title: 'Pick your old Track Studio folder' }).catch(() => ({}))).path; if (p) findProjects(p); };
  $('#pj-bring', m).onclick = async () => {
    const log = $('#pj-log', m), btn = $('#pj-bring', m);
    log.classList.remove('hidden'); btn.disabled = true;
    try {
      for (let i = 0; i < r.found.length; i++) {
        const ids = [...m.querySelectorAll(`[data-f="${i}"]:checked`)].map((c) => c.dataset.id);
        if (!ids.length) continue;
        const { job } = await post('/api/projects/bring', { folder: r.found[i].folder, ids });
        const j = await followJob(job, (lines) => { log.textContent += lines.join('\n') + '\n'; log.scrollTop = 1e9; });
        if (j.status !== 'done') { log.textContent += '\nFailed: ' + j.error; break; }
      }
    } catch (e) { log.textContent += '\n' + e.message; }
    loadProjects(); loadTestDrive();
  };
}
$('#pj-find').onclick = () => findProjects();

$('#pj-build').onclick = () => {
  const ids = [...$('#projects').querySelectorAll('.ck:checked')].map((c) => c.dataset.pick);
  batchJob(`Build ${ids.length} tracks`, '/api/batch/build', { ids }, 'Each track runs the full build (checks, collision, base track, art, bundle, mod zip) one after the other.');
};

// one job running several imports / builds; the log stays open, a failed one doesn't stop the rest
function batchJob(title, url, body, note) {
  const m = modal(title, `<p class="muted">${esc(note)}</p><button class="primary" id="go">Start</button> <button id="stop" disabled>Stop after this one</button>
    <div class="log" id="blog" style="margin-top:10px"></div>`);
  $('#go', m).onclick = async () => {
    $('#go', m).disabled = true;
    const log = $('#blog', m);
    try {
      const { job } = await post(url, body);
      $('#stop', m).disabled = false;
      $('#stop', m).onclick = () => post(`/api/job/${job}/cancel`);
      const j = await followJob(job, (lines) => { log.textContent += lines.join('\n') + '\n'; log.scrollTop = 1e9; });
      log.textContent += j.status === 'done' ? '\nFinished.' : `\nStopped: ${j.error}`;
    } catch (e) { log.textContent += '\n' + e.message; }
    $('#stop', m).disabled = true;
    loadProjects(); loadBuilds(); if (LIB) loadLibrary(false);
  };
}

// ---- the one setting: where finished tracks go (everything else is found on its own; Heat 5's folder can be picked when it isn't)
export const NO_GAME = 'NASCAR Heat 5 was not found on this PC: the build needs it (it only reads its stock tracks).';
export const IN_GAME = 'This folder is inside the Heat 5 game. The studio only makes a zip: add it with the Heat 5 Mod Manager (H5 Core), and pick a folder outside the game here.';
export async function changeGame() {
  let r;
  try { r = await post('/api/browse', { kind: 'folder', title: 'Where is NASCAR Heat 5? (the folder with NASCARHeat5.exe)', start: '' }); } catch (e) { r = { path: '' }; }
  let folder = r.path;
  if (!folder && !r.native) folder = prompt('The NASCAR Heat 5 folder (the one with NASCARHeat5.exe in it):', '');
  if (!folder) return null;
  try { const o = await post('/api/game', { folder }); showPaths(o.paths); tdStatus(); toast('Heat 5 folder: ' + o.h5_game_dir); return o.h5_game_dir; }
  catch (e) { toast(e.message, true); return null; }
}
function showPaths(P) {
  if (!P) return;
  $('#out-dir').textContent = P.output_dir;
  const inGame = P.output_in_game ? `<div style="color:var(--warn)">${esc(IN_GAME)}</div>` : '';
  $('#out-found').innerHTML = inGame + (!P.check.h5_game_dir ? `<span style="color:var(--bad)">${esc(NO_GAME)}</span> <button class="small" id="game-pick">Choose the Heat 5 folder…</button>`
    : `Heat 5: ${esc(P.h5_game_dir)}${P.ac_tracks_dir ? ' · Assetto Corsa tracks found' : ''}${P.nr2003_roots.length ? ` · ${P.nr2003_roots.length} NR2003 track folder${P.nr2003_roots.length > 1 ? 's' : ''}` : ''} <button class="small" id="game-pick" title="Use another Heat 5 install">Change Heat 5 folder…</button>`);
}
export async function changeOutput() {
  const cur = $('#out-dir').textContent;
  let r;
  try { r = await post('/api/browse', { kind: 'folder', title: 'Where should finished tracks go?', start: cur }); } catch (e) { r = { path: '' }; }
  let folder = r.path;
  if (!folder && !r.native) folder = prompt('Folder for finished tracks (each track = an H5 Core mod zip):', cur);
  if (!folder) return null;
  try { const o = await post('/api/output', { folder }); showPaths(o.paths); toast('Finished tracks now go to ' + o.output_dir); loadBuilds(); return o.output_dir; }
  catch (e) { toast(e.message, true); return null; }
}
$('#out-change').onclick = changeOutput;
$('#out-found').onclick = (e) => { if (e.target.id === 'game-pick') changeGame(); };

// ---- add a track: a download (zip / 7z / rar) or a folder, dropped on the window or picked
async function addTrack(path) {
  if (!path) return;
  let d;
  try { d = await post('/api/detect', { path }); } catch (e) { toast(e.message, true); return; }
  if (d.archive) {
    const m = modal('Unpacking the download', '<div class="log" id="ulog"></div>');
    const log = $('#ulog', m);
    try {
      const { job } = await post('/api/unpack', { path: d.archive });
      const j = await followJob(job, (lines) => { log.textContent += lines.join('\n') + '\n'; log.scrollTop = 1e9; });
      if (j.status !== 'done') { log.textContent += '\nFailed: ' + j.error; return; }
      d = j.result;
    } catch (e) { log.textContent += '\n' + e.message; return; }
  }
  if (d.choices) {
    const m = modal('Which track?', `<p class="muted">${esc(d.why)}</p>` + d.choices.map((c, i) => `<div class="f"><button class="small" data-i="${i}">${esc(c.name)}</button> <span class="muted">${esc(c.label)} · ${esc(c.path)}</span></div>`).join(''));
    for (const b of m.querySelectorAll('[data-i]')) b.onclick = () => addTrack(d.choices[+b.dataset.i].path);
    return;
  }
  if (!d.kind) { modal('No track found', `<p>${esc(d.why || 'No track found here.')}</p>`); return; }
  if (d.layouts && d.layouts.length) {
    const m = modal(`Import ${d.name}`, `<p class="muted">This Assetto Corsa track has ${d.layouts.length} layouts. Which one?</p>` +
      d.layouts.map((l) => `<div class="f"><button class="small" data-l="${esc(l)}">${esc(l)}</button></div>`).join(''));
    for (const b of m.querySelectorAll('[data-l]')) b.onclick = () => importTrack({ game: d.kind, path: d.path, layout: b.dataset.l, name: `${d.name} ${b.dataset.l}` });
    return;
  }
  importTrack({ game: d.kind, path: d.path, layout: '', name: d.name });
}
$('#imp-file').onclick = async () => { const r = await post('/api/browse', { kind: 'archive', title: 'Pick a track download' }).catch(() => ({})); addTrack(r.path); };
$('#imp-folder').onclick = async () => { const r = await post('/api/browse', { kind: 'folder', title: 'Pick a track folder' }).catch(() => ({})); addTrack(r.path); };
window.studioDrop = (paths) => { window.studioDragOver(false); if (S.pid) { toast('Go back to the home page to add a track', true); return; } addTrack(paths[0]); };
window.studioDragOver = (on) => { $('#dropbox')?.classList.toggle('over', !!on); };

// ---- the NH5 Track Line Editor on a finished track (its own page over the studio's: an open project stays as it is)
export function openLineEditor(zip, after) {
  const name = String(zip).split(/[\\/]/).pop();
  const el = document.createElement('div');
  el.id = 'line-editor';
  el.innerHTML = `<header class="bar"><button class="ghost icon" title="Back to the studio">&#9664;</button><div class="tt"><span class="title">Track Line Editor</span><span class="sub">${esc(name.replace(/\.zip$/i, ''))}</span></div>
    <span class="grow"></span><span class="muted small">Works on the finished track. Building the project again makes a new track: the editor then offers to put your lines and walls back.</span></header>
    <iframe src="/lineeditor/editor.html?zip=${encodeURIComponent(name)}"></iframe>`;
  document.body.appendChild(el);
  let saved = false;
  const heard = (e) => { if (e.origin === location.origin && e.data?.lineeditor?.saved) { saved = true; toast('Saved into ' + name); } };
  addEventListener('message', heard);
  el.querySelector('button').onclick = () => {
    const w = el.querySelector('iframe').contentWindow;
    if (w.studioDirty?.() && !confirm('There are changes you have not saved into the track. Leave without saving?')) return;
    removeEventListener('message', heard); el.remove();
    loadBuilds(); if (after) after(saved);
  };
  el.querySelector('iframe').onload = (e) => e.target.contentWindow.focus();
}
$('#le-open').onclick = () => { if ($('#le-pick').value) openLineEditor($('#le-pick').value); };
$('#le-file').onclick = async () => {
  const p = (await post('/api/browse', { kind: 'archive', title: 'Pick a track zip made with the studio' }).catch(() => ({}))).path;
  if (!p) return;
  try { openLineEditor((await post('/api/lineedit/adopt', { path: p })).name); } catch (e) { toast(e.message, true); }
};

// ---- finished tracks: H5 Core mod zips in the finished-tracks folder
async function loadBuilds() {
  let b;
  try { b = (await get('/api/builds')).builds; } catch (e) { $('#builds').innerHTML = `<div class="muted">${esc(e.message)}</div>`; return; }
  const zips = b.filter((z) => z.zip), was = $('#le-pick').value;
  $('#le-pick').innerHTML = zips.length ? zips.map((z) => `<option value="${esc(z.zip)}">${esc(z.name)}</option>`).join('') : '<option value="">No finished tracks yet</option>';
  if (zips.some((z) => z.zip === was)) $('#le-pick').value = was;
  $('#le-open').disabled = !zips.length;
  $('#builds').innerHTML = b.length ? b.map((z, k) => `<div class="card">
      <div><span class="t">${esc(z.name)}</span> <span class="tag">${esc(z.version || '?')}</span></div>
      <div class="s">${z.base ? 'built inside ' + esc(z.base) + ' · ' : ''}${esc(z.built || '')} · ${(z.size / 1e6).toFixed(0)} MB</div>
      <div class="s">${esc(z.zip || z.folder)}${z.zip ? '' : ' (folder from an older build: build again for a zip)'}</div>
      <div class="row2">${z.zip ? `<button class="small" data-line="${k}" title="Fix this track: AI line, one slow corner, invisible walls, pit road, cameras, crowd, lights">Track Line Editor</button>` : ''}<button class="small" data-reveal="${k}">Show in Explorer</button>${z.zip ? `<button class="small" data-copy="${k}" title="Copy the zip's full path">Copy zip path</button>` : ''}</div>
    </div>`).join('') : '<div class="muted">No finished tracks yet. Open a project and press Build: its H5 Core mod zip lands in the folder above.</div>';
  for (const x of $('#builds').querySelectorAll('[data-reveal]')) x.onclick = () => post('/api/reveal', { path: b[+x.dataset.reveal].zip || b[+x.dataset.reveal].folder }).catch((e) => toast(e.message, true));
  for (const x of $('#builds').querySelectorAll('[data-line]')) x.onclick = () => openLineEditor(b[+x.dataset.line].zip);
  for (const x of $('#builds').querySelectorAll('[data-copy]')) x.onclick = () => { navigator.clipboard.writeText(b[+x.dataset.copy].zip).then(() => toast('Path copied'), () => prompt('Zip path:', b[+x.dataset.copy].zip)); };
}
$('#bm-refresh').onclick = loadBuilds;
$('#bm-notes').onclick = () => modal('Installing a finished track', `<p>Every track is an <b>H5 Core mod</b> zip.</p><ol>
  <li>Open the Heat 5 Mod Manager: <b>Mods Folder… &gt; Add zip</b> and pick the track's zip.</li>
  <li>Start the game: H5 Core puts the track in, and it can race in the Cup, Xfinity and Truck careers (a dirt track: in the Dirt series too), Championship seasons and Race Now.</li>
  <li>Career and Championship: the track takes a free race in the regulation seasons by itself. To choose the race, or when a season is full,
  open <b>Career Tracks…</b> in the Mod Manager, pick the season and choose the track for a race (start a new season to see it).</li>
  <li>To switch it off, untick it in the Mods Folder window.</li>
  <li>A new build of the same track replaces the old zip: add it again in the Mod Manager.</li></ol>
  <p class="muted">H5 Core must be installed. Tracks are for offline play and personal use: the art belongs to its authors.</p>`);

let LIB = null;
async function loadLibrary(refresh) {
  $('#library').innerHTML = '<div class="muted">Scanning…</div>';
  LIB = await get('/api/library' + (refresh ? '?refresh=1' : ''));
  renderLibrary();
}

function renderLibrary() {
  const f = $('#lib-filter').value.trim().toLowerCase();
  const rows = [];
  for (const t of LIB.tracks) {
    for (const l of t.layouts || []) {
      const name = l.name || t.name;
      if (f && !(`${name} ${t.id} ${t.game}`.toLowerCase().includes(f))) continue;
      const projs = (l.projects || []).filter((p) => p.schema === 2).map((p) => `<span class="tag">${esc(p.id)}</span>`).join('');
      rows.push(`<tr>
        <td><input type="checkbox" class="lck" data-path="${esc(t.path)}" data-game="${t.game}" data-layout="${esc(l.layout || '')}" data-name="${esc(name)}"></td>
        <td>${l.preview ? `<img loading="lazy" src="/api/library/preview?path=${encodeURIComponent(l.preview)}">` : ''}</td>
        <td><b>${esc(name)}</b><br><span class="tag ${t.game}">${t.game === 'ac' ? 'AC' : 'NR2003'}</span>${l.layout ? `<span class="tag">${esc(l.layout)}</span>` : ''}${esc(l.kind || '')}</td>
        <td>${l.length_m ? (l.length_m / 1609.344).toFixed(2) + ' mi' : ''}</td>
        <td>${projs}</td>
        <td><button class="small" data-path="${esc(t.path)}" data-game="${t.game}" data-layout="${esc(l.layout || '')}" data-name="${esc(name)}">Import</button></td>
      </tr>`);
    }
  }
  $('#library').innerHTML = `<table><tr><th></th><th></th><th>Track</th><th>Length</th><th>Projects</th><th></th></tr>${rows.join('')}</table>`;
  for (const b of $('#library').querySelectorAll('button[data-path]')) b.onclick = () => importTrack(b.dataset);
  const upd = () => { const n = $('#library').querySelectorAll('.lck:checked').length; $('#lib-batch').classList.toggle('hidden', !n); $('#lib-batch').textContent = `Import selected (${n})`; };
  for (const c of $('#library').querySelectorAll('.lck')) c.onchange = upd;
  upd();
}
$('#lib-batch').onclick = () => {
  const items = [...$('#library').querySelectorAll('.lck:checked')].map((c) => ({ kind: c.dataset.game, path: c.dataset.path, layout: c.dataset.layout || null, name: c.dataset.name }));
  batchJob(`Import ${items.length} tracks`, '/api/batch/import', { items }, 'Each track becomes its own project, one after the other.');
};
$('#lib-filter').oninput = () => LIB && renderLibrary();
$('#lib-refresh').onclick = () => loadLibrary(true);

async function importTrack(d) {
  const body = modal(`Import ${d.name}`, '<div class="log" id="ilog"></div>');
  const log = $('#ilog', body);
  try {
    const { job } = await post('/api/import', { kind: d.game, path: d.path, layout: d.layout || null, name: d.name });
    const j = await followJob(job, (lines) => { log.textContent += lines.join('\n') + '\n'; log.scrollTop = 1e9; });
    if (j.status === 'done') { $('#modal').classList.add('hidden'); openProject(j.result.id); }
    else log.textContent += '\nFailed: ' + j.error;
  } catch (e) { log.textContent += '\n' + e.message; }
}

// ================================================================ editor
function askTakeOver(pid, why) {
  const m = modal('This project is open in another studio', `<p>${esc(why[0].toUpperCase() + why.slice(1))}.</p>
    <p>Look for another Heat 5 Track Studio window first. <b>If there is none, you can safely take the project over:</b> a studio that crashed or
    didn't close properly left its mark on it. Nothing you saved is lost.</p>
    <p class="muted small">If another window does have it open, that window can't save this project any more.</p>
    <div class="f"><button class="primary" id="take-over">Take over</button> <button id="take-no">Cancel</button></div>`);
  $('#take-over', m).onclick = () => { $('#modal').classList.add('hidden'); openProject(pid, true); };
  $('#take-no', m).onclick = () => $('#modal').classList.add('hidden');
}
async function openProject(pid, takeOver = false) {
  let d;
  try { d = await post(`/api/p/${pid}/open`, { take_over: takeOver }); }
  catch (e) {
    if (!S.docs) $('#home').classList.contains('hidden') && showHome();      // opened by its address: not an empty window
    if (e.body?.locked && !takeOver) askTakeOver(pid, e.message); else toast(e.message, true);
    return;
  }
  S.pid = pid; S.docs = { scene: d.scene, track: d.track, settings: d.settings };
  S.sel = []; S.open = new Set(d.scene.roots.length <= 3 ? d.scene.roots : []); S.mats = null; S.matSel = null;
  location.hash = 'project=' + pid;
  $('#home').classList.add('hidden');
  $('#editor').classList.remove('hidden');
  $('#p-name').textContent = d.header.name;
  for (const n of d.notes || []) toast(n);
  if (!S.vp) S.vp = new Viewport($('#viewport'), {
    select: (ids, add) => select(ids, add),
    pickItem: (id, face) => takeItem(id, face),
    edit: (label, ch) => apply(label, ch),
    status: (t) => { $('#vp-status').textContent = t; },
    trackSelect: (h) => { S.tsel = h; renderProps(); },
    trackEdit: (c) => trackEdit(c),
    brushClick: (p) => trackTool('terrain', { center: p, ...S.tb }, true),
  });
  setHistory(d.history);
  S.vp.load(pid, S.docs.scene, S.docs.track).then(() => {});
  setEditMode('objects');
  openSteps(d.header);
  await S.vp.loading;
  setTimeout(() => post(`/api/p/${pid}/thumb`, { png: S.vp.thumbnail() }).catch(() => {}), 1500);
  $('#vp-status').textContent = `${d.counts.nodes} objects · ${d.counts.meshes} meshes · ${d.counts.materials} materials`;
}

// ---- operations
async function apply(label, ch) {
  if (S.busy) return;
  S.busy = true;
  try {
    const r = await post(`/api/p/${S.pid}/apply`, { label, ch });
    if (r.op) play(r.op.ch, false);
    setHistory(r.history);
  } catch (e) {
    toast(e.status === 409 ? 'The project changed under this edit; reloading.' : e.message, true);
    if (e.status === 409) return reload();
    S.vp.changed(ch.map((c) => ({ doc: c.doc, path: c.path })));   // put the object back where the document says
  } finally { S.busy = false; }
}

async function undoRedo(what) {
  if (S.busy || !S.pid) return;
  S.busy = true;
  try {
    const r = await post(`/api/p/${S.pid}/${what}`);
    if (r.op) { play(r.op.ch, what === 'undo'); toast((what === 'undo' ? 'Undid: ' : 'Redid: ') + r.op.label); }
    setHistory(r.history);
  } catch (e) { toast(e.message, true); } finally { S.busy = false; }
}

function play(ch, reverse) {
  const list = reverse ? [...ch].reverse() : ch;
  let whole = false;
  for (const c of list) {
    const v = reverse ? ('old' in c ? c.old : MISSING) : ('new' in c ? c.new : MISSING);
    if (!c.path.length) { whole = true; continue; }
    dput(S.docs[c.doc], c.path, v);
  }
  if (whole) return reload();
  if (list.some((c) => c.doc === 'scene' && c.path[0] === 'materials')) { S.mats = null; if (S.leftTab === 'materials') setTimeout(renderLeft, 0); }
  const res = S.vp.changed(list);
  if (res === 'rebuild') return reload();
  if (ch.some((c) => c.doc === 'track')) { S.vp.setTrack(S.docs.track); if (S.tsel) { const r = S.vp.te.range; S.vp.te.select(validTsel()); if (r && S.tsel && S.tsel.kind === 'line') S.vp.te.setRange(r.a, r.b); } }
  S.sel = S.sel.filter((id) => S.docs.scene.nodes[id]);
  renderOutliner(); renderProps();
}

async function reload() {
  const pid = S.pid, sel = S.sel, open = S.open;
  const d = await post(`/api/p/${pid}/open`);
  S.docs = { scene: d.scene, track: d.track, settings: d.settings };
  setHistory(d.history);
  await S.vp.load(pid, S.docs.scene, S.docs.track);
  S.open = open; select(sel.filter((id) => d.scene.nodes[id]), false);
}

function setHistory(h) {
  S.hist = h;
  if (S.header) stepsChanged();
  $('#b-undo').disabled = !h.undo.length;
  $('#b-redo').disabled = !h.redo.length;
  $('#b-undo').title = h.undo.length ? `Undo ${h.undo[0].label} (Ctrl+Z)` : 'Nothing to undo';   // undo list: newest first
  $('#b-redo').title = h.redo.length ? `Redo ${h.redo[0].label} (Ctrl+Y)` : 'Nothing to redo';
  const rows = [`<div class="h ${h.undo.length ? '' : 'cur'}">Import</div>`];
  [...h.undo].reverse().forEach((o, i) => rows.push(`<div class="h ${i === h.undo.length - 1 ? 'cur' : ''}">${esc(o.label)}</div>`));
  h.redo.forEach((o) => rows.push(`<div class="h redo">${esc(o.label)}</div>`));
  $('#history').innerHTML = rows.join('');
  $('#history').scrollTop = 1e9;
}

// ---- selection
function select(ids, add) {
  if (S.mode === 'mesh') setEditMode('objects');          // picking objects again leaves Mesh mode
  if (add) {
    const s = new Set(S.sel);
    for (const id of ids) s.has(id) ? s.delete(id) : s.add(id);
    S.sel = [...s];
  } else S.sel = ids;
  for (const id of S.sel) reveal(id);
  S.vp.setSelection(S.sel);
  renderOutliner(); renderProps();
  const row = S.sel.length && $(`#outliner .row[data-id="${S.sel[S.sel.length - 1]}"]`);
  if (row) row.scrollIntoView({ block: 'nearest' });
}

function reveal(id) {
  const nodes = S.docs.scene.nodes;
  for (let n = nodes[id]; n && n.parent; n = nodes[n.parent]) S.open.add(n.parent);
}

// ---- outliner (only open branches are drawn: Long Beach has ~5,000 nodes)
function renderOutliner() {
  const sc = S.docs.scene, out = [], sel = new Set(S.sel);
  const f = $('#o-filter').value.trim().toLowerCase();
  const row = (n, depth) => {
    const kids = (n.children || []).length;
    const cls = ['row', sel.has(n.id) ? 'sel' : '', n.deleted ? 'del' : '', (!n.in_game && n.kind === 'mesh') ? 'dim' : ''].join(' ');
    out.push(`<div class="${cls}" data-id="${n.id}" draggable="true" style="padding-left:${depth * 12}px">
      <span class="car">${kids ? (S.open.has(n.id) ? '▾' : '▸') : ''}</span><span class="ic">${KIND_ICON[n.kind] || ''}</span>
      <span class="nm" title="${esc(n.name)}">${esc(n.name)}${kids ? ` <span class="muted">${kids}</span>` : ''}</span>
      <span class="bt ${n.hidden ? '' : 'on'}" data-act="hidden" title="Show / hide in the viewport (H)">${n.hidden ? '◌' : '●'}</span>
      <span class="bt ${n.locked ? 'on' : ''}" data-act="locked" title="Lock (can't be picked or moved)">${n.locked ? '🔒' : '·'}</span>
    </div>`);
  };
  if (f) {
    let k = 0;
    for (const n of Object.values(sc.nodes)) {
      if (!n.name.toLowerCase().includes(f)) continue;
      if (++k > 500) { out.push('<div class="muted" style="padding:4px 10px">… more: refine the search</div>'); break; }
      row(n, 0);
    }
  } else {
    const walk = (id, depth) => {
      const n = sc.nodes[id];
      if (!n) return;
      row(n, depth);
      if (S.open.has(id)) for (const c of n.children || []) walk(c, depth + 1);
    };
    for (const id of sc.roots) walk(id, 0);
  }
  $('#outliner').innerHTML = out.join('');
}

$('#o-filter').oninput = () => renderLeft();
$('#outliner').onclick = (e) => {
  const r = e.target.closest('.row');
  if (!r) return;
  const id = r.dataset.id, n = S.docs.scene.nodes[id];
  if (e.target.classList.contains('car')) { S.open.has(id) ? S.open.delete(id) : S.open.add(id); return renderOutliner(); }
  const act = e.target.dataset.act;
  if (act) return setFlag([id], act, !n[act]);
  select([id], e.shiftKey || e.ctrlKey);
};
$('#outliner').ondblclick = (e) => { const r = e.target.closest('.row'); if (r) { select([r.dataset.id], false); S.vp.frameSelection(); } };

function setFlag(ids, key, value, label) {
  const nodes = S.docs.scene.nodes;
  const ch = ids.filter((id) => nodes[id] && nodes[id][key] !== value)
    .map((id) => ({ doc: 'scene', path: ['nodes', id, key], old: nodes[id][key], new: value }));
  if (!ch.length) return;
  const what = label || `${{ hidden: value ? 'Hide' : 'Show', locked: value ? 'Lock' : 'Unlock', deleted: value ? 'Delete' : 'Restore',
    in_game: value ? 'Put in game' : 'Leave out of game' }[key] || 'Set ' + key}`;
  apply(`${what} ${ch.length === 1 ? nodes[ch[0].path[1]].name : ch.length + ' objects'}`, ch);
}

// ---- properties
const fmt = (x) => (Math.round(x * 1000) / 1000).toString();

// Mesh mode works on one mesh: the selected one, or the only mesh inside a selected group / placement
function meshTarget() {
  const nodes = S.docs.scene.nodes;
  if (S.sel.length !== 1) return null;
  const found = [];
  const walk = (id) => { const n = nodes[id]; if (!n || n.deleted) return; if (n.kind === 'mesh' && n.mesh) found.push(n); for (const c of n.children || []) walk(c); };
  walk(S.sel[0]);
  return found.length === 1 && !(found[0].tags && found[0].tags.skinned) ? found[0] : null;
}

function renderMeshProps() {
  const el = $('#props'), me = S.vp.me, n = S.docs.scene.nodes[me.id];
  if (!n) { el.innerHTML = '<div class="info">No mesh.</div>'; return; }
  const g = me.geom, nv = g ? g.attributes.position.count : 0, nt = g && g.index ? g.index.count / 3 : 0;
  const v3 = (id, val) => `<input type="number" step="0.1" id="${id}" value="${val}" style="width:56px">`;
  el.innerHTML = `<div class="grp"><div class="gh">Mesh: ${esc(n.name)}</div>
    <div class="info">${nv.toLocaleString()} vertices · ${nt.toLocaleString()} triangles<br>Click to pick, Shift+click to add or remove. Tab or Objects leaves Mesh mode.</div>
    <div class="f"><label>Pick</label><div class="seg" id="me-mode">${['vertex', 'edge', 'face'].map((m) => `<button data-m="${m}" class="${me.mode === m ? 'on' : ''}">${m[0].toUpperCase() + m.slice(1)}</button>`).join('')}</div></div>
    <div class="f"><label>Selected</label><span>${me.count()}</span> <button class="small" id="me-all">All</button><button class="small" id="me-none">None</button></div></div>
    <div class="grp"><div class="gh">Move (metres, world)</div>
    <div class="f"><label>X Y Z</label>${v3('me-dx', 0)}${v3('me-dy', 0)}${v3('me-dz', 0)}</div>
    <div class="f"><label></label><button class="small" id="me-move">Move</button>
      <button class="small" data-nudge="0,0.1,0" title="Up 10 cm">Up 0.1</button><button class="small" data-nudge="0,-0.1,0" title="Down 10 cm">Down 0.1</button></div></div>
    <div class="grp"><div class="gh">Faces</div>
    <div class="f"><label>Extrude</label><input type="number" step="0.1" id="me-ext" value="1" style="width:70px"><button class="small" id="me-extrude">Extrude</button></div>
    <div class="f"><label></label><button class="small" id="me-del">Delete</button><button class="small" id="me-flip">Flip</button><button class="small" id="me-sep" title="Selected faces become their own object">Separate</button></div></div>
    <div class="grp"><div class="gh">Vertices</div>
    <div class="f"><label></label><button class="small" id="me-merge">Merge to centre</button></div>
    <div class="f"><label>Weld closer than</label><input type="number" step="0.001" id="me-wd" value="0.01" style="width:70px"><button class="small" id="me-weld" title="The selection, or the whole mesh when nothing is selected">Weld</button></div></div>
    <div class="grp"><div class="gh">Normals</div>
    <div class="f"><label></label><button class="small" data-nrm="smooth">Smooth</button><button class="small" data-nrm="flat">Flat</button></div>
    <div class="info">On the selected faces, or the whole mesh when none are selected.</div></div>`;
  for (const b of el.querySelectorAll('#me-mode button')) b.onclick = () => { me.setMode(b.dataset.m); };
  $('#me-all', el).onclick = () => me.selectAll();
  $('#me-none', el).onclick = () => me.clear();
  const num = (id) => parseFloat($(id, el).value) || 0;
  $('#me-move', el).onclick = () => meshOp('move', { delta: [num('#me-dx'), num('#me-dy'), num('#me-dz')] });
  for (const b of el.querySelectorAll('[data-nudge]')) b.onclick = () => meshOp('move', { delta: b.dataset.nudge.split(',').map(Number) });
  $('#me-extrude', el).onclick = () => meshOp('extrude', { distance: num('#me-ext') });
  $('#me-del', el).onclick = () => meshOp('delete');
  $('#me-flip', el).onclick = () => meshOp('flip');
  $('#me-sep', el).onclick = () => meshOp('separate');
  $('#me-merge', el).onclick = () => meshOp('merge');
  $('#me-weld', el).onclick = () => meshOp('merge', { distance: num('#me-wd') });
  for (const b of el.querySelectorAll('[data-nrm]')) b.onclick = () => meshOp('normals', { mode: b.dataset.nrm });
}

// double-click an item in a merged mesh: it becomes its own object, selected, ready to move
async function takeItem(id, face) {
  try {
    const r = await post(`/api/p/${S.pid}/meshedit`, { op: 'pick_item', id, face });
    play(r.op.ch, false); setHistory(r.history);
    toast(r.op.label + ': move it with the arrows (W rotate)');
    if (r.report && r.report.new) select([r.report.new], false);
  } catch (e) { select([id], false); toast(e.message, true); }
}

async function splitItems(ids) {
  try {
    toast('Splitting…');
    const r = await post(`/api/p/${S.pid}/meshedit`, { op: 'split', ids });
    play(r.op.ch, false); setHistory(r.history);
    toast(r.op.label + (r.report.skipped ? ` (${r.report.skipped} left: thousands of tiny bits)` : ''));
  } catch (e) { toast(e.message, true); }
}

async function meshOp(op, extra = {}, id = null, sel = null) {
  const me = S.vp.me;
  try {
    const r = await post(`/api/p/${S.pid}/meshedit`, { op, id: id || me.id, ...(sel || me.selection()), ...extra });
    play(r.op.ch, false); setHistory(r.history);
    toast(r.op.label);
    return r;
  } catch (e) { toast(e.message, true); }
}

function renderProps() {
  if (S.mode === 'track') return renderTrackProps();
  if (S.mode === 'mesh' && S.vp.me.active) return renderMeshProps();
  if (S.leftTab === 'materials' && S.matSel && S.docs.scene.materials[S.matSel]) return renderMaterialProps();
  const el = $('#props');
  const nodes = S.docs.scene.nodes;
  const sel = S.sel.map((id) => nodes[id]).filter(Boolean);
  if (!sel.length) {
    const sc = S.docs.scene;
    el.innerHTML = `<div class="info">Nothing selected. Click an object in the view or the list.<br><br>
      ${Object.keys(sc.nodes).length} objects, ${Object.keys(sc.materials).length} materials.</div>`;
    return;
  }
  const surfaces = Object.keys(S.docs.track.surfaces || {});
  const flags = (key, label) => {
    const on = sel.filter((n) => n[key]).length;
    return `<div class="f"><label>${label}</label><input type="checkbox" data-flag="${key}" ${on === sel.length ? 'checked' : ''}
      ${on && on < sel.length ? 'data-mixed="1"' : ''}></div>`;
  };
  const same = (k) => sel.every((n) => n[k] === sel[0][k]) ? sel[0][k] : undefined;
  let h = '';
  if (sel.length === 1) {
    const n = sel[0];
    const e = new (S.vp.objs.get(n.id).rotation.constructor)().setFromQuaternion(S.vp.objs.get(n.id).quaternion.clone().fromArray(n.r), 'YXZ');
    const deg = [e.x, e.y, e.z].map((r) => r * 180 / Math.PI);
    h += `<div class="grp"><div class="f"><label>Name</label><input type="text" id="p-nm" value="${esc(n.name)}"></div>
      <div class="info">${esc(n.kind)}${n.src ? ' · from ' + esc(n.src.kind) + ' ' + esc(n.src.ref || '') : ''}</div></div>
      <div class="grp"><div class="gh">Transform (local, metres / degrees)</div>
      ${['t', 'rot', 's'].map((k) => {
        const v = k === 't' ? n.t : k === 's' ? n.s : deg;
        return `<div class="f"><label>${{ t: 'Position', rot: 'Rotation', s: 'Scale' }[k]}</label><div class="xyz">
          ${v.map((x, i) => `<input type="text" data-tr="${k}" data-i="${i}" value="${fmt(x)}">`).join('')}</div></div>`;
      }).join('')}
      <div class="f"><label></label><button class="small" id="p-reset">Back to imported</button></div></div>`;
  } else h += `<div class="grp"><b>${sel.length} objects</b></div>`;
  const cat = same('category');
  h += `<div class="grp"><div class="gh">Object</div>
    <div class="f"><label>Category</label><select id="p-cat">${cat === undefined ? '<option value="">(mixed)</option>' : ''}
      ${CATEGORIES.map((c) => `<option ${c === cat ? 'selected' : ''}>${c}</option>`).join('')}</select></div>
    ${flags('in_game', 'In game')}
    <div class="f"><label>Collision</label><select id="p-col">${same('collision') === undefined ? '<option value="?">(mixed)</option>' : ''}
      <option value="">none</option>${surfaces.map((s) => `<option ${s === same('collision') ? 'selected' : ''}>${s}</option>`).join('')}</select></div>
    ${flags('hidden', 'Hidden')}${flags('locked', 'Locked')}${flags('shadows', 'Shadows')}
    <div class="f"><label></label><button class="small" id="p-del">${sel.every((n) => n.deleted) ? 'Restore' : 'Delete'}</button>
      <button class="small" id="p-dup" title="Ctrl+D">Duplicate</button><button class="small" id="p-grp" title="Ctrl+G">Group</button>
      ${sel.length === 1 && sel[0].kind === 'group' ? '<button class="small" id="p-ungrp" title="Ctrl+Shift+G">Ungroup</button>' : ''}</div>
    <div class="f"><label></label><button class="small" id="p-save-asset" title="Keep a copy in the asset library, to place in any project">Save to asset library</button>
      ${sel.length >= 2 && sel.every((n) => n.kind === 'mesh' && n.mesh) ? '<button class="small" id="p-join" title="One mesh from the selected objects (they need the same material); the first keeps its name and place">Join</button>' : ''}
      ${meshTarget() ? '<button class="small" id="p-meshedit" title="Edit vertices, edges and faces (Tab)">Edit mesh</button>' : ''}</div>
    <div class="f"><label></label><button class="small" id="p-split" title="Every separate item in it (each camper, pole, cone…) becomes its own object you can move. Tip: double-click one item to take just that one out">Split into items</button></div>
    <div class="info small">Double-click any item in the view to make just that one its own object.</div></div>`;
  if (sel.length === 1) {
    const n = sel[0];
    const m = n.material && S.docs.scene.materials[n.material];
    const o = S.vp.objs.get(n.id);
    const g = o && o.geometry && o.geometry.index ? `${o.geometry.attributes.position.count.toLocaleString()} vertices, ${(o.geometry.index.count / 3).toLocaleString()} triangles` : '';
    if (n.kind === 'mesh') {
      h += `<div class="grp"><div class="gh">Mesh</div><div class="info">${g}${n.lod ? `<br>LOD ${n.lod[0]}–${n.lod[1]} m` : ''}
        ${n.tags && n.tags.skinned ? '<br>skinned (left out of the build)' : ''}</div></div>`;
      if (m) h += `<div class="grp"><div class="gh">Material</div><div class="f">
        ${m.tex && m.tex.diffuse ? `<img class="tex" src="/api/p/${S.pid}/tex/${m.tex.diffuse}?max=256&v=${PREVIEW_V}">` : ''}
        <div class="info">${esc(m.name)}<br>${esc(m.shader || '')} · ${esc(m.blend)}${m.two_sided ? ' · two sided' : ''}</div></div></div>`;
    }
  }
  el.innerHTML = h;
  for (const c of el.querySelectorAll('input[data-mixed]')) c.indeterminate = true;
  for (const c of el.querySelectorAll('input[data-flag]')) c.onchange = () => setFlag(S.sel, c.dataset.flag, c.checked);
  $('#p-cat', el).onchange = (e) => { if (e.target.value) setFlag(S.sel, 'category', e.target.value, `Category ${e.target.value}:`); };
  $('#p-col', el).onchange = (e) => { if (e.target.value !== '?') setFlag(S.sel, 'collision', e.target.value || null, `Collision ${e.target.value || 'none'}:`); };
  $('#p-del', el).onclick = () => setFlag(S.sel, 'deleted', !sel.every((n) => n.deleted));
  $('#p-split', el) && ($('#p-split', el).onclick = () => splitItems(S.sel.slice()));
  $('#p-dup', el).onclick = duplicateSel;
  $('#p-grp', el).onclick = groupSel;
  if ($('#p-ungrp', el)) $('#p-ungrp', el).onclick = ungroupSel;
  if ($('#p-join', el)) $('#p-join', el).onclick = async () => {
    const r = await meshOp('join', { ids: S.sel }, S.sel[0], {});
    if (r) select([S.sel[0]], false);
  };
  if ($('#p-meshedit', el)) $('#p-meshedit', el).onclick = () => setEditMode('mesh');
  $('#p-save-asset', el).onclick = async () => {
    const name = prompt('Name in the asset library:', sel.length === 1 ? sel[0].name : 'Asset');
    if (!name) return;
    try {
      const r = await post(`/api/p/${S.pid}/save_asset`, { ids: S.sel, name });
      toast(`Saved to the asset library: ${r.asset.name} (${r.asset.tris.toLocaleString()} triangles)`);
      S.assets = null; if (S.leftTab === 'assets') renderLeft();
    } catch (e) { toast(e.message, true); }
  };
  if (sel.length === 1) {
    const n = sel[0];
    const nm = $('#p-nm', el);
    nm.onchange = () => { const v = nm.value.trim(); if (v && v !== n.name) apply(`Rename ${n.name}`, [{ doc: 'scene', path: ['nodes', n.id, 'name'], old: n.name, new: v }]); };
    for (const inp of el.querySelectorAll('input[data-tr]')) inp.onchange = () => editTransform(n, inp);
    $('#p-reset', el).onclick = () => resetTransform(n);
  }
}

async function editTransform(n, inp) {
  const k = inp.dataset.tr, i = +inp.dataset.i, v = parseFloat(inp.value);
  if (!isFinite(v)) return renderProps();
  if (k === 't' || k === 's') {
    const nv = [...n[k]]; nv[i] = v;
    return apply(`${k === 't' ? 'Move' : 'Scale'} ${n.name}`, [{ doc: 'scene', path: ['nodes', n.id, k], old: n[k], new: nv }]);
  }
  const vals = [...$('#props').querySelectorAll('input[data-tr="rot"]')].map((x) => parseFloat(x.value) * Math.PI / 180);
  const o = S.vp.objs.get(n.id);
  const e = new (o.rotation.constructor)(vals[0], vals[1], vals[2], 'YXZ');
  const q = new (o.quaternion.constructor)().setFromEuler(e);
  apply(`Rotate ${n.name}`, [{ doc: 'scene', path: ['nodes', n.id, 'r'], old: n.r, new: q.toArray().map((x) => Math.round(x * 1e6) / 1e6) }]);
}

async function resetTransform(n) {
  const src = await get(`/api/p/${S.pid}/source/scene`);
  const s = src.nodes[n.id];
  if (!s) return toast('This object was not in the import.', true);
  const ch = ['t', 'r', 's'].filter((k) => JSON.stringify(s[k]) !== JSON.stringify(n[k]))
    .map((k) => ({ doc: 'scene', path: ['nodes', n.id, k], old: n[k], new: s[k] }));
  if (ch.length) apply(`Put ${n.name} back where it was imported`, ch);
}

// ---- toolbar
$('#b-home').onclick = () => showHome();
$('#b-undo').onclick = () => undoRedo('undo');
$('#b-redo').onclick = () => undoRedo('redo');
for (const b of $('#g-mode').querySelectorAll('button')) b.onclick = () => setMode(b.dataset.mode);
// ================================================================ Track mode
const KIND_LABEL = { line: 'racing line', pit: 'pit lane', stall: 'pit stall', grid: 'grid slot', sf: 'start / finish', gate: 'cut gate', camera: 'TV camera' };

S.tb = { mode: 'raise', radius: 15, strength: 1, falloff: 0.6, include_road: false };
function setEditMode(m) {
  if (m === 'mesh') {
    const n = meshTarget();
    if (!n) { toast('Select one mesh object first (Mesh mode edits its vertices, edges and faces).', true); return; }
    S.sel = [n.id];
  }
  S.mode = m; S.tsel = null;
  S.vp.setEditMode(m);
  if (m === 'mesh') { S.vp.me.onChange = () => renderProps(); S.vp.me.start(S.sel[0]); }
  for (const b of $('#g-edit').querySelectorAll('button')) b.classList.toggle('on', b.dataset.edit === m);
  $('#g-mode').classList.toggle('hidden', m !== 'objects');
  $('#b-mesh').classList.toggle('on', m === 'mesh');
  if (m === 'track') S.sel = [];
  renderOutliner(); renderProps();
}
for (const b of $('#g-edit').querySelectorAll('button')) b.onclick = () => setEditMode(b.dataset.edit);

function validTsel() {
  const t = S.tsel;
  if (!t) return null;
  return t.i < S.vp.te.list(t.kind).length ? t : (S.tsel = null);
}

// a finished drag: line / pit points settle onto the road first (the drag follows whatever is drawn), then one operation
async function trackEdit(c) {
  let nv = c.new;
  const extra = [];
  if ((c.kind === 'line' || c.kind === 'pit') && S.settle !== false) {
    try {
      const r = await post(`/api/p/${S.pid}/drape`, { points: c.new, line: c.kind === 'line' });
      nv = r.points;
      if (r.off_road && r.off_road.length) toast(`${r.off_road.length} racing line point${r.off_road.length > 1 ? 's are' : ' is'} off the racing surface (no road collision under ${r.off_road.length > 1 ? 'them' : 'it'})`, true);
      // the edges are widths from the line: measured again on the road where the line moved
      const L = S.docs.track.line;
      for (const k of ['left', 'right']) if (r[k] && JSON.stringify(r[k]) !== JSON.stringify(L[k])) extra.push({ doc: 'track', path: ['line', k], old: L[k], new: r[k] });
    } catch (e) { /* keep as dragged */ }
  }
  await apply(`Move ${KIND_LABEL[c.kind]}`, [{ doc: 'track', path: c.path, old: c.old, new: nv }, ...extra]);
  if (!S.docs || JSON.stringify(dget(S.docs.track, c.path)) !== JSON.stringify(nv)) S.vp.setTrack(S.docs.track);   // refused: back to the document
}

function trackSet(label, path, value) {
  const old = dget(S.docs.track, path);
  if (JSON.stringify(old) === JSON.stringify(value)) return;
  return apply(label, [{ doc: 'track', path, old: old === MISSING ? undefined : old, new: value }].map((c) => (c.old === undefined ? (delete c.old, c) : c)));
}

async function trackTool(tool, extra, quiet) {
  if (S.busy) return;
  S.busy = true;
  try {
    const r = await post(`/api/p/${S.pid}/track_tool`, { tool, ...extra });
    if (r.op) { play(r.op.ch, false); if (!quiet) toast(r.op.label); } else if (!quiet) toast('Nothing to change.');
    if (r.off_road) toast(`${r.op ? r.op.label + '. ' : ''}${r.off_road} racing line points are off the racing surface.`, true);
    setHistory(r.history);
    return r;
  } catch (e) { toast(e.message, true); } finally { S.busy = false; }
}

function renderTrackProps() {
  const el = $('#props'), t = S.docs.track, te = S.vp.te;
  const sel = validTsel();
  const n3 = (v) => (Math.round(v * 1000) / 1000).toString();
  if (!sel) {
    el.innerHTML = `<div class="info">Nothing selected. Click a handle in the view (a racing line or pit lane point, a stall, a grid slot,
      an end of the start / finish line or of a gate, a TV camera) to see it here; drag it to move it.<br><br>
      Line and pit points pull their neighbours along (the reach is in the step's tools).</div>`;
    return;
  }
  const { kind, i } = sel;
  const p = te.list(kind)[i];
  let h = `<div class="grp"><b>${esc(KIND_NAME[kind])}</b> <span class="muted">#${kind === 'gate' ? (i >> 1) + (i & 1 ? ' end B' : ' end A') : kind === 'sf' ? (i ? 'right' : 'left') : i}</span></div>
    <div class="grp"><div class="gh">Position (metres)</div><div class="f"><label>x y z</label><div class="xyz">
    ${p.map((x, k) => `<input type="text" data-p="${k}" value="${n3(x)}">`).join('')}</div></div></div>`;
  if (kind === 'line') {
    const L = t.line;
    h += `<div class="grp"><div class="gh">At this point</div>
      ${['left', 'right'].map((k) => L[k] ? `<div class="f"><label>Width ${k}</label><input type="text" data-w="${k}" value="${n3(L[k][i])}"> m</div>` : '').join('')}
      ${L.speed ? `<div class="info">AI speed ${(L.speed[i] * 2.23694).toFixed(1)} mph (worked out again at build)</div>` : ''}</div>`;
    h += roadPanelHtml();
  }
  if (kind === 'stall' || kind === 'grid') {
    const item = kind === 'stall' ? t.pit.stalls[i] : t.grid[i];
    h += `<div class="grp"><div class="f"><label>Heading</label><input type="text" id="tp-yaw" value="${n3((item.yaw || 0) * 180 / Math.PI)}"> deg</div></div>`;
  }
  if (kind === 'camera') {
    const c = t.cameras[i];
    h += `<div class="grp"><div class="f"><label>Set</label><input type="text" id="tp-set" value="${esc(c.set || '')}"></div>
      <div class="f"><label>Zoom (fov)</label><input type="text" id="tp-fov" value="${n3(c.fov || 30)}"> deg</div>
      <div class="info">Used from ${((c.in || 0) * 100).toFixed(1)} % to ${((c.out || 0) * 100).toFixed(1)} % of the lap</div>
      <div class="f"><button class="small" id="tp-aim">Aim at the orbit centre</button></div></div>`;
  }
  if (['stall', 'grid', 'gate', 'camera'].includes(kind)) h += `<div class="grp"><button class="small" id="tp-del">Delete this ${KIND_LABEL[kind]}</button></div>`;
  el.innerHTML = h;
  const dv = te.docValue(kind);
  for (const inp of el.querySelectorAll('input[data-p]')) inp.onchange = () => {
    const v = parseFloat(inp.value); if (!isFinite(v)) return renderProps();
    const q = [...p]; q[+inp.dataset.p] = v;
    const copy = structuredClone(dv.value);
    te.t = structuredClone(S.docs.track); te.setPos(kind, i, q);
    trackSet(`Move ${KIND_LABEL[kind]}`, dv.path, te.docValue(kind).value);
  };
  for (const inp of el.querySelectorAll('input[data-w]')) inp.onchange = () => {
    const v = parseFloat(inp.value); if (!(v >= 0)) return renderProps();
    const arr = [...t.line[inp.dataset.w]]; arr[i] = v;
    trackSet(`Racing surface width (${inp.dataset.w})`, ['line', inp.dataset.w], arr);
  };
  if ($('#tp-yaw', el)) $('#tp-yaw', el).onchange = (e) => {
    const v = parseFloat(e.target.value); if (!isFinite(v)) return renderProps();
    const path = kind === 'stall' ? ['pit', 'stalls'] : ['grid'];
    const arr = structuredClone(dget(t, path)); arr[i].yaw = Math.round(v * Math.PI / 180 * 1e6) / 1e6;
    trackSet(`Turn ${KIND_LABEL[kind]}`, path, arr);
  };
  if ($('#tp-set', el)) $('#tp-set', el).onchange = (e) => { const a = structuredClone(t.cameras); a[i].set = e.target.value.trim(); trackSet('Camera set', ['cameras'], a); };
  if ($('#tp-fov', el)) $('#tp-fov', el).onchange = (e) => { const v = parseFloat(e.target.value); if (!(v > 1 && v < 120)) return renderProps(); const a = structuredClone(t.cameras); a[i].fov = v; trackSet('Camera zoom', ['cameras'], a); };
  if ($('#tp-aim', el)) $('#tp-aim', el).onclick = () => {
    const a = structuredClone(t.cameras), c = a[i], tg = S.vp.controls.target;
    const d = [tg.x - c.p[0], tg.y - c.p[1], tg.z - c.p[2]], l = Math.hypot(...d) || 1;
    c.fwd = d.map((x) => Math.round(x / l * 1e4) / 1e4);
    trackSet('Aim camera', ['cameras'], a);
  };
  if ($('#tp-del', el)) $('#tp-del', el).onclick = () => deleteTrackItem();
  if (kind === 'line') wireRoadPanel(el, i);
}

// ---- road tool: height, banking and width over a stretch of racing line, applied to the road mesh, its collision and
// the track data in one operation
const ROAD_DEF = { raise: 0, bank: 0, widen_l: 0, widen_r: 0, ramp: 30, margin: 2, blend: 15 };
const ROAD_FIELDS = [
  ['raise', 'Raise / lower', 'm', 'Up (+) or down (-) over the stretch'],
  ['bank', 'Banking', 'deg', 'Tilt about the racing line, + = left side up'],
  ['widen_l', 'Widen left', 'm', 'Racing surface made wider (+) or narrower (-) on the left'],
  ['widen_r', 'Widen right', 'm', 'Racing surface made wider (+) or narrower (-) on the right'],
  ['ramp', 'Ramp in / out', 'm', 'Length along the lap over which the change fades in and out at both ends'],
  ['margin', 'Margin', 'm', 'Ground past the road edge that moves fully with the road'],
  ['blend', 'Blend', 'm', 'Ground past the margin that fades back to where it was'],
];

function roadPanelHtml() {
  const te = S.vp.te, r = te.range;
  S.road = S.road || { ...ROAD_DEF };
  const what = r ? `Points ${r.a} to ${r.b} · ${te.rangeIdx().length} points · ${te.rangeLength().toFixed(0)} m`
    : 'This point only. Shift-click another racing line point to choose a stretch.';
  return `<div class="grp"><div class="gh">Road shape</div><div class="info">${what}</div>
    ${ROAD_FIELDS.map(([k, lab, unit, tip]) => `<div class="f" title="${esc(tip)}"><label>${lab}</label><input type="text" data-road="${k}" value="${S.road[k]}"> ${unit}</div>`).join('')}
    <div class="f"><button class="small" id="rd-apply">Apply to the road</button><button class="small" id="rd-reset">Reset fields</button></div>
    <div class="info">Bends the ground under the stretch (road, kerbs, grass and their collision) and moves the racing line, pit lane, stalls, grid, gates and cameras with it. Buildings and props are lifted, not bent. One undo step.</div></div>
    ${r ? `<div class="grp"><div class="gh">Pit lane along this stretch</div>
    <div class="f"><label>Side</label><select id="pl-side">${['right', 'left'].map((x) => `<option ${((S.docs.track.pit || {}).side || 'right') === x ? 'selected' : ''}>${x}</option>`).join('')}</select></div>
    <div class="f" title="Metres beyond the racing-surface edge"><label>Offset</label><input type="text" id="pl-off" value="6"> m</div>
    <div class="f" title="Length of the entry and exit curves"><label>Taper</label><input type="text" id="pl-taper" value="60"> m</div>
    <div class="f"><label>Stalls</label><input type="text" id="pl-stalls" value="${Math.max(((S.docs.track.pit || {}).stalls || []).length, 40)}"></div>
    <div class="f"><button class="small" id="pl-make">Make the pit lane here</button></div>
    <div class="info">Replaces the pit lane and stalls. Use Level the pit lane ground afterwards to flatten the ground under it.</div></div>` : ''}`;
}

function wireRoadPanel(el, i) {
  for (const inp of el.querySelectorAll('input[data-road]')) inp.onchange = () => {
    const v = parseFloat(inp.value);
    if (!isFinite(v)) { inp.value = S.road[inp.dataset.road]; return; }
    S.road[inp.dataset.road] = v;
  };
  $('#rd-reset', el).onclick = () => { S.road = { ...ROAD_DEF }; renderProps(); };
  if ($('#pl-make', el)) $('#pl-make', el).onclick = () => {
    const r = S.vp.te.range;
    trackTool('pit_from_line', { i0: r.a, i1: r.b, side: $('#pl-side', el).value, offset: parseFloat($('#pl-off', el).value) || 6,
      taper: parseFloat($('#pl-taper', el).value) || 60, stalls: parseInt($('#pl-stalls', el).value) || 40 });
  };
  $('#rd-apply', el).onclick = async () => {
    for (const inp of el.querySelectorAll('input[data-road]')) { const v = parseFloat(inp.value); if (isFinite(v)) S.road[inp.dataset.road] = v; }
    const r = S.vp.te.range || { a: i, b: i };
    if (S.busy) return;
    S.busy = true;
    $('#rd-apply', el).disabled = true;
    try {
      const res = await post(`/api/p/${S.pid}/road_tool`, { i0: r.a, i1: r.b, ...S.road });
      if (res.op) { play(res.op.ch, false); toast(res.op.label); } else toast('Nothing to change.');
      setHistory(res.history);
    } catch (e) { toast(e.message, true); } finally { S.busy = false; renderProps(); }
  };
}

function deleteTrackItem() {
  const sel = validTsel();
  if (!sel || !['stall', 'grid', 'gate', 'camera'].includes(sel.kind)) return;
  const path = S.vp.te.docValue(sel.kind).path;
  const arr = structuredClone(dget(S.docs.track, path));
  arr.splice(sel.kind === 'gate' ? sel.i >> 1 : sel.i, 1);
  S.tsel = null; S.vp.te.select(null);
  trackSet(`Delete ${KIND_LABEL[sel.kind]}`, path, arr);
}

function addCamera() {
  const cam = S.vp.camera, tg = S.vp.controls.target;
  const p = cam.position.toArray().map((x) => Math.round(x * 1000) / 1000);
  const d = [tg.x - p[0], tg.y - p[1], tg.z - p[2]], l = Math.hypot(...d) || 1;
  const cams = structuredClone(S.docs.track.cameras || []);
  cams.push({ set: cams[cams.length - 1]?.set || 'TV1', p, fwd: d.map((x) => Math.round(x / l * 1e4) / 1e4), fov: 30, in: 0, out: 0 });
  trackSet('Add TV camera', ['cameras'], cams);
}

function setMode(m) {
  S.vp.setMode(m);
  for (const b of $('#g-mode').querySelectorAll('button')) b.classList.toggle('on', b.dataset.mode === m);
}
$('#b-space').onclick = () => { $('#b-space').textContent = S.vp.toggleSpace() === 'local' ? 'Local' : 'World'; };
$('#t-notgame').onchange = (e) => S.vp.setOption('notGame', e.target.checked);
$('#t-track').onchange = (e) => S.vp.setOption('track', e.target.checked);
$('#t-wire').onchange = (e) => S.vp.setOption('wire', e.target.checked);
$('#t-grid').onchange = (e) => S.vp.setGrid(e.target.checked);
$('#t-snap').onchange = (e) => S.vp.setSnap(e.target.checked);
for (const b of $('#g-view').querySelectorAll('button')) b.onclick = () => setView(b.dataset.view);
function setView(v) {
  S.vp.setView(v);
  for (const b of $('#g-view').querySelectorAll('button')) b.classList.toggle('on', b.dataset.view === v);
}

// ---- structure edits (built on the server: they need the whole tree)
async function structure(what, body) {
  if (S.busy) return;
  S.busy = true;
  try {
    const r = await post(`/api/p/${S.pid}/${what}`, body);
    if (r.op) play(r.op.ch, false);
    setHistory(r.history);
    if (r.select) select(r.select.filter((id) => S.docs.scene.nodes[id]), false);
  } catch (e) { toast(e.message, true); } finally { S.busy = false; }
}
function groupSel() {
  if (!S.sel.length) return;
  const name = prompt('Group name:', 'Group');
  if (name) structure('group', { ids: S.sel, name });
}
function ungroupSel() {
  const g = S.sel.length === 1 && S.docs.scene.nodes[S.sel[0]];
  if (g && g.kind === 'group') structure('ungroup', { id: g.id });
  else toast('Select one group to ungroup.', true);
}
const duplicateSel = () => S.sel.length && structure('duplicate', { ids: S.sel });

// outliner drag and drop: drop on a group (or a placement) to move objects into it, on the empty area for the top level
let dragIds = null;
$('#outliner').addEventListener('dragstart', (e) => {
  const r = e.target.closest('.row'); if (!r) return;
  dragIds = S.sel.includes(r.dataset.id) ? [...S.sel] : [r.dataset.id];
  e.dataTransfer.effectAllowed = 'move';
  e.dataTransfer.setData('text/plain', dragIds.join(','));
});
$('#outliner').addEventListener('dragover', (e) => {
  if (!dragIds) return;
  const r = e.target.closest('.row');
  const n = r && S.docs.scene.nodes[r.dataset.id];
  if (!r || (n && n.kind !== 'mesh')) { e.preventDefault(); }
  for (const x of $('#outliner').querySelectorAll('.drop')) x.classList.remove('drop');
  if (r && n && n.kind !== 'mesh') r.classList.add('drop');
});
$('#outliner').addEventListener('dragend', () => { dragIds = null; for (const x of $('#outliner').querySelectorAll('.drop')) x.classList.remove('drop'); });
$('#outliner').addEventListener('drop', (e) => {
  e.preventDefault();
  const ids = dragIds; dragIds = null;
  if (!ids) return;
  const r = e.target.closest('.row');
  const target = r ? r.dataset.id : null;
  if (target && ids.includes(target)) return;
  structure('reparent', { ids, parent: target });
});

$('#b-check').onclick = () => showIssues();

// Check + compare: the pre-build rules and the comparison with the imported original, each finding with Go to and (for an
// automatic fix) Repair, which runs as one operation only when clicked
async function showIssues() {
  const body = modal('Check and compare', '<div class="muted">Checking (the seam check reads every surface: a few seconds on big tracks)…</div>');
  let chk, sum;
  try {
    [chk, sum] = await Promise.all([post(`/api/p/${S.pid}/check`, { stage: 'all' }), get(`/api/p/${S.pid}/compare`)]);
  } catch (e) { body.innerHTML = `<div class="finding bad">${esc(e.message)}</div>`; return; }
  const F = chk.findings, order = { bad: 0, warn: 1, info: 2 };
  F.sort((a, b) => (order[a.severity] ?? 3) - (order[b.severity] ?? 3));
  const bad = F.filter((f) => f.blocks && f.severity === 'bad').length;
  const o = sum.objects, m = sum.materials, t = sum.track;
  const lap = t.lap_m_source ? ` (imported ${t.lap_m_source.toLocaleString()} m)` : '';
  body.innerHTML = `<p>${bad ? `<b style="color:var(--bad)">${bad} problem(s) stop the build.</b>` : '<b style="color:var(--ok)">Nothing stops the build.</b>'}</p>
    <div class="gh">Since the import</div><div class="sumgrid">
      <span>Objects</span><span>${o.total.toLocaleString()} · ${o.added} added · ${o.deleted} deleted · ${o.moved} moved · ${o.reshaped} reshaped · ${o.changed} with changed settings</span>
      <span>Materials</span><span>${m.total} · ${m.edited} edited · ${m.added} added</span>
      <span>Track</span><span>${t.changed.length ? 'changed: ' + t.changed.join(', ') : 'as imported'} · lap ${t.lap_m.toLocaleString()} m${lap}</span></div>
    <div class="gh">Findings (${F.length})</div>
    ${F.length ? '' : '<div class="info">No findings.</div>'}
    ${F.map((f, k) => `<div class="finding ${esc(f.severity)}"><div class="ft">${esc(f.title)} <span class="muted">${esc(f.rule || '')}</span></div>
      <div>${esc(f.text)}</div>${f.fix && f.fix.label ? `<div class="fx">Fix: ${esc(f.fix.label)}</div>` : ''}
      <div class="acts">${f.where || f.target ? `<button class="small" data-go="${k}">Go to</button>` : ''}
      ${f.fix && f.fix.kind !== 'manual' && f.fix.op ? `<button class="small" data-fix="${k}">Repair</button>` : ''}</div></div>`).join('')}`;
  for (const b of body.querySelectorAll('[data-go]')) b.onclick = () => goToFinding(F[+b.dataset.go]);
  for (const b of body.querySelectorAll('[data-fix]')) b.onclick = async () => {
    b.disabled = true; b.textContent = 'Repairing…';
    try {
      const r = await post(`/api/p/${S.pid}/repair`, { fix: F[+b.dataset.fix].fix });
      if (r.op) { play(r.op.ch, false); toast(r.op.label); } else toast('Nothing left to change here');
      setHistory(r.history);
    } catch (e) { toast(e.message, true); }
    showIssues();
  };
}

function goToFinding(f) {
  $('#modal').classList.add('hidden');
  if ($('#t-compare').checked) $('#t-compare').click();
  const t = f.target || '';
  const m = /^(line|stall|gate):(\d+)$/.exec(t);
  if (m) {
    setEditMode('track');
    const kind = { line: 'line', stall: 'stall', gate: 'gate' }[m[1]], i = kind === 'gate' ? +m[2] * 2 : +m[2];
    S.vp.te.select({ kind, i }); S.tsel = { kind, i }; renderProps();
    const p = S.vp.te.list(kind)[i] || f.where;
    if (p) S.vp.lookAt(p, 40);
    return;
  }
  if (S.docs.scene.nodes[t]) {
    setEditMode('objects');
    reveal && reveal(t);
    select([t], false);
    S.vp.frameSelection();
    return;
  }
  if (S.docs.scene.materials[t]) {
    $('#l-tabs [data-tab="materials"]').click();
    S.matSel = t; renderLeft(); renderProps();
    return;
  }
  if (f.where) S.vp.lookAt(f.where, 40);
}

$('#t-compare').onchange = async (e) => {
  if (e.target.checked) {
    try {
      const [src, srcT] = await Promise.all([get(`/api/p/${S.pid}/source/scene`), get(`/api/p/${S.pid}/source/track`)]);
      if (!src) { toast('This project has no imported original to compare with.', true); e.target.checked = false; return; }
      select([], false);
      S.vp.setCompare(src, srcT);
      $('#cmp').classList.remove('hidden');
      toast('Compare: the view is shared; editing is off until you untick Compare.');
    } catch (er) { toast(er.message, true); e.target.checked = false; }
  } else {
    S.vp.setCompare(null);
    $('#cmp').classList.add('hidden');
  }
};

// ---- settings: the build settings, presets (shared settings) and a new layout of this track
$('#b-settings').onclick = () => showSettings();

async function showSettings() {
  const body = modal('Track settings', '<div class="muted">Loading…</div>');
  let P, D;
  try { [P, D] = await Promise.all([get('/api/presets'), get('/api/donors')]); }
  catch (e) { body.innerHTML = `<div class="finding bad">${esc(e.message)}</div>`; return; }
  const se = S.docs.settings || {};
  const num = (k, step, ph) => `<input type="number" step="${step}" id="st-${k}" value="${se[k] ?? ''}" placeholder="${ph}">`;
  const donors = D.donors.filter((d) => d.buildable).sort((a, b) => (b.proven - a.proven) || a.name.localeCompare(b.name));
  body.innerHTML = `<div class="setgrid">
      <label>Version</label><input id="st-version" value="${esc(se.version || '')}" placeholder="0.1.0">
      <label>Base track</label><select id="st-h5_donor_choice"><option value="">automatic (best fit)</option>
        ${donors.map((d) => `<option value="${esc(d.id)}" ${d.id === se.h5_donor_choice ? 'selected' : ''}>${esc(d.name)} · ${esc(d.kind)} ${d.length_mi ? d.length_mi.toFixed(2) + ' mi' : ''}${d.proven ? ' · proven' : ''}</option>`).join('')}</select>
    </div><button class="primary" id="st-save">Save settings</button>
    <div class="gh" style="margin-top:16px">Presets</div>
    <div class="f"><select id="ps-sel" style="min-width:260px">${P.presets.map((p) => `<option value="${esc(p.id)}">${esc(p.name)}${p.built_in ? '' : ' (yours)'}</option>`).join('')}</select>
      <button class="small" id="ps-apply">Apply</button><button class="small" id="ps-del">Delete</button></div>
    <div class="info" id="ps-what"></div>
    <div class="f"><button class="small" id="ps-save">Save these settings as a preset…</button></div>
    <div class="gh" style="margin-top:16px">Layouts</div>
    <div class="info">A layout is another version of this circuit (a short course, another pit lane) as its own project and its own mod.
      It starts from this project as it is now; the scenery files are shared on disk.</div>
    <div class="f"><button class="small" id="ly-new">New layout from this project…</button></div><div id="ly-list" class="info"></div>`;
  const what = () => { const p = P.presets.find((x) => x.id === $('#ps-sel', body).value); $('#ps-what', body).textContent = p ? Object.entries(p.settings).map(([k, v]) => `${k} = ${JSON.stringify(v)}`).join(' · ') : ''; $('#ps-del', body).disabled = !p || p.built_in; };
  $('#ps-sel', body).onchange = what; what();
  const doSettings = async (url, payload) => {
    try {
      const r = await post(url, payload);
      if (r.op) { play(r.op.ch, false); toast(r.op.label); } else toast('Nothing changed');
      setHistory(r.history);
      showSettings();
    } catch (e) { toast(e.message, true); }
  };
  $('#st-save', body).onclick = () => {
    const set = {};
    for (const k of ['version', 'h5_donor_choice']) set[k] = $(`#st-${k}`, body).value.trim();
    doSettings(`/api/p/${S.pid}/settings`, { set });
  };
  $('#ps-apply', body).onclick = () => doSettings(`/api/p/${S.pid}/preset`, { id: $('#ps-sel', body).value });
  $('#ps-del', body).onclick = async () => { try { await post('/api/presets/delete', { id: $('#ps-sel', body).value }); showSettings(); } catch (e) { toast(e.message, true); } };
  $('#ps-save', body).onclick = async () => {
    const name = prompt('Preset name:', 'My settings');
    if (!name) return;
    try { const r = await post('/api/presets/save', { name, settings: S.docs.settings }); toast(`Saved preset ${r.preset.name}`); showSettings(); }
    catch (e) { toast(e.message, true); }
  };
  $('#ly-new', body).onclick = async () => {
    const name = prompt('Name of the new layout:', `${$('#p-name').textContent} (short)`);
    if (!name) return;
    try {
      const r = await post(`/api/p/${S.pid}/layout`, { name, layout_name: name });
      if (confirm(`Made project "${r.name}" (${r.linked + r.copied} files shared). Open it now?`)) { $('#modal').classList.add('hidden'); await post(`/api/p/${S.pid}/flush`).catch(() => {}); await post(`/api/p/${S.pid}/close`).catch(() => {}); openProject(r.id); }
      else showSettings();
    } catch (e) { toast(e.message, true); }
  };
  get(`/api/p/${S.pid}/layouts`).then((r) => {
    const others = r.layouts.filter((l) => l.id !== S.pid || l.layout_of);
    const el = $('#ly-list', body);
    if (el && others.length) el.innerHTML = 'Layouts of this circuit: ' + others.map((l) => esc(l.name) + (l.id === S.pid ? ' (this one)' : '')).join(', ');
  }).catch(() => {});
}

$('#b-version').onclick = async () => {
  const label = prompt('Name for this version:', 'Version');
  if (!label) return;
  try { const r = await post(`/api/p/${S.pid}/version`, { label }); toast(`Saved version ${r.version.n ?? ''}`); }
  catch (e) { toast(e.message, true); }
};

$('#b-build').onclick = async () => {
  const body = modal('Build', `<p class="muted">Builds the H5 Core mod (checks, collision, base track, art, bundle, mod zip).</p><button class="primary" id="go">Start build</button> <button id="stop" disabled>Stop</button>
    <div class="log" id="blog" style="margin-top:10px"></div>`);
  $('#go', body).onclick = async () => {
    $('#go', body).disabled = true;
    const log = $('#blog', body);
    try {
      const { job } = await post(`/api/p/${S.pid}/build`, {});
      $('#stop', body).disabled = false;
      $('#stop', body).onclick = () => post(`/api/job/${job}/cancel`);
      const j = await followJob(job, (lines) => { log.textContent += lines.join('\n') + '\n'; log.scrollTop = 1e9; });
      log.textContent += j.status === 'done' ? '\nBuild finished.' : `\nBuild stopped: ${j.error}`;
    } catch (e) { log.textContent += '\n' + e.message; }
    $('#stop', body).disabled = true;
  };
};

// ---- keys
addEventListener('keydown', (e) => {
  if (!S.pid || $('#editor').classList.contains('hidden') || (e.target instanceof Element && e.target.closest('input,select,textarea'))) return;
  const k = e.key.toLowerCase();
  if (e.ctrlKey && k === 'z' && !e.shiftKey) { e.preventDefault(); return undoRedo('undo'); }
  if (e.ctrlKey && (k === 'y' || (k === 'z' && e.shiftKey))) { e.preventDefault(); return undoRedo('redo'); }
  if (e.ctrlKey && k === 'd') { e.preventDefault(); return duplicateSel(); }
  if (e.ctrlKey && k === 'g') { e.preventDefault(); return e.shiftKey ? ungroupSel() : groupSel(); }
  if (e.code === 'Numpad5') return setView('persp');
  if (e.code === 'Numpad7') return setView('top');
  if (e.code === 'Numpad1') return setView('front');
  if (e.code === 'Numpad3') return setView('side');
  if (e.ctrlKey || S.vp.flying) return;
  if (S.mode !== 'objects' && 'wer'.includes(k)) return;
  if (k === 'w') setMode('translate');
  else if (k === 'e') setMode('rotate');
  else if (k === 'r') setMode('scale');
  else if (k === 'q') $('#b-space').click();
  else if (k === 'f') S.vp.frameSelection();
  else if (k === 'h' && S.sel.length) setFlag(S.sel, 'hidden', !S.docs.scene.nodes[S.sel[0]].hidden);
  else if (k === 't') setEditMode(S.mode === 'track' ? 'objects' : 'track');
  else if (k === 'tab') { e.preventDefault(); setEditMode(S.mode === 'mesh' ? 'objects' : 'mesh'); }
  else if (S.mode === 'mesh' && (k === 'delete' || k === 'backspace')) meshOp('delete');
  else if (S.mode === 'mesh' && k === 'a') S.vp.me.selectAll();
  else if (S.mode === 'mesh' && k === 'escape') S.vp.me.clear();
  else if ((k === 'delete' || k === 'backspace') && S.mode === 'track') deleteTrackItem();
  else if ((k === 'delete' || k === 'backspace') && S.sel.length) setFlag(S.sel, 'deleted', true);
  else if (k === 'escape') select([], false);
});
addEventListener('beforeunload', () => { if (S.pid) navigator.sendBeacon(`/api/p/${S.pid}/flush`, '{}'); });

initSteps({ S, post, get, toast, modal, play, setHistory, setEditMode, select, renderProps, trackTool, trackSet, apply, addCamera,
  goToFinding, showIssues, showSettings, followJob, setView, changeOutput, changeGame, openLineEditor, NO_GAME });

// ---- start
const m = /project=([\w-]+)/.exec(location.hash);
if (m) { $("#home").classList.add("hidden"); openProject(m[1]).catch((e) => { console.error("open " + m[1] + ": " + (e && e.message || e)); showHome(); }); get('/api/status').then((s) => { $('#ver').textContent = 'v' + s.version; }); }
else { showHome(); whatsNewOnce().catch((e) => console.error("what's new: " + e.message)); }

// ================================================================ left panel: Objects / Assets / Materials
S.leftTab = 'objects';
for (const b of $('#l-tabs').querySelectorAll('button')) b.onclick = () => {
  S.leftTab = b.dataset.tab;
  for (const x of $('#l-tabs').querySelectorAll('button')) x.classList.toggle('on', x === b);
  for (const id of ['outliner', 'assets', 'materials']) $('#' + id).classList.toggle('hidden', id !== { objects: 'outliner', assets: 'assets', materials: 'materials' }[S.leftTab]);
  if (S.leftTab === 'materials') S.mats = null;
  renderLeft(); renderProps();
};
function renderLeft() {
  if (S.leftTab === 'assets') return renderAssets();
  if (S.leftTab === 'materials') return renderMaterials();
  return renderOutliner();
}

// a file from the Qt dialog; in a plain browser (no dialog) the path is typed
async function pickFile(kind, title) {
  let p = '';
  try { p = (await post('/api/browse', { kind, title })).path; } catch (e) { /* no dialog */ }
  if (!p) p = (prompt(`${title}\n(full path of the file)`) || '').trim().replace(/^"|"$/g, '');
  return p;
}

// ---- assets
async function renderAssets(force) {
  const el = $('#assets');
  if (!S.assets || force) {
    el.innerHTML = '<div class="info" style="padding:8px">Loading the asset library…</div>';
    try { const r = await get('/api/assets'); S.assets = r.assets; S.assetCats = r.categories; } catch (e) { el.innerHTML = `<div class="info">${esc(e.message)}</div>`; return; }
  }
  const f = $('#o-filter').value.trim().toLowerCase(), cat = S.assetCat || '';
  const list = S.assets.filter((a) => (!cat || a.category === cat) && (!f || (a.name + ' ' + (a.tags || []).join(' ') + ' ' + a.category).toLowerCase().includes(f)));
  const size = (a) => a.bounds ? a.bounds[1].map((x, k) => (x - a.bounds[0][k]).toFixed(1)).join(' × ') + ' m' : '';
  el.innerHTML = `<div class="lbar"><select id="a-cat"><option value="">all categories</option>${(S.assetCats || []).map((c) => `<option ${c === cat ? 'selected' : ''}>${c}</option>`).join('')}</select>
    <button class="small" id="a-import" title="OBJ, glTF / GLB, or FBX (FBX needs Blender installed)">Import model…</button></div>
    ${list.length ? '' : `<div class="info" style="padding:8px">${S.assets.length ? 'Nothing matches.' : 'The library is empty. Import a model, or select objects and use Save to asset library.'}</div>`}
    ${list.map((a) => `<div class="arow" draggable="true" data-a="${esc(a.id)}" title="Drag into the view to place it; double-click: place at the orbit centre">
      <span class="nm">${esc(a.name)}<br><span class="tag">${esc(a.category)} · ${size(a)} · ${(a.tris || 0).toLocaleString()} tris</span></span>
      <button class="small" data-act="ren" title="Rename / category">✎</button><button class="small" data-act="del" title="Remove from the library">✕</button></div>`).join('')}`;
  $('#a-cat', el).onchange = (e) => { S.assetCat = e.target.value; renderAssets(); };
  $('#a-import', el).onclick = importAsset;
  for (const row of el.querySelectorAll('.arow')) {
    const id = row.dataset.a;
    row.ondragstart = (e) => { e.dataTransfer.setData('text/x-n26-asset', id); e.dataTransfer.effectAllowed = 'copy'; };
    row.ondblclick = () => { const t = S.vp.controls.target; placeAsset(id, [t.x, t.y, t.z]); };
    row.querySelector('[data-act="del"]').onclick = async (e) => {
      e.stopPropagation();
      if (!confirm('Remove this asset from the library? (Objects already placed in projects stay.)')) return;
      await post(`/api/assets/${id}/delete`, {}); renderAssets(true);
    };
    row.querySelector('[data-act="ren"]').onclick = async (e) => {
      e.stopPropagation();
      const a = S.assets.find((x) => x.id === id);
      const name = prompt('Name:', a.name); if (!name) return;
      const category = prompt(`Category (${S.assetCats.join(', ')}):`, a.category) || a.category;
      try { await post(`/api/assets/${id}/update`, { name, category }); renderAssets(true); } catch (er) { toast(er.message, true); }
    };
  }
}

async function importAsset() {
  const path = await pickFile('model', 'Import a 3D model into the asset library');
  if (!path) return;
  const zUp = /\.(obj|fbx)$/i.test(path) && confirm('Is this model Z-up (3ds Max / CAD style)? OK = Z up, Cancel = Y up');
  const scale = parseFloat(prompt('Scale (1 = the file is in metres; 0.01 for centimetres):', '1') || '1') || 1;
  toast('Importing…');
  try {
    const r = await post('/api/assets/import', { path, z_up: zUp, scale });
    toast(`Imported ${r.asset.name}: ${r.asset.tris.toLocaleString()} triangles`);
    renderAssets(true);
  } catch (e) { toast(e.message, true); }
}

async function placeAsset(id, at) {
  if (S.busy) return;
  S.busy = true;
  try {
    const r = await post(`/api/p/${S.pid}/place`, { asset: id, at: at.map((x) => Math.round(x * 1000) / 1000) });
    play(r.op.ch, false); setHistory(r.history); toast(r.op.label);
    if (S.mode !== 'track') select(r.select, false);
  } catch (e) { toast(e.message, true); } finally { S.busy = false; }
}

// drop from the Assets list onto the view: placed on the ground under the cursor
{
  const vpEl = $('#viewport');
  vpEl.addEventListener('dragover', (e) => { if ([...e.dataTransfer.types].includes('text/x-n26-asset')) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; } });
  vpEl.addEventListener('drop', (e) => {
    const id = e.dataTransfer.getData('text/x-n26-asset');
    if (!id || !S.vp) return;
    e.preventDefault();
    const g = S.vp.groundAt(e, S.vp.controls.target.y);
    if (g) placeAsset(id, g);
  });
}

// ---- materials
async function renderMaterials(force) {
  const el = $('#materials');
  if (!S.mats || force) {
    el.innerHTML = '<div class="info" style="padding:8px">Reading materials…</div>';
    try { S.mats = await get(`/api/p/${S.pid}/materials`); } catch (e) { el.innerHTML = `<div class="info">${esc(e.message)}</div>`; return; }
  }
  const R = S.mats, f = $('#o-filter').value.trim().toLowerCase(), show = S.matFilter || 'all';
  const missing = new Set(R.missing_textures.map((x) => x.material));
  const pass = (m) => (show === 'all' || (show === 'unused' && !m.users) || (show === 'edited' && m.edited) || (show === 'missing' && missing.has(m.id)) || (show === 'new' && m.new))
    && (!f || (m.name || '').toLowerCase().includes(f));
  const list = R.materials.filter(pass);
  el.innerHTML = `<div class="lbar"><select id="mt-f">${['all', 'unused', 'edited', 'missing', 'new'].map((x) => `<option ${x === show ? 'selected' : ''}>${x}</option>`).join('')}</select>
    <span class="info">${R.materials.length} · ${R.unused.length} unused · ${R.missing_textures.length} missing textures</span>
    ${R.unused.length ? '<button class="small" id="mt-clean">Remove unused</button>' : ''}</div>
    ${list.slice(0, 600).map((m) => { const t = m.tex.diffuse; return `<div class="arow ${missing.has(m.id) ? 'warn' : ''} ${S.matSel === m.id ? 'sel' : ''}" data-m="${m.id}">
      ${t && t.ok ? `<img loading="lazy" src="/api/p/${S.pid}/tex/${t.ref}?max=64&v=${PREVIEW_V}">` : '<img>'}
      <span class="nm">${esc(m.name || m.id)}<br><span class="tag">${m.users} object${m.users === 1 ? '' : 's'}${t && t.size ? ` · ${t.size[0]}×${t.size[1]}` : ''}${m.edited ? ' · edited' : ''}${m.new ? ' · new' : ''}</span></span></div>`; }).join('')}
    ${list.length > 600 ? '<div class="info" style="padding:6px">… more: refine the search</div>' : ''}`;
  $('#mt-f', el).onchange = (e) => { S.matFilter = e.target.value; renderMaterials(); };
  if ($('#mt-clean', el)) $('#mt-clean', el).onclick = () => materialAction({ action: 'remove_unused' });
  for (const row of el.querySelectorAll('.arow')) row.onclick = () => { S.matSel = row.dataset.m; renderMaterials(); renderProps(); };
}

async function materialAction(body) {
  if (S.busy) return;
  S.busy = true;
  try {
    const r = await post(`/api/p/${S.pid}/material`, body);
    play(r.op.ch, false); setHistory(r.history); toast(r.op.label);
  } catch (e) { toast(e.message, true); } finally { S.busy = false; S.mats = null; await renderLeft(); renderProps(); }
}

function renderMaterialProps() {
  const el = $('#props'), mid = S.matSel, m = S.docs.scene.materials[mid];
  if (!S.mats) {                                           // the report is being read again: draw once it is here
    el.innerHTML = '<div class="info">Reading the material…</div>';
    if (!renderMaterialProps.wait) renderMaterialProps.wait = get(`/api/p/${S.pid}/materials`).then((r) => { S.mats = r; }).catch(() => {})
      .finally(() => { renderMaterialProps.wait = null; if (S.leftTab === 'materials') { renderLeft(); renderProps(); } });
    return;
  }
  const info = S.mats.materials.find((x) => x.id === mid) || { tex: {}, users: 0 };
  const slots = Object.entries(m.tex || {}).filter(([k, v]) => v && k !== 'txDiffuse');
  el.innerHTML = `<div class="grp"><div class="gh">Material</div>
    <div class="f"><label>Name</label><input type="text" id="mp-name" value="${esc(m.name || '')}"></div>
    <div class="f"><label>Transparency</label><select id="mp-blend">${['opaque', 'cutout', 'blend'].map((x) => `<option ${m.blend === x ? 'selected' : ''}>${x}</option>`).join('')}</select></div>
    <div class="f"><label>Two sided</label><input type="checkbox" id="mp-two" ${m.two_sided ? 'checked' : ''}></div>
    <div class="info">${esc(m.shader || '')} · used by ${info.users} object${info.users === 1 ? '' : 's'}${info.edited ? ' · edited' : ''}${(m.src || {}).kind ? ' · from ' + esc(m.src.kind) : ''}</div>
    <div class="f"><button class="small" id="mp-users">Select the objects using it</button>${info.edited ? '<button class="small" id="mp-restore">Restore the original</button>' : ''}</div></div>
    <div class="grp"><div class="gh">Textures</div>${slots.length ? '' : '<div class="info">No texture.</div>'}
    ${slots.map(([k, ref]) => { const t = info.tex[k] || {}; return `<div class="texslot">
      ${t.ok === false ? '<div class="info" style="color:#ff7b72">missing in the project</div>' : `<img src="/api/p/${S.pid}/tex/${ref}?max=256&v=${PREVIEW_V}">`}
      <div><div class="info">${esc(k)}${t.size ? `<br>${t.size[0]} × ${t.size[1]}` : ''}${t.bytes ? ` · ${(t.bytes / 1048576).toFixed(2)} MB` : ''}</div>
      <button class="small" data-rep="${esc(k)}">Replace…</button><br>
      <select data-rs="${esc(k)}"><option value="">Resize to…</option>${[4096, 2048, 1024, 512, 256].filter((x) => !t.size || x < Math.max(...t.size)).map((x) => `<option>${x}</option>`).join('')}</select></div></div>`; }).join('')}
    ${!slots.length ? '<button class="small" data-rep="diffuse">Add a texture…</button>' : ''}</div>`;
  const set = (label, key, value) => apply(label, [{ doc: 'scene', path: ['materials', mid, key], old: m[key], new: value }]).then(() => { S.mats = null; renderLeft(); });
  $('#mp-name', el).onchange = (e) => e.target.value.trim() && set('Rename material', 'name', e.target.value.trim());
  $('#mp-blend', el).onchange = (e) => set(`Material ${e.target.value}`, 'blend', e.target.value);
  $('#mp-two', el).onchange = (e) => set(e.target.checked ? 'Material two sided' : 'Material one sided', 'two_sided', e.target.checked);
  $('#mp-users', el).onclick = () => {
    const ids = Object.values(S.docs.scene.nodes).filter((n) => n.material === mid && !n.deleted).map((n) => n.id);
    $('#l-tabs [data-tab="objects"]').click(); select(ids, false); if (ids.length) S.vp.frameSelection();
  };
  if ($('#mp-restore', el)) $('#mp-restore', el).onclick = () => materialAction({ action: 'restore', mid });
  for (const b of el.querySelectorAll('[data-rep]')) b.onclick = async () => {
    const file = await pickFile('image', 'Replace the texture');
    if (file) materialAction({ action: 'replace', mid, slot: b.dataset.rep, file });
  };
  for (const s of el.querySelectorAll('[data-rs]')) s.onchange = () => s.value && materialAction({ action: 'resize', mid, slot: s.dataset.rs, size: +s.value });
}


// ================================================================ Test drive & teach the AI (studio/h5/testdrive.py)
// 1. build if needed + copy into <game>\Mods\<track> + the lap recorder mod; 2. the player drives practice laps (the recorder saves each
// lap to <game>\TrackStudioLaps\<track id>); 3. the chosen laps become the racing line, its speeds and the Cup lap target (one undo step)
async function loadTestDrive() {
  let ps = [];
  try { ps = await get('/api/projects'); } catch (e) { return; }
  const sel = $('#td-pick');
  const keep = sel.value || localStorage.getItem('h5ts.td') || '';
  sel.innerHTML = ps.length ? ps.map((p) => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join('') : '<option value="">No projects yet</option>';
  if (ps.some((p) => p.id === keep)) sel.value = keep;
  sel.onchange = () => { localStorage.setItem('h5ts.td', sel.value); tdStatus(); };
  tdStatus();
}
async function tdStatus() {
  const pid = $('#td-pick').value, el = $('#td-status');
  if (!pid) { el.textContent = ''; return; }
  el.textContent = 'checking…';
  let s;
  try { s = await post(`/api/p/${pid}/testdrive`); } catch (e) { el.textContent = e.message; return; }
  const bits = [];
  if (!s.game) bits.push('<span style="color:var(--bad)">Heat 5 not found</span>');
  else if (!s.h5core) bits.push('<span style="color:var(--bad)">H5 Core is not installed in Heat 5</span>');
  else {
    bits.push(s.built ? 'built' : '<span style="color:var(--warn)">not built yet</span>');
    bits.push(s.logger ? 'lap logger added' : 'no lap logger in Heat 5 yet');
  }
  bits.push(`${s.laps} lap${s.laps === 1 ? '' : 's'} recorded`);
  if (s.running) bits.push('<span style="color:var(--warn)">Heat 5 is running</span>');
  el.innerHTML = bits.join(' · ');
}
$('#td-logger').onclick = async () => {
  let r;
  try { r = await post('/api/lap_logger'); } catch (e) { return toast(e.message, true); }
  const m = modal('Lap logger', `<p>Saved: <code style="word-break:break-all">${esc(r.zip)}</code></p><ol>
    <li>Open the Heat 5 Mod Manager: <b>Mods Folder… &gt; Add zip</b> and pick <b>Track Studio Lap Logger.zip</b> (once is enough).</li>
    <li>Add your track's zip the same way (Build makes it).</li>
    <li>Start Heat 5, run <b>Practice</b> on the track and drive some clean laps. The logger only records on tracks made with the studio.</li>
    <li>Quit the game and press <b>2 · My laps &amp; teach the AI</b>.</li></ol>
    <button id="rv">Show in Explorer</button>`);
  $('#rv', m).onclick = () => post('/api/reveal', { path: r.zip }).catch((e) => toast(e.message, true));
};
$('#td-laps').onclick = async () => {
  const pid = $('#td-pick').value;
  if (!pid) return toast('Import a track first', true);
  let r;
  try { r = await post(`/api/p/${pid}/td_laps`); } catch (e) { return toast(e.message, true); }
  const fmt = (t) => t == null ? '–' : `${Math.floor(t / 60)}:${(t % 60).toFixed(3).padStart(6, '0')}`;
  if (!r.laps.length) {
    modal('My laps', `<p>No laps recorded on this track yet.</p><p class="muted">Add the track's zip and the lap logger ("1 · Download lap logger") in the Heat 5 Mod Manager, start the game, drive practice laps on the
      track, quit, and come back here. Laps are saved in ${esc(r.status.laps_dir || 'the game folder')}.</p>`);
    return;
  }
  const good = r.laps.filter((l) => l.ok).sort((a, b) => a.time - b.time);
  const pick = new Set(good.slice(0, 3).map((l) => l.file));        // the 3 fastest clean laps by default
  const m = modal('My laps', `<p class="muted">Tick the laps the AI should learn from: the fastest one sets the line's shape and the Cup lap target,
    the others are averaged in (smoother line). Laps through the pits, out laps and laps with a stop can't be used.</p>
    <table class="laps-t"><tr><th></th><th>When</th><th>Time</th><th>Session</th><th></th></tr>
    ${r.laps.map((l) => `<tr class="${l.ok ? '' : 'bad'} ${l.best ? 'best' : ''}"><td><input type="checkbox" data-f="${esc(l.file)}" ${l.ok ? '' : 'disabled'} ${pick.has(l.file) ? 'checked' : ''}></td>
      <td>${esc(l.when)}</td><td>${fmt(l.time)}</td><td>${esc(l.mode || '')}</td><td class="why">${l.ok ? (l.best ? 'fastest' : '') : esc(l.why)}</td></tr>`).join('')}</table>
    <button class="primary" id="teach" style="margin-top:10px">3 · Teach the AI these laps</button>
    <p class="muted small">It replaces the racing line and its speeds and sets the Cup lap target to your best lap. It is one step in the project's
      history: Undo in the editor puts the old line back. Build the track again afterwards and add the new zip in the Heat 5 Mod Manager.</p>`);
  $('#teach', m).onclick = async () => {
    const files = [...m.querySelectorAll('[data-f]:checked')].map((c) => c.dataset.f);
    if (!files.length) return toast('Tick at least one lap', true);
    $('#teach', m).disabled = true;
    try {
      const t = await post(`/api/p/${pid}/td_teach`, { files });
      const mm = modal('The AI learned your laps', `<p>Racing line from ${t.laps} lap${t.laps > 1 ? 's' : ''}: ${t.points} points, best ${fmt(t.best)} = the new Cup lap target.</p>
        <p class="muted">Build the track again and add the new zip in the Heat 5 Mod Manager to try the AI on it. Only the racing data is made again
        (about a minute): the art, collision and pictures are reused. AI speed and aggression in the AI step still apply on top.</p>
        <button class="primary" id="td-rebuild">Rebuild the track now</button> <span class="muted small" id="td-rb-state"></span>
        <pre class="log" id="td-rb-log" style="display:none;max-height:180px"></pre>`);
      $('#td-rebuild', mm).onclick = async () => {
        const b = $('#td-rebuild', mm), stt = $('#td-rb-state', mm), lg = $('#td-rb-log', mm);
        b.disabled = true; stt.textContent = 'building…'; lg.style.display = '';
        const t0 = Date.now();
        try {
          const { job } = await post(`/api/p/${pid}/build`, {});
          const j = await followJob(job, (lines) => { lg.textContent += lines.join('\n') + '\n'; lg.scrollTop = 1e9; });
          if (j.status === 'done') { stt.textContent = `done in ${Math.round((Date.now() - t0) / 1000)} s: add the new zip in the Heat 5 Mod Manager`; toast('The track is ready'); }
          else { stt.textContent = 'the build failed: ' + (j.error || ''); b.disabled = false; }
        } catch (e) { stt.textContent = e.message; b.disabled = false; }
        tdStatus();
      };
      tdStatus();
    } catch (e) { toast(e.message, true); $('#teach', m).disabled = false; }
  };
};
