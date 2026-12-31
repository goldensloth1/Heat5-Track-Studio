// Heat 5 Track Studio's part of the NH5 Track Line Editor page (editor.html itself is as its author made it): gives the editor the track file
// out of a finished mod zip, sends what changed back into the zip, and puts the blocking walls into the track itself.
(() => {
  const Q = new URLSearchParams(location.search), NAME = Q.get('zip') || '';
  let INFO = null, savedWalls = '[]', wrote = false, busy = false;
  const api = async (path, body) => {
    const r = await fetch('/api/lineedit/' + path, body === undefined ? undefined : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const j = await r.json().catch(() => ({ error: r.statusText }));
    if (!r.ok) throw new Error(j.error || r.statusText);
    return j;
  };
  const tell = (m) => parent !== window && parent.postMessage({ lineeditor: m }, location.origin);

  // ---- the track file: read piece by piece out of the zip
  function trackFile(info) {
    const load = async (a, b) => {
      const r = await fetch(`/api/lineedit/data?zip=${encodeURIComponent(NAME)}&start=${a}&end=${b}&stamp=${info.stamp}`);
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || 'the track file could not be read');
      return r.arrayBuffer();
    };
    // a saved track lies there unpacked, and the page reads it object by object (12 000 small reads): those come out of 4 MB pieces
    const PIECE = 4 << 20, kept = new Map();
    const piece = (k) => {
      let p = kept.get(k);
      if (p) kept.delete(k); else { p = load(k * PIECE, Math.min(info.size, (k + 1) * PIECE)); p.catch(() => kept.delete(k)); }
      kept.set(k, p);
      if (kept.size > 24) kept.delete(kept.keys().next().value);
      return p;
    };
    const slice = (a, b) => ({
      arrayBuffer: async () => {
        b = Math.min(b, info.size);
        if (b <= a) return new ArrayBuffer(0);
        const k = Math.floor(a / PIECE);
        if (b - a > PIECE / 8) return load(a, b);
        if (b <= (k + 1) * PIECE) return (await piece(k)).slice(a - k * PIECE, b - k * PIECE);
        const [p, q] = await Promise.all([piece(k), piece(k + 1)]), out = new Uint8Array(b - a), head = (k + 1) * PIECE - a;
        out.set(new Uint8Array(p, a - k * PIECE)); out.set(new Uint8Array(q, 0, b - a - head), head);
        return out.buffer;
      },
    });
    return { name: info.file, size: info.size, slice };
  }
  const wallKey = () => JSON.stringify(BW.walls.map((w) => w.map((v) => +(+v).toFixed(3))));

  async function openTrack(keepView) {
    const v = keepView ? { ...view } : null;
    INFO = await api('info?zip=' + encodeURIComponent(NAME));
    await openFile(trackFile(INFO));
    if (!T) return;
    BW.walls = INFO.walls.map((w) => w.w.slice()); savedWalls = wallKey(); bwInfo();
    if (v) { view.cx = v.cx; view.cz = v.cz; view.s = v.s; }
    draw(); header();
    tell({ opened: INFO.title });
  }

  // ---- the ground under a wall: a point every 2 m, on the level the nearest wall stands on
  function footOf(x, z) {
    let bd = 1e18, y = 0;
    for (const c of T.colliders) {
      if (!isWall(c) || !c.enabled) continue;
      for (let i = 0; i < c.P.length; i += 3) {
        const d = (c.P[i] - x) ** 2 + (c.P[i + 2] - z) ** 2;
        if (d < bd - 0.01 || (d < bd + 0.01 && c.P[i + 1] < y)) { bd = Math.min(d, bd); y = c.P[i + 1]; }
      }
    }
    return y;
  }
  function wallOut(w) {
    const old = INFO.walls.find((o) => o.w.every((v, i) => Math.abs(v - w[i]) < 0.002));
    if (old) return old;
    const n = Math.max(1, Math.ceil(Math.hypot(w[2] - w[0], w[3] - w[1]) / 2)), pts = [];
    let y = footOf(w[0], w[1]);
    for (let k = 0; k <= n; k++) {
      const x = w[0] + (w[2] - w[0]) * k / n, z = w[1] + (w[3] - w[1]) * k / n;
      const g = heightAt(x, z, y);
      if (g !== null && Math.abs(g - y) < 6) y = g;
      pts.push([x, y, z]);
    }
    return { w, pts };
  }

  const linesOut = () => ({ format: 'nh5-track-lines-1', file: FILE.name, lines: lines.map((L) => ({ name: L.name, kind: L.kind, vecs: L.vecs().map((v) => [v.x, v.y, v.z]) })) });

  // ---- save: only what changed is sent; the rest is copied from the zip
  writeTrack = async function (A) {
    const parts = [], bytes = [];
    for (const p of A.parts) {
      if (p instanceof Uint8Array) { parts.push([p.length]); bytes.push(p); } else parts.push([p.start, p.end]);
    }
    const stalls = T.stallLine ? T.stallLine.value.m_l.Array.filter((s) => s.preference_order < 1000000).length - REMOVED_CARS.size : 0;
    const head = new TextEncoder().encode(JSON.stringify({ name: NAME, stamp: INFO.stamp, parts, walls: BW.walls.map(wallOut), stalls, removed: REMOVED_CARS.size, lines: linesOut() }));
    const len = new Uint8Array(4); new DataView(len.buffer).setUint32(0, head.length, true);
    cover('Saving the track…');
    try {
      const r = await fetch('/api/lineedit/save', { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: new Blob([len, head, ...bytes]) });
      const j = await r.json(); if (!r.ok) throw new Error(j.error || r.statusText);
      for (let since = 0; ;) {
        const s = await (await fetch(`/api/job/${j.job}?since=${since}`)).json();
        for (const l of s.lines) log(l);
        if (s.lines.length) cover(s.lines[s.lines.length - 1].trim() + '…');
        since = s.next;
        if (s.status === 'failed') throw new Error(String(s.error).replace(/^\w+: /, ''));
        if (s.status !== 'running') break;
        await new Promise((res) => setTimeout(res, 300));
      }
    } finally { cover(null); }
    wrote = true; dirty = false;
    tell({ saved: INFO.title });
    return { name: FILE.name, getFile: async () => { wrote = false; INFO = await api('info?zip=' + encodeURIComponent(NAME)); return trackFile(INFO); } };
  };
  const wallsChanged = () => T && wallKey() !== savedWalls;
  const reopened = async () => {                                   // what the saved file holds is what the page works on from here
    if (wrote) { wrote = false; const was = $('log').textContent; await openTrack(true); $('log').textContent = was; log('Saved. Add the zip again in the Heat 5 Mod Manager to race it.'); } else {
      BW.walls = INFO.walls.map((w) => w.w.slice()); savedWalls = wallKey(); bwInfo(); header(); draw();
    }
  };
  for (const id of ['saveB', 'addStallsB', 'nlApplyB', 'ltSaveB']) {
    const b = $(id), own = b.onclick;
    b.onclick = async () => {
      if (busy || !T) return;
      busy = true;
      const ask = window.confirm, stampWas = INFO.stamp, onlyWalls = id === 'saveB' && wallsChanged();
      if (onlyWalls) window.confirm = (m) => (/^Nothing has changed/.test(m) ? true : ask.call(window, m));
      try { await own.call(b); } finally { window.confirm = ask; busy = false; }
      if (wrote || INFO.stamp !== stampWas) await reopened();
    };
  }
  // a crowd picture and its colours go into the track at once, and the page opens the saved track itself
  for (const id of ['crowdPicB', 'crowdLookB']) {
    const b = $(id), own = b.onclick;
    b.onclick = async () => {
      if (busy || !T) return;
      busy = true;
      const v = { ...view }, stampWas = INFO.stamp;
      try { await own.call(b); } finally { busy = false; }
      if (INFO.stamp === stampWas && !wrote) return;
      BW.walls = INFO.walls.map((w) => w.w.slice()); savedWalls = wallKey(); bwInfo();
      view.cx = v.cx; view.cz = v.cz; view.s = v.s; header(); draw();
    };
  }
  $('saveB').textContent = 'Save into the track';

  // ---- the page inside the studio
  let ov = null;
  function cover(text) {
    if (!text) { ov?.remove(); ov = null; return; }
    if (!ov) { ov = document.createElement('div'); ov.style.cssText = 'position:fixed;inset:0;background:rgba(0,0,0,.55);z-index:9999;display:flex;align-items:center;justify-content:center'; document.body.appendChild(ov); }
    ov.innerHTML = '<div style="background:#22262e;border:1px solid #3a404b;border-radius:8px;padding:20px 26px;max-width:460px;text-align:center"></div>';
    ov.firstChild.textContent = text;
  }
  const top = document.createElement('div');
  $('openB').parentNode.replaceWith(top);
  $('fileInfo').textContent = 'Opening…';
  function header() {
    top.innerHTML = '';
    const line = (t, cls) => { const d = document.createElement('div'); d.textContent = t; d.className = cls || 'small'; d.style.margin = '4px 0'; top.appendChild(d); return d; };
    const button = (t, fn) => { const b = document.createElement('button'); b.textContent = t; b.onclick = fn; b.style.margin = '2px 4px 2px 0'; top.appendChild(b); return b; };
    line(INFO.title, '').style.fontWeight = '600';
    line(INFO.edited ? `Built ${INFO.built}, last saved here ${INFO.edited}` : `Built ${INFO.built}`);
    if (INFO.can_restore) button('Back to the track as built', async () => {
      if (!confirm('Take out everything saved with the line editor and go back to the track as the studio built it?')) return;
      try { await api('restore', { name: NAME }); dirty = false; await openTrack(true); tell({ saved: INFO.title }); } catch (e) { alert(e.message); }
    });
    if (INFO.kept && !INFO.kept.used) {
      line(`You changed an earlier build of this track here (${INFO.kept.saved}). Putting it back replaces this build's AI lines, pit road and start line.`);
      button('Put those lines and walls back', async () => {
        const k = INFO.kept; k.used = true;
        if (k.lines) await importJSON({ text: async () => JSON.stringify(k.lines) });
        BW.walls = k.walls.map((w) => w.slice()); bwInfo(); dirty = true; updButtons(); header(); draw();
        log('The lines and walls of the earlier build are back. Check them, then save. Cameras, crowd, lights and stall changes have to be made again.');
      });
    }
  }
  $('impIn').accept = '.json';

  // walls are part of the track here: no walls.txt, no plugin
  const h2 = [...document.querySelectorAll('#side h2')].find((h) => /^Blocking walls/.test(h.textContent));
  if (h2) h2.innerHTML = 'Blocking walls <span class="small" style="text-transform:none;letter-spacing:0">(invisible, saved in the track)</span>';
  $('bwSaveB').parentNode.style.display = 'none';
  $('bwInfo').nextElementSibling.innerHTML = 'Close a hole cars can drive through: click <b>Draw Blocking Wall</b>, then where it starts and where it ends. Ends snap to a wall within 3 m; '
    + 'a green end is on a wall, a red end is not (a car could get past it). <b>Save into the track</b> puts the walls in the track itself.';
  for (const li of document.querySelectorAll('ul.help li')) {
    if (/^Draw Blocking Wall/.test(li.textContent)) li.innerHTML = '<b>Draw Blocking Wall</b>: click the button, click the end of one wall, then the start of the next: a cyan invisible wall closes the gap. '
      + 'Repeat for every gap, click the button again to stop, then <b>Save into the track</b>.';
  }
  $('saveB').parentNode.parentNode.querySelectorAll('.small').forEach((d) => {
    if (/^Keep a backup of the original/.test(d.textContent)) d.textContent = 'Saves into the finished track\'s zip. The track as it was built is kept, so you can always go back to it.';
  });

  // the studio puts stalls against the pit wall on purpose, and its track edges may reach past a wall: "Fix all" would undo that
  const note = document.createElement('div');
  note.className = 'small';
  note.innerHTML = 'Normal on a track from the studio: <b>stall within 1 m of a wall</b> (the pit boxes stand at the pit wall) and <b>Centerline: width crosses a wall</b>. Fix all changes those too.';
  $('fixB').parentNode.after(note);
  const fix = $('fixB').onclick;
  $('fixB').onclick = () => { if (confirm('Fix all also moves the pit stalls away from the pit wall and narrows the track edges, which the studio set this way on purpose.\n\nGo on? (Undo takes it back)')) fix.call($('fixB')); };

  // files the page wants to download land next to the finished tracks
  const click = HTMLAnchorElement.prototype.click;
  HTMLAnchorElement.prototype.click = function () {
    if (!this.download || !this.href.startsWith('blob:')) return click.call(this);
    const name = this.download;
    fetch(this.href).then((r) => r.text()).then((text) => api('export', { name, text })).then((r) => { log('Saved ' + r.path); alert('Saved:\n' + r.path); }, (e) => alert(e.message));
  };

  window.studioDirty = () => !!T && (dirty || wallsChanged());
  if (NAME) openTrack().catch((e) => { $('fileInfo').textContent = e.message; $('drop').textContent = e.message; });
})();
