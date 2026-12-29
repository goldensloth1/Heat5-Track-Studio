// Track layer in the viewport: lines (racing line + its edges, pit lane, start/finish, gates, stall / grid / camera markers)
// and, in Track mode, draggable handles. Works on its own copy of the track document; a finished drag hands back one
// change {path, old, new} for the page to send as an operation.
import * as THREE from 'three';

export const COL = { line: 0xffd33d, edge: 0x8b949e, pit: 0x39c5cf, stall: 0x58a6ff, grid: 0x3fb950, sf: 0xffffff, gate: 0xff7b72, camera: 0xd2a8ff };
export const KIND_NAME = { line: 'Racing line point', pit: 'Pit lane point', stall: 'Pit stall', grid: 'Grid slot', sf: 'Start / finish end', gate: 'Cut gate end', camera: 'TV camera' };
const SEL = new THREE.Color(0xff4fd8);

function tangents(P, closed) {
  const n = P.length, out = [];
  for (let i = 0; i < n; i++) {
    const a = P[closed ? (i - 1 + n) % n : Math.max(0, i - 1)], b = P[closed ? (i + 1) % n : Math.min(n - 1, i + 1)];
    let x = b[0] - a[0], z = b[2] - a[2]; const l = Math.hypot(x, z) || 1;
    out.push([x / l, z / l]);
  }
  return out;
}

// ---- Heat 5's own pit boxes, worked out the way the build does (studio/h5/gamedata.py): the stalls keep their places along the
// pit lane (the last n the base track has, or spread out when there are fewer), every car sits at the same distance from the lane
// (the stalls' median), the stall point is 4 m further out, the pit sign hangs off it in the base track's frame.
export function h5PitBoxes(t, fx) {
  const lane = (t.pit && t.pit.lane) || [], st = ((t.pit && t.pit.stalls) || []).filter((s) => s.p);
  if (lane.length < 2 || !fx || !fx.stalls) return [];
  const S = [0];
  for (let i = 1; i < lane.length; i++) S.push(S[i - 1] + Math.hypot(lane[i][0] - lane[i - 1][0], lane[i][2] - lane[i - 1][2]));
  const L = S[S.length - 1];
  const at = (sv) => {
    sv = Math.max(0, Math.min(L, sv));
    let j = 0; while (j < lane.length - 2 && S[j + 1] < sv) j++;
    const f = (sv - S[j]) / Math.max(S[j + 1] - S[j], 1e-9), a = lane[j], b = lane[j + 1];
    const p = [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
    let tx = b[0] - a[0], tz = b[2] - a[2]; const l = Math.hypot(tx, tz) || 1;
    return { p, t: [tx / l, tz / l], left: [tz / l, -tx / l] };
  };
  const project = (q) => {                     // station + sideways offset of a point on the lane
    let best = null;
    for (let i = 0; i < lane.length - 1; i++) {
      const a = lane[i], b = lane[i + 1], dx = b[0] - a[0], dz = b[2] - a[2], ll = dx * dx + dz * dz || 1e-9;
      const f = Math.max(0, Math.min(1, ((q[0] - a[0]) * dx + (q[2] - a[2]) * dz) / ll));
      const x = a[0] + dx * f, z = a[2] + dz * f, d = Math.hypot(q[0] - x, q[2] - z);
      if (!best || d < best.d) best = { d, s: S[i] + f * Math.sqrt(ll), i };
    }
    const g = at(best.s);
    return { s: best.s, lat: (q[0] - g.p[0]) * g.left[0] + (q[2] - g.p[2]) * g.left[1] };
  };
  const pr = st.map((s) => project(s.p));
  const med = (a) => { const b = [...a].sort((x, y) => x - y); return b.length ? b[b.length >> 1] : 0; };
  const side = pr.length ? (med(pr.map((x) => x.lat)) > 0 ? 1 : -1) : (t.pit.side === 'left' ? 1 : -1);
  const carLat = Math.max(3, Math.min(9, pr.length ? med(pr.map((x) => Math.abs(x.lat))) : 5));
  const n = fx.stalls, ss = pr.map((x) => x.s).sort((a, b) => a - b);
  const lo = 10, hi = L - 10 - (fx.pace_stall ? 15 : 0);
  let chosen;
  if (ss.length >= n) chosen = ss.slice(-n);
  else if (ss.length >= 20) chosen = ss;             // fewer than the base track has: the build adds none where pit road has no room
  else {
    const a = ss.length ? ss[0] : lo, b = ss.length ? ss[ss.length - 1] : hi;
    let sp = Math.max(6.5, (b - a) / Math.max(n - 1, 1)), span = sp * (n - 1);
    if (span > hi - lo) { sp = (hi - lo) / Math.max(n - 1, 1); span = sp * (n - 1); }
    const first = Math.max(lo, Math.min(hi - span, (a + b) / 2 - span / 2));
    chosen = Array.from({ length: n }, (_, k) => first + k * sp);
  }
  const bf = fx.banner || [-4, 0.2, 0.32, -1, 1];
  const own = pr.map((x) => [x.s, Math.abs(x.lat)]).sort((a, b) => a[0] - b[0]);
  const latAt = (sv) => {                            // the row need not run parallel to the lane (the build: within 2.5 m of the median)
    let b = null; for (const o of own) if (!b || Math.abs(o[0] - sv) < Math.abs(b[0] - sv)) b = o;
    return b ? Math.max(carLat - 2.5, Math.min(carLat + 2.5, b[1])) : carLat;
  };
  const mid = carLat;
  return chosen.map((sv) => {
    const g = at(sv), lx = g.left[0] * side, lz = g.left[1] * side, carLat = own.length ? latAt(sv) : mid;
    const car = [g.p[0] + lx * carLat, g.p[1], g.p[2] + lz * carLat];
    const q = [g.p[0] + lx * (carLat + 4), g.p[1], g.p[2] + lz * (carLat + 4)];
    const sign = [q[0] + g.t[0] * bf[0] + lx * bf[1], q[1] + bf[2], q[2] + g.t[1] * bf[0] + lz * bf[1]];
    const along = Math.abs(bf[3]) > 0.5;               // the sign faces along the lane (else across it)
    return { car, fwd: g.t, cross: [lx, lz], stall: q, sign, signAlong: along };
  });
}

export class TrackEdit {
  constructor(vp) {
    this.vp = vp;
    this.group = new THREE.Group();
    this.group.renderOrder = 10;
    vp.scene.add(this.group);
    this.handles = new THREE.Group();
    vp.scene.add(this.handles);
    this.active = false;
    this.t = null;
    this.sel = null;               // {kind, i}
    this.range = null;             // {a, b}: a stretch of racing line points, a forward to b (wraps)
    this.brush = { line: 30, pit: 10 };
    this.sphere = new THREE.SphereGeometry(1, 10, 8);
    this.meshes = {};
    this._scale = 0;
  }

  set(track) { this.t = structuredClone(track || {}); this.draw(); }
  setActive(on) { this.active = on; if (!on) this.sel = null; this.draw(); }
  setVisible(v) { this.group.visible = v; this.handles.visible = v && this.active; }

  // ---- data access
  list(kind) {
    const t = this.t;
    switch (kind) {
      case 'line': return (t.line && t.line.points) || [];
      case 'pit': return (t.pit && t.pit.lane) || [];
      case 'stall': return ((t.pit && t.pit.stalls) || []).map((s) => s.p);
      case 'grid': return [];          // Heat 5: the grid, gates and TV cameras come from the base track (not drawn, not edited)
      case 'sf': return t.sf && t.sf.l && t.sf.r ? [t.sf.l, t.sf.r] : [];
      case 'gate': return [];
      case 'camera': return [];
    }
    return [];
  }

  // the document path a kind lives under and its current value
  docValue(kind) {
    const t = this.t;
    switch (kind) {
      case 'line': return { path: ['line', 'points'], value: t.line.points };
      case 'pit': return { path: ['pit', 'lane'], value: t.pit.lane };
      case 'stall': return { path: ['pit', 'stalls'], value: t.pit.stalls };
      case 'grid': return { path: ['grid'], value: t.grid };
      case 'sf': return { path: ['sf'], value: t.sf };
      case 'gate': return { path: ['gates'], value: t.gates };
      case 'camera': return { path: ['cameras'], value: t.cameras };
    }
  }

  setPos(kind, i, p) {
    const t = this.t, q = p.map((x) => Math.round(x * 1000) / 1000);
    if (kind === 'line') t.line.points[i] = q;
    else if (kind === 'pit') t.pit.lane[i] = q;
    else if (kind === 'stall') t.pit.stalls[i].p = q;
    else if (kind === 'grid') t.grid[i].p = q;
    else if (kind === 'sf') t.sf[i ? 'r' : 'l'] = q;
    else if (kind === 'gate') { t.gates[i >> 1][i & 1 ? 'b' : 'a'] = q; delete t.gates[i >> 1].auto; }
    else if (kind === 'camera') t.cameras[i].p = q;
  }

  // ---- drawing
  draw() {
    this.group.clear();
    this.handles.clear();
    this.meshes = {};
    const t = this.t;
    if (!t) return;
    const line = (pts, color, closed, opacity = 0.95) => {
      if (!pts || pts.length < 2) return;
      const v = pts.map((p) => new THREE.Vector3(p[0], p[1] + 0.3, p[2]));
      if (closed) v.push(v[0].clone());
      const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(v),
        new THREE.LineBasicMaterial({ color, depthTest: false, transparent: true, opacity }));
      l.renderOrder = 10;
      this.group.add(l);
    };
    const segs = (pairs, color) => {
      if (!pairs.length) return;
      const v = pairs.flat().map((p) => new THREE.Vector3(p[0], p[1] + 0.3, p[2]));
      const l = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(v),
        new THREE.LineBasicMaterial({ color, depthTest: false, transparent: true, opacity: 0.95 }));
      l.renderOrder = 10;
      this.group.add(l);
    };
    const P = this.list('line');
    line(P, COL.line, true);
    if (this.range && P.length) {
      const idx = this.rangeIdx();
      line(idx.map((i) => [P[i][0], P[i][1] + 0.15, P[i][2]]), 0xff4fd8, false, 1);
    }
    // racing surface edges from the per-point widths (left = up x forward in the AC frame)
    const L = t.line && t.line.left, R = t.line && t.line.right;
    if (P.length > 2 && L && R && L.length === P.length) {
      const tg = tangents(P, true);
      line(P.map((p, i) => [p[0] + tg[i][1] * L[i], p[1], p[2] - tg[i][0] * L[i]]), COL.edge, true, 0.6);
      line(P.map((p, i) => [p[0] - tg[i][1] * R[i], p[1], p[2] + tg[i][0] * R[i]]), COL.edge, true, 0.6);
    }
    line(this.list('pit'), COL.pit, false);
    const sf = this.list('sf'); if (sf.length) segs([sf], COL.sf);
    const yawTick = (items, len) => items.filter((s) => s.p).map((s) => [s.p, [s.p[0] + Math.sin(s.yaw || 0) * len, s.p[1], s.p[2] + Math.cos(s.yaw || 0) * len]]);
    const stalls = (t.pit && t.pit.stalls) || [];
    const h5 = this.h5pit ? h5PitBoxes(t, this.h5pit) : [];
    if (h5.length) {
      // 2026-12-21 (user: "I want the heat 5 pitboxes to show up so you can move them around"): what Heat 5 itself uses at each
      // stall: the car box where the car stops (orange), its stall point (where the crew stands) and the pit sign board.
      // Drag the blue stall handles in the Pit road step: the boxes follow (moving one sideways moves the whole row).
      const v = [], sg = [];
      for (const b of h5) {
        const f = b.fwd, r = b.cross;
        const c = (a, w) => new THREE.Vector3(b.car[0] + f[0] * a + r[0] * w, b.car[1] + 0.1, b.car[2] + f[1] * a + r[1] * w);
        const q = [c(2.6, 1.15), c(2.6, -1.15), c(-2.6, -1.15), c(-2.6, 1.15)];
        for (let k = 0; k < 4; k++) v.push(q[k], q[(k + 1) % 4]);
        v.push(c(2.6, 0), c(1.5, 0));
        v.push(c(0, 1.15), new THREE.Vector3(b.stall[0], b.stall[1] + 0.1, b.stall[2]));            // car -> stall point
        // the sign board: 2 m wide, 1.2 m tall on a post
        const ax = b.signAlong ? [r[0], r[1]] : [f[0], f[1]];
        const s0 = b.sign, w = 1.0;
        const P = (u, h) => new THREE.Vector3(s0[0] + ax[0] * u, s0[1] + h, s0[2] + ax[1] * u);
        sg.push(P(-w, 1.0), P(w, 1.0), P(w, 1.0), P(w, 2.2), P(w, 2.2), P(-w, 2.2), P(-w, 2.2), P(-w, 1.0), P(0, 0), P(0, 1.0));
      }
      const mk = (pts, color, op) => {
        const l = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts),
          new THREE.LineBasicMaterial({ color, transparent: true, opacity: op, depthTest: false }));
        l.renderOrder = 11; this.group.add(l);
      };
      mk(v, 0xffa657, 0.9);
      mk(sg, 0xffffff, 0.75);
      if (this.active) segs(yawTick(stalls, 3), COL.stall);
    } else if (this.active) segs(yawTick(stalls, 3), COL.stall);
    else if (stalls.length) {
      // 2026-12-21 (user: "blue blobs on pit road look bad"): outside the editing steps a stall is a faint car-sized box on the
      // ground (5.2 x 2.4 m, nose = its yaw) instead of a dot and a stick; the dots come back when editing (Pit road step)
      const v = [];
      for (const st of stalls) {
        if (!st.p) continue;
        const y = st.yaw || 0, f = [Math.sin(y), Math.cos(y)], r = [Math.cos(y), -Math.sin(y)];
        const c = (a, b) => new THREE.Vector3(st.p[0] + f[0] * a + r[0] * b, st.p[1] + 0.08, st.p[2] + f[1] * a + r[1] * b);
        const q = [c(2.6, 1.2), c(2.6, -1.2), c(-2.6, -1.2), c(-2.6, 1.2)];
        for (let k = 0; k < 4; k++) v.push(q[k], q[(k + 1) % 4]);
        v.push(c(2.6, 0), c(1.6, 0));                    // the nose
      }
      const l = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(v),
        new THREE.LineBasicMaterial({ color: 0xcfe3ff, transparent: true, opacity: 0.45 }));
      l.renderOrder = 9;
      this.group.add(l);
    }
    // markers / handles (only while editing: Track mode)
    const kinds = this.active ? ['line', 'pit', 'stall', 'grid', 'sf', 'gate', 'camera'] : [];
    for (const k of kinds) {
      const pts = this.list(k);
      if (!pts.length) continue;
      const m = new THREE.InstancedMesh(this.sphere, new THREE.MeshBasicMaterial({ color: 0xffffff, depthTest: false, transparent: true }), pts.length);
      m.userData.kind = k;
      m.renderOrder = 12;
      const c = new THREE.Color(COL[k]);
      const inRange = k === 'line' && this.range ? new Set(this.rangeIdx()) : null;
      for (let i = 0; i < pts.length; i++) m.setColorAt(i, (this.sel && this.sel.kind === k && this.sel.i === i) || (inRange && inRange.has(i)) ? SEL : c);
      this.meshes[k] = m;
      (this.active ? this.handles : this.group).add(m);
    }
    this._scale = 0;
    this.update(true);
  }

  // handles keep a constant size on screen
  update(force) {
    const cam = this.vp.camera;
    const d = cam.isOrthographicCamera ? (cam.top - cam.bottom) / cam.zoom : cam.position.distanceTo(this.vp.controls.target);
    const s = Math.max(0.15, d * (cam.isOrthographicCamera ? 0.004 : 0.0045));
    if (!force && Math.abs(s - this._scale) / (this._scale || 1) < 0.08) return;
    this._scale = s;
    const M = new THREE.Matrix4(), q = new THREE.Quaternion();
    for (const [k, m] of Object.entries(this.meshes)) {
      const pts = this.list(k);
      const big = k === 'line' || k === 'pit' ? 0.7 : 1.1;
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        M.compose(new THREE.Vector3(p[0], p[1] + 0.3, p[2]), q, new THREE.Vector3(1, 1, 1).multiplyScalar(s * big));
        m.setMatrixAt(i, M);
      }
      m.instanceMatrix.needsUpdate = true;
      m.computeBoundingSphere();
    }
  }

  pick(ray) {
    if (!this.active) return null;
    const hits = ray.intersectObjects(Object.values(this.meshes), false);
    if (!hits.length) return null;
    // prefer the rarer, bigger kinds over line points when both are under the cursor
    const order = ['sf', 'gate', 'camera', 'grid', 'stall', 'pit', 'line'];
    hits.sort((a, b) => order.indexOf(a.object.userData.kind) - order.indexOf(b.object.userData.kind) || a.distance - b.distance);
    return { kind: hits[0].object.userData.kind, i: hits[0].instanceId };
  }

  select(s) { this.sel = s; this.range = null; this.draw(); }

  // a stretch between two racing line points: the shorter way round the lap
  setRange(a, b) {
    const n = this.list('line').length;
    if (!n || a === b) { this.range = null; this.draw(); return null; }
    if ((b - a + n) % n > n / 2) [a, b] = [b, a];
    this.range = { a, b };
    this.draw();
    return this.range;
  }

  rangeIdx() {
    const r = this.range, n = this.list('line').length;
    if (!r || !n) return [];
    const out = [];
    for (let i = r.a; ; i = (i + 1) % n) { out.push(i); if (i === r.b || out.length > n) break; }
    return out;
  }

  rangeLength() {
    const P = this.list('line'), idx = this.rangeIdx();
    let s = 0;
    for (let k = 1; k < idx.length; k++) s += Math.hypot(P[idx[k]][0] - P[idx[k - 1]][0], P[idx[k]][2] - P[idx[k - 1]][2]);
    return s;
  }

  // ---- dragging: start with the ground point under the cursor, move with each new ground point
  startDrag(sel, ground) {
    const dv = this.docValue(sel.kind);
    this.drag = { sel, start: ground, old: structuredClone(dv.value), orig: this.list(sel.kind).map((p) => [...p]) };
  }

  moveDrag(ground) {
    const d = this.drag;
    if (!d || !ground) return;
    const delta = [ground[0] - d.start[0], ground[1] - d.start[1], ground[2] - d.start[2]];
    const { kind, i } = d.sel;
    if (kind === 'line' || kind === 'pit') {
      // brush: neighbours along the line follow with a cosine falloff over `brush` metres of arc length
      const O = d.orig, n = O.length, closed = kind === 'line', rad = this.brush[kind];
      const dist = new Float64Array(n).fill(Infinity); dist[i] = 0;
      for (const dir of [1, -1]) {
        let s = 0;
        for (let k = 1; k < n; k++) {
          const j = closed ? (i + dir * k + n * 2) % n : i + dir * k;
          if (j < 0 || j >= n) break;
          const pj = closed ? (j - dir + n) % n : j - dir;
          s += Math.hypot(O[j][0] - O[pj][0], O[j][2] - O[pj][2]);
          if (s > rad) break;
          dist[j] = Math.min(dist[j], s);
        }
      }
      for (let j = 0; j < n; j++) {
        if (dist[j] === Infinity) continue;
        const w = rad > 0 ? 0.5 + 0.5 * Math.cos(Math.PI * Math.min(1, dist[j] / rad)) : (j === i ? 1 : 0);
        this.setPos(kind, j, [O[j][0] + delta[0] * w, O[j][1] + delta[1] * w, O[j][2] + delta[2] * w]);
      }
    } else if (kind === 'camera') {
      const o = d.orig[i];
      this.setPos(kind, i, [o[0] + delta[0], o[1] + delta[1], o[2] + delta[2]]);     // keeps its height above the ground
    } else {
      this.setPos(kind, i, [...ground]);
    }
    this.draw();
  }

  endDrag() {
    const d = this.drag; this.drag = null;
    if (!d) return null;
    const dv = this.docValue(d.sel.kind);
    if (JSON.stringify(dv.value) === JSON.stringify(d.old)) return null;
    return { kind: d.sel.kind, path: dv.path, old: d.old, new: structuredClone(dv.value) };
  }

  bounds() {
    const P = this.list('line');
    if (P.length < 3) return null;
    const b = new THREE.Box3().setFromPoints(P.map((p) => new THREE.Vector3(p[0], p[1], p[2])));
    b.expandByVector(b.getSize(new THREE.Vector3()).multiplyScalar(0.08));
    return b;
  }
}
