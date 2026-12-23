// Mesh mode: pick vertices / edges / faces on one object; the edits themselves run on the server (core/meshedit.py) as
// one undoable operation each. Selections are in the mesh file's own vertex / triangle numbers.
import * as THREE from 'three';

const FACE_COL = 0xff9f1c, VERT_COL = 0xffe14d;

export class MeshEdit {
  constructor(vp) {
    this.vp = vp;
    this.id = null;
    this.mode = 'face';
    this.faces = new Set();
    this.verts = new Set();
    this.onChange = () => {};
  }

  get active() { return !!this.id; }

  start(id) {
    this.stop();
    const o = this.vp.objs.get(id);
    if (!o || !o.isMesh || !o.geometry.index) return false;
    this.id = id; this.obj = o;
    this._rebuild();
    return true;
  }

  stop() {
    for (const k of ['wire', 'fsel', 'vsel']) if (this[k]) { this[k].removeFromParent(); this[k].geometry.dispose(); this[k] = null; }
    this.id = null; this.obj = null; this.geom = null;
    this.faces.clear(); this.verts.clear();
  }

  setMode(m) { this.mode = m; this.clear(); }

  clear() { this.faces.clear(); this.verts.clear(); this._draw(); this.onChange(); }

  selectAll() {
    this.clear();
    const n = this.geom.index.count / 3;
    if (this.mode === 'face') for (let i = 0; i < n; i++) this.faces.add(i);
    else for (let i = 0; i < this.geom.attributes.position.count; i++) this.verts.add(i);
    this._draw(); this.onChange();
  }

  selection() { return { verts: [...this.verts], faces: [...this.faces] }; }

  count() {
    return this.mode === 'face' ? `${this.faces.size} face(s)` : this.mode === 'edge' ? `${this.verts.size} vertices (edges)` : `${this.verts.size} vertices`;
  }

  // the object got a new mesh (an edit, undo): the old numbers mean nothing now
  tick() {
    if (this.obj && this.obj.geometry !== this.geom) this._rebuild();
  }

  _rebuild() {
    for (const k of ['wire', 'fsel', 'vsel']) if (this[k]) { this[k].removeFromParent(); this[k].geometry.dispose(); this[k] = null; }
    this.geom = this.obj.geometry;
    this.faces.clear(); this.verts.clear();
    if (this.geom.index && this.geom.index.count / 3 < 300000) {
      this.wire = new THREE.LineSegments(new THREE.WireframeGeometry(this.geom),
        new THREE.LineBasicMaterial({ color: 0x8fd3ff, transparent: true, opacity: 0.35, depthTest: true }));
      this.wire.renderOrder = 5;
      this.obj.add(this.wire);
    }
    this.onChange();
  }

  click(ray, add) {
    if (!this.obj) return;
    const hit = ray.intersectObject(this.obj, false)[0];
    if (!add) { this.faces.clear(); this.verts.clear(); }
    if (hit && hit.faceIndex != null) {
      const f = hit.faceIndex, I = this.geom.index.array, P = this.geom.attributes.position;
      const p = this.obj.worldToLocal(hit.point.clone());
      const v = [I[f * 3], I[f * 3 + 1], I[f * 3 + 2]];
      const at = (i) => new THREE.Vector3(P.getX(i), P.getY(i), P.getZ(i));
      const tog = (set, k) => { if (add && set.has(k)) set.delete(k); else set.add(k); };
      if (this.mode === 'face') tog(this.faces, f);
      else if (this.mode === 'vertex') {
        let best = v[0], bd = Infinity;
        for (const i of v) { const d = at(i).distanceToSquared(p); if (d < bd) { bd = d; best = i; } }
        tog(this.verts, best);
      } else {
        let best = null, bd = Infinity;
        const seg = new THREE.Line3(), q = new THREE.Vector3();
        for (const [a, b] of [[v[0], v[1]], [v[1], v[2]], [v[2], v[0]]]) {
          seg.set(at(a), at(b)); seg.closestPointToPoint(p, true, q);
          const d = q.distanceToSquared(p);
          if (d < bd) { bd = d; best = [a, b]; }
        }
        const both = add && this.verts.has(best[0]) && this.verts.has(best[1]);
        for (const i of best) both ? this.verts.delete(i) : this.verts.add(i);
      }
    }
    this._draw(); this.onChange();
  }

  _draw() {
    for (const k of ['fsel', 'vsel']) if (this[k]) { this[k].removeFromParent(); this[k].geometry.dispose(); this[k] = null; }
    if (!this.obj) return;
    const P = this.geom.attributes.position, I = this.geom.index.array;
    if (this.faces.size) {
      const a = new Float32Array(this.faces.size * 9);
      let k = 0;
      for (const f of this.faces) for (let c = 0; c < 3; c++) { const i = I[f * 3 + c]; a[k++] = P.getX(i); a[k++] = P.getY(i); a[k++] = P.getZ(i); }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(a, 3));
      this.fsel = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: FACE_COL, transparent: true, opacity: 0.5, side: THREE.DoubleSide,
        polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2, depthWrite: false }));
      this.fsel.renderOrder = 6;
      this.obj.add(this.fsel);
    }
    if (this.verts.size) {
      const a = new Float32Array(this.verts.size * 3);
      let k = 0;
      for (const i of this.verts) { a[k++] = P.getX(i); a[k++] = P.getY(i); a[k++] = P.getZ(i); }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(a, 3));
      this.vsel = new THREE.Points(g, new THREE.PointsMaterial({ color: VERT_COL, size: 8, sizeAttenuation: false, depthTest: false }));
      this.vsel.renderOrder = 7;
      this.obj.add(this.vsel);
    }
  }
}
