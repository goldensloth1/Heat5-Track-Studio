// 3D viewport: the project's node tree as three.js objects (one Object3D per node, same parent / local TRS as the scene
// document), shared geometry per mesh hash (instancing), textures from the server's previews, picking, the move / rotate /
// scale gizmo and the track overlay. The viewport never writes the project: it calls back with the edit it wants.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { TransformControls } from 'three/addons/TransformControls.js';
import { postBinary } from './api.js';
import { TrackEdit } from './trackedit.js';
import { MeshEdit } from './meshedit.js';
import { trackMaterial } from './acmat.js';

THREE.ColorManagement.enabled = false;          // before any colour is made (see the renderer setup)

const EMPTY = new THREE.BufferGeometry();
const NOT_GAME_MAT = new THREE.MeshBasicMaterial({ color: 0xb46cff, transparent: true, opacity: 0.28, depthWrite: false, side: THREE.DoubleSide });
const SEL_COLOR = 0x3d8bfd;
export const PREVIEW_V = 3;
// the Surfaces / Collision views colour every driving surface by its type (v1's colours)
export const SURF_COLORS = {
  ROAD: [0.30, 0.34, 0.42], KERB: [0.85, 0.15, 0.15], APRON: [0.62, 0.55, 0.40], APRON_PITS: [0.20, 0.62, 0.62],
  PIT: [0.55, 0.30, 0.75], PITSTALL: [0.85, 0.45, 0.95], CONCRETE: [0.75, 0.75, 0.72], GRASS: [0.25, 0.65, 0.22],
  SAND: [0.90, 0.80, 0.35], GRAVEL: [0.70, 0.65, 0.55], DIRT: [0.50, 0.33, 0.18], WALL: [1.0, 0.45, 0.10],
};
export function surfColor(k) {
  if (SURF_COLORS[k]) return SURF_COLORS[k];
  let h = 0; for (const c of k || '') h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return [((h & 255) / 255) * 0.7 + 0.3, (((h >> 8) & 255) / 255) * 0.7 + 0.3, (((h >> 16) & 255) / 255) * 0.7 + 0.3];
}
const SURF_MATS = new Map();
function surfMat(k) {
  let m = SURF_MATS.get(k);
  if (!m) { const c = k ? surfColor(k) : [0.42, 0.42, 0.42]; m = new THREE.MeshLambertMaterial({ color: new THREE.Color(...c), side: THREE.DoubleSide });
    if (k) {           // drawn over the road it lies on: a small bias on the (logarithmic) depth, ~0.01 % of the distance
      m.onBeforeCompile = (sh) => { sh.fragmentShader = sh.fragmentShader.replace('#include <logdepthbuf_fragment>',
        '#include <logdepthbuf_fragment>' + String.fromCharCode(10) + '#if defined( USE_LOGDEPTHBUF )' + String.fromCharCode(10) + '  gl_FragDepth -= 3e-5;' + String.fromCharCode(10) + '#endif'); };
      m.customProgramCacheKey = () => 'surf-bias';
    }
    SURF_MATS.set(k, m); }
  return m;
}           // bump when the server's preview images change (they are cached for a year)

export function parseTSM(buf, off, len) {
  const b = new Uint8Array(buf, off, 4);
  const magic = String.fromCharCode(b[0], b[1], b[2], b[3]);
  const dv = new DataView(buf, off, len);
  const out = {};
  let p, nv, ni, flags;
  if (magic === 'TSM2') {
    nv = dv.getUint32(8, true); ni = dv.getUint32(12, true); flags = dv.getUint32(16, true); p = 44;
  } else if (magic === 'TSM1') {
    nv = dv.getUint32(4, true); ni = dv.getUint32(8, true) * 3; flags = dv.getUint32(12, true); p = 16;
    flags = (flags & 1 ? 1 : 0) | (flags & 2 ? 2 : 0);
  } else throw new Error('not a mesh file');
  out.pos = new Float32Array(buf, off + p, nv * 3); p += nv * 12;
  if (flags & 1) { out.nrm = new Float32Array(buf, off + p, nv * 3); p += nv * 12; }
  if (flags & 2) { out.uv0 = new Float32Array(buf, off + p, nv * 2); p += nv * 8; }
  if (flags & 4) { out.uv1 = new Float32Array(buf, off + p, nv * 2); p += nv * 8; }
  if (flags & 8) { p += nv * 16; }
  if (flags & 16) { p += nv * 4; }
  out.idx = new Uint32Array(buf, off + p, ni);
  return out;
}

function geometryOf(m) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(m.pos, 3));
  if (m.uv0) g.setAttribute('uv', new THREE.BufferAttribute(m.uv0, 2));
  if (m.uv1) g.setAttribute('uv1', new THREE.BufferAttribute(m.uv1, 2));
  g.setIndex(new THREE.BufferAttribute(m.idx, 1));
  if (m.nrm) g.setAttribute('normal', new THREE.BufferAttribute(m.nrm, 3));
  else g.computeVertexNormals();
  g.computeBoundingSphere();
  g.computeBoundingBox();
  return g;
}

export class Viewport {
  constructor(el, cb) {
    this.el = el;
    this.cb = cb;                  // {select(ids, add), edit(label, ch), status(text)}
    this.objs = new Map();         // node id -> Object3D
    this.geoms = new Map();        // mesh ref -> BufferGeometry
    this.mats = new Map();         // material id -> Material
    this.texs = new Map();         // texture ref -> Texture
    this.sel = [];
    this.helpers = new Map();
    this.opt = { notGame: false, track: true, wire: false, shade: 'tex' };   // shade: tex | surf | phys
    this.keys = new Set();

    const r = this.renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true, preserveDrawingBuffer: true, powerPreference: 'high-performance' });
    r.setPixelRatio(Math.min(devicePixelRatio, 2));
    // raw colours end to end, as v1 and the source games draw: textures, sky and overlays are not colour-managed
    r.outputColorSpace = THREE.LinearSRGBColorSpace;
    el.appendChild(r.domElement);
    r.domElement.tabIndex = 0;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0.55, 0.64, 0.74);      // v1's sky colour (raw, like the track materials)
    this.shared = { uFog: { value: 2500 },                           // + the Sky and time preview (setSky); defaults = v1's light
      uSunDir: { value: new THREE.Vector3(0.35, 0.85, 0.4) }, uSunCol: { value: new THREE.Vector3(1, 1, 1) },
      uAmb: { value: 2.0 }, uFogCol: { value: new THREE.Vector3(0.74, 0.8, 0.87) } };                         // v1: fog from max(1.5 km, 4 x the view distance)
    this.world = new THREE.Group();
    this.scene.add(this.world);
    // 2026-12-21 (user: "the skybox looks like shit"): a sky dome round the camera instead of a flat colour: deep blue overhead,
    // pale haze at the horizon (= the fog colour, so far scenery melts into it), a soft glow round the sun, darker below the horizon.
    // AC tracks carry no sky of their own (the game draws it); in Heat 5 the base track's sky is used.
    this.skyDome = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 24), new THREE.ShaderMaterial({
      uniforms: { uSunDir: this.shared.uSunDir, uFogCol: this.shared.uFogCol },
      vertexShader: 'varying vec3 vD; void main(){ vD = position; vec4 p = projectionMatrix * modelViewMatrix * vec4(position, 1.0); gl_Position = p.xyww; }',
      fragmentShader: `uniform vec3 uSunDir; uniform vec3 uFogCol; varying vec3 vD;
        float hs(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
        float vn(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
          return mix(mix(hs(i), hs(i + vec2(1, 0)), f.x), mix(hs(i + vec2(0, 1)), hs(i + vec2(1, 1)), f.x), f.y); }
        float fbm(vec2 p){ float a = 0.5, v = 0.0; for (int k = 0; k < 5; k++) { v += a * vn(p); p = p * 2.03 + 17.1; a *= 0.5; } return v; }
        void main(){
          vec3 d = normalize(vD); float h = d.y;
          vec3 zen = uFogCol * vec3(0.42, 0.62, 0.95);
          vec3 col = h > 0.0 ? mix(uFogCol, zen, pow(clamp(h, 0.0, 1.0), 0.55)) : mix(uFogCol, uFogCol * vec3(0.72, 0.74, 0.76), clamp(-h * 6.0, 0.0, 1.0));
          float s = max(dot(d, normalize(uSunDir)), 0.0);
          col += vec3(1.0, 0.93, 0.78) * (pow(s, 600.0) * 1.2 + pow(s, 12.0) * 0.18);
          // AC-like broken cumulus: clouds on a flat layer above the camera (flattened towards the horizon), lit on the sun side
          if (h > 0.0) {
            vec2 cp = d.xz / (h + 0.12) * 1.6;
            float c = smoothstep(0.48, 0.78, fbm(cp));
            float lit = 0.82 + 0.25 * smoothstep(-0.2, 0.9, dot(normalize(d.xz + 1e-4), normalize(uSunDir.xz + 1e-4)));
            vec3 cc = mix(uFogCol * 0.9, vec3(0.96, 0.96, 0.95) * lit, smoothstep(0.0, 0.6, c));
            col = mix(col, cc, c * 0.85 * smoothstep(0.0, 0.12, h));
          }
          gl_FragColor = vec4(col, 1.0);
        }`,
      side: THREE.BackSide, depthWrite: false, depthTest: false }));
    this.skyDome.renderOrder = -10; this.skyDome.frustumCulled = false;
    this.skyDome.onBeforeRender = (rr, sc, cam) => { this.skyDome.position.copy(cam.position); this.skyDome.scale.setScalar(cam.far * 0.9); };
    this.scene.add(this.skyDome);
    this.me = new MeshEdit(this);          // vertex / edge / face picking (Mesh mode)
    this.te = new TrackEdit(this);         // track lines + handles (Track mode)
    this.editMode = 'objects';
    this.hemi = new THREE.HemisphereLight(0xdfeaff, 0x4a4234, 1.6);
    this.scene.add(this.hemi);
    const sun = new THREE.DirectionalLight(0xffffff, 1.6);
    sun.position.set(0.4, 1, 0.3);
    this.scene.add(sun);
    this.sunLight = sun;
    this.persp = this.camera = new THREE.PerspectiveCamera(55, 1, 0.1, 50000);
    this.camera.position.set(0, 300, 300);
    this.ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 100000);
    this.ortho.userData.halfH = 100;
    this.view = 'persp';
    this.grid = null;
    this.pivot = new THREE.Object3D();        // gizmo target when several objects are selected
    this.scene.add(this.pivot);
    this.controls = new OrbitControls(this.camera, r.domElement);
    this.controls.screenSpacePanning = true;
    this.controls.zoomToCursor = true;
    this.controls.maxPolarAngle = Math.PI;
    // 2026-12-21: the first studio's controls (2026-12-13, user): hold right, or drag empty space with the left = look around from
    // where you are, mouse hidden + locked (mouse up = look up), W A S D Q E fly while held (eased); Alt + drag = orbit round the
    // point you look at; middle / Shift + drag = slide the view; every mouse move eased in over ~70 ms. OrbitControls only zooms.
    this.controls.enableRotate = false;
    this.controls.enablePan = false;
    this.controls.mouseButtons = { LEFT: null, MIDDLE: null, RIGHT: null };
    this.pend = { mode: null, yaw: 0, pitch: 0, px: 0, py: 0 };
    this.vel = new THREE.Vector3();
    this.flying = false;
    this.lookSens = +(localStorage.getItem('h5ts2.look') || 1) || 1;
    this.gizmo = new TransformControls(this.camera, r.domElement);
    this.gizmo.setSpace('local');
    this.scene.add(this.gizmo.getHelper());
    this.gizmo.addEventListener('dragging-changed', (e) => this._gizmoDrag(e.value));
    this.gizmo.addEventListener('objectChange', () => { this._movePivotGroup(); this._updateHelpers(); });
    this._makeAxes();
    this.ray = new THREE.Raycaster();
    this._pointer(r.domElement);
    this._lookInput(r.domElement);
    addEventListener('keydown', (e) => { if (!(e.target instanceof Element && e.target.closest('input,select,textarea'))) this.keys.add(e.code); });
    addEventListener('keyup', (e) => this.keys.delete(e.code));
    addEventListener('blur', () => this.keys.clear());
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
    this.clock = new THREE.Clock();
    // The view is drawn at full speed only while something happens: any input, data arriving, the camera still gliding. Otherwise twice a
    // second: a still picture of a big track kept the graphics card busy all the time, also during a build and behind a running game.
    this._awake = 0;
    for (const e of ['pointermove', 'pointerdown', 'pointerup', 'wheel', 'keydown', 'keyup', 'input', 'change', 'focus', 'resize'])
      addEventListener(e, () => this.wake(), { capture: true, passive: true });
    THREE.DefaultLoadingManager.onLoad = THREE.DefaultLoadingManager.onProgress = () => this.wake();
    r.setAnimationLoop(() => this._tick());
  }

  wake(ms = 1500) { this._awake = Math.max(this._awake, performance.now() + ms); }

  _tick() {
    const now = performance.now();
    if (now > this._awake && !this.keys.size && now - (this._drawn || 0) < 500) return;
    this._drawn = now;
    const e = this.camera.matrixWorld.elements, was = this._camWas || (this._camWas = new Float64Array(17));
    this._frame();
    let moved = Math.abs(this.camera.zoom - was[16]) > 1e-6;
    for (let i = 0; i < 16; i++) if (Math.abs(e[i] - was[i]) > 1e-5) moved = true;
    if (moved) { for (let i = 0; i < 16; i++) was[i] = e[i]; was[16] = this.camera.zoom; this.wake(300); }
  }

  resize() {
    this.wake();
    const w = this.el.clientWidth || 1, h = this.el.clientHeight || 1;
    this.renderer.setSize(w, h);
    this.persp.aspect = w / h;
    this.persp.updateProjectionMatrix();
    const o = this.ortho, hh = o.userData.halfH;
    o.left = -hh * w / h; o.right = hh * w / h; o.top = hh; o.bottom = -hh;
    o.updateProjectionMatrix();
  }

  // ---------------------------------------------------------------- views: perspective / top / front / side
  setView(v) {
    this.wake();
    this.stopView();
    const t = this.controls.target.clone();
    if (this.view === 'persp') this._perspOffset = this.persp.position.clone().sub(t);
    const dist = Math.max(10, (this._perspOffset || new THREE.Vector3(0, 300, 300)).length());
    this.view = v;
    let cam;
    if (v === 'persp') {
      cam = this.persp;
      cam.position.copy(t).add(this._perspOffset || new THREE.Vector3(0, 300, 300));
    } else {
      cam = this.ortho;
      const dir = { top: [0, 1, 1e-4], front: [0, 0, 1], side: [1, 0, 0] }[v];
      cam.position.copy(t).addScaledVector(new THREE.Vector3(...dir).normalize(), 20000);
      cam.userData.halfH = dist * Math.tan(THREE.MathUtils.degToRad(this.persp.fov / 2));
      cam.zoom = 1;
      // axis views stay on their axis: slide + zoom only (_lookInput)
    }
    cam.up.set(0, 1, 0);
    cam.lookAt(t);
    this.camera = cam;
    this.controls.object = cam;
    this.gizmo.camera = cam;
    this.resize();
    this.controls.update();
  }

  setGrid(on) {
    if (this.grid) { this.grid.removeFromParent(); this.grid.geometry.dispose(); this.grid = null; }
    if (!on) return;
    const box = this._trackBox || this._boundsOf([this.world]);
    const c = box.isEmpty() ? new THREE.Vector3() : box.getCenter(new THREE.Vector3());
    const ext = box.isEmpty() ? 1000 : Math.max(box.max.x - box.min.x, box.max.z - box.min.z);
    const size = Math.ceil(ext * 1.3 / 100) * 100;
    this.grid = new THREE.GridHelper(size, Math.min(1000, size / 10), 0x5b6b7c, 0x3a4552);   // 10 m cells
    this.grid.position.set(Math.round(c.x / 10) * 10, box.isEmpty() ? 0 : box.min.y - 0.05, Math.round(c.z / 10) * 10);
    this.grid.material.transparent = true; this.grid.material.opacity = 0.5;
    this.scene.add(this.grid);
  }

  setSnap(on) {
    this.gizmo.setTranslationSnap(on ? 1 : null);
    this.gizmo.setRotationSnap(on ? THREE.MathUtils.degToRad(15) : null);
    this.gizmo.setScaleSnap(on ? 0.1 : null);
  }

  _frame() {
    const dt = Math.min(this.clock.getDelta(), 0.1);
    this.shared.uFog.value = Math.max(1500, this.camera.position.distanceTo(this.controls.target) * 4);
    this._tickView(dt);
    this.controls.update();
    this._tickAxes();
    this._tickSun();
    this.te.update();
    if (this.me.active) this.me.tick();
    if (this.srcWorld) {                    // compare: the imported original on the left, the project on the right
      const r = this.renderer, el = r.domElement, w = el.clientWidth, h = el.clientHeight, half = Math.floor(w / 2);
      const cam = this.camera, a0 = cam.aspect, l0 = cam.left, r0 = cam.right;
      if (cam.isPerspectiveCamera) cam.aspect = half / h;
      else { const c = (l0 + r0) / 2, hw = (r0 - l0) / 4; cam.left = c - hw; cam.right = c + hw; }
      cam.updateProjectionMatrix();
      r.setScissorTest(true);
      this.srcWorld.visible = true; this.world.visible = false; this.te.group.visible = false; this.te.handles.visible = false;
      if (this.srcLine) this.srcLine.visible = true;
      r.setViewport(0, 0, half, h); r.setScissor(0, 0, half, h); r.render(this.scene, this.camera);
      this.srcWorld.visible = false; this.world.visible = true; this.te.setVisible(this.opt.track || this.editMode === 'track');
      if (this.srcLine) this.srcLine.visible = false;
      r.setViewport(half, 0, w - half, h); r.setScissor(half, 0, w - half, h); r.render(this.scene, this.camera);
      r.setViewport(0, 0, w, h); r.setScissorTest(false);
      if (cam.isPerspectiveCamera) cam.aspect = a0; else { cam.left = l0; cam.right = r0; }
      cam.updateProjectionMatrix();
      return;
    }
    this.renderer.render(this.scene, this.camera);
  }

  // ---- compare view: the source layer (as imported) side by side with the project, one camera
  setCompare(src, srcTrack) {
    if (this.srcWorld) { this.scene.remove(this.srcWorld); this.srcWorld = null; }
    if (this.srcLine) { this.scene.remove(this.srcLine); this.srcLine = null; }
    if (!src) { this.world.visible = true; this._resize && this._resize(); return; }
    const g = new THREE.Group();
    const W = {};
    const local = (n) => new THREE.Matrix4().compose(new THREE.Vector3(...n.t), new THREE.Quaternion(...n.r), new THREE.Vector3(...n.s));
    const world = (id) => {
      if (W[id]) return W[id];
      const n = src.nodes[id];
      const m = local(n);
      W[id] = n.parent && src.nodes[n.parent] ? world(n.parent).clone().multiply(m) : m;
      return W[id];
    };
    const mats = new Map(), refs = [];
    const mat = (mid) => {
      if (mats.has(mid)) return mats.get(mid);
      const d = (src.materials || {})[mid] || {};
      const m = trackMaterial(d, (r, ch) => this.texture(r, ch), this.shared);
      mats.set(mid, m);
      return m;
    };
    for (const [id, n] of Object.entries(src.nodes)) {
      if (n.kind !== 'mesh' || !n.mesh || n.deleted || n.hidden) continue;
      if (!this.opt.notGame && !n.in_game) continue;
      if (n.tags && n.tags.skinned) continue;
      const o = new THREE.Mesh(this.geoms.get(n.mesh) || EMPTY, mat(n.material));
      o.userData.mesh = n.mesh;
      o.matrixAutoUpdate = false;
      o.matrix.copy(world(id));
      g.add(o);
      if (!this.geoms.has(n.mesh)) refs.push(n.mesh);
    }
    g.visible = false;
    this.srcWorld = g;
    this.scene.add(g);
    const P = srcTrack && srcTrack.line && srcTrack.line.points;
    if (P && P.length > 1) {
      const v = P.map((p) => new THREE.Vector3(p[0], p[1] + 0.3, p[2])); v.push(v[0].clone());
      this.srcLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints(v), new THREE.LineBasicMaterial({ color: 0xffd33d, depthTest: false, transparent: true }));
      this.srcLine.renderOrder = 10; this.srcLine.visible = false;
      this.scene.add(this.srcLine);
    }
    if (refs.length) this._loadMeshes(refs);
  }

  // ---------------------------------------------------------------- building
  load(pid, scene, track) {
    this.loading = this._load(pid, scene, track);
    return this.loading;
  }

  async _load(pid, scene, track) {
    this.pid = pid;
    this.doc = scene;
    this.clear();
    for (const id of scene.roots) this._build(id, this.world);
    this.setTrack(track);
    this.frameAll();
    await this._loadMeshes();
    this.frameAll();
  }

  clear() {
    this.setSelection([]);
    this.world.clear();
    this.objs.clear();
    for (const g of this.geoms.values()) g.dispose();
    this.geoms.clear();
    for (const m of this.mats.values()) m.dispose();
    this.mats.clear();
    for (const t of this.texs.values()) t.dispose();
    this.texs.clear();
  }

  _build(id, parent) {
    const n = this.doc.nodes[id];
    if (!n) return;
    let o = this.objs.get(id);
    if (o) { parent.add(o); this._sync(o, n); return; }     // already built (a group coming back on undo keeps its children)
    if (n.kind === 'mesh' && n.mesh) {
      o = new THREE.Mesh(this.geoms.get(n.mesh) || EMPTY, this.material(n.material));
      o.userData.mesh = n.mesh;
    } else o = new THREE.Group();
    o.userData.id = id;
    o.matrixAutoUpdate = true;
    this.objs.set(id, o);
    parent.add(o);
    this._sync(o, n);
    for (const c of n.children || []) this._build(c, o);
  }

  _sync(o, n) {
    o.name = n.name;
    o.position.fromArray(n.t || [0, 0, 0]);
    o.quaternion.fromArray(n.r || [0, 0, 0, 1]);
    o.scale.fromArray(n.s || [1, 1, 1]);
    const farLod = n.lod && n.lod[0] > 0;
    const notGame = !n.in_game || farLod || (n.tags && n.tags.skinned);
    o.userData.notGame = notGame;
    // Surfaces / Collision views: the pieces cars touch show in their surface colour even when the game never draws them
    // (AC's physics-only meshes); Collision shows nothing else, Surfaces shows the drawn scenery grey
    const sh = this.opt.shade, phys = sh !== 'tex' && n.kind === 'mesh' && !!n.collision;
    o.visible = !n.hidden && !n.deleted && (phys || ((!notGame || this.opt.notGame || n.kind !== 'mesh') && !(sh === 'phys' && n.kind === 'mesh')));
    if (o.isMesh) {
      if (o.userData.mesh !== n.mesh) { o.userData.mesh = n.mesh; o.geometry = this.geoms.get(n.mesh) || EMPTY; }
      o.material = phys ? surfMat(n.collision) : notGame ? NOT_GAME_MAT : sh !== 'tex' ? surfMat(null) : this.material(n.material);
      o.castShadow = !!n.shadows;
    }
  }

  async _loadMeshes(extra) {
    const all = Object.values(this.doc.nodes).filter((n) => n.mesh).map((n) => n.mesh).concat(extra || []);
    const refs = [...new Set(all)].filter((r) => !this.geoms.has(r));
    let done = 0;
    const BATCH = 300;
    for (let i = 0; i < refs.length; i += BATCH) {
      const part = refs.slice(i, i + BATCH);
      const buf = await postBinary(`/api/p/${this.pid}/meshes`, { refs: part });
      const dv = new DataView(buf);
      let p = 4;
      const n = dv.getUint32(0, true);
      for (let k = 0; k < n; k++) {
        const rl = dv.getUint32(p, true); p += 4;
        const ref = new TextDecoder().decode(new Uint8Array(buf, p, rl)); p += rl; p += (4 - (rl + 4) % 4) % 4;
        const len = dv.getUint32(p, true); p += 4;
        if (len) {
          try { this.geoms.set(ref, geometryOf(parseTSM(buf, p, len))); } catch (e) { console.warn(ref, e); }
        }
        p += len + ((4 - len % 4) % 4);
      }
      done += part.length;
      this.cb.status(`Loading meshes ${done} / ${refs.length}`);
    }
    for (const o of this.objs.values()) if (o.isMesh) o.geometry = this.geoms.get(o.userData.mesh) || EMPTY;
    if (this.srcWorld) this.srcWorld.traverse((o) => { if (o.isMesh) o.geometry = this.geoms.get(o.userData.mesh) || EMPTY; });
    this.cb.status('');
  }

  material(mid) {
    if (!mid) return this._fallback || (this._fallback = new THREE.MeshLambertMaterial({ color: 0x888888 }));
    let m = this.mats.get(mid);
    if (m) return m;
    const d = this.doc.materials[mid] || {};
    m = trackMaterial(d, (r, ch) => this.texture(r, ch), this.shared, this.opt.wire);
    this.mats.set(mid, m);
    return m;
  }

  // ch: null = as stored, 'rgb' = colour only, 'a' = alpha as grey (see acmat.js); used raw, as v1 and the games do
  texture(ref, ch = null) {
    const key = ch ? ref + '|' + ch : ref;
    let t = this.texs.get(key);
    if (t) return t;
    t = new THREE.TextureLoader().load(`/api/p/${this.pid}/tex/${ref}?max=${ch === 'a' ? 1024 : 2048}${ch ? '&ch=' + ch : ''}&v=${PREVIEW_V}`);
    t.flipY = false;                       // source UVs are DirectX style (v down), as in v1's viewer
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.colorSpace = THREE.NoColorSpace;
    t.anisotropy = 8;
    this.texs.set(key, t);
    return t;
  }

  // ---------------------------------------------------------------- applying document changes
  // Called after the page's copy of the scene changed: changes = [{doc, path}] (already applied to this.doc).
  changed(changes) {
    this.wake();
    const nodes = new Set(), mats = new Set();
    let rebuild = false;
    for (const c of changes) {
      if (c.doc !== 'scene') continue;
      if (!c.path.length) { rebuild = true; break; }
      if (c.path[0] === 'nodes' && c.path.length >= 2) nodes.add(c.path[1]);
      else if (c.path[0] === 'materials' && c.path.length >= 2) mats.add(c.path[1]);
      // 'roots' only orders the top level: a node's parent field decides where its object hangs
    }
    if (rebuild) return 'rebuild';
    for (const mid of mats) {
      const old = this.mats.get(mid);
      this.mats.delete(mid);
      const m = this.material(mid);
      for (const o of this.objs.values()) if (o.isMesh && o.material === old) o.material = m;
      if (old) old.dispose();
    }
    let needMeshes = false;
    for (const id of nodes) {
      const n = this.doc.nodes[id];
      let o = this.objs.get(id);
      if (!n) {                          // removed
        if (o) { o.removeFromParent(); this.objs.delete(id); }
        continue;
      }
      const par = n.parent ? this.objs.get(n.parent) : this.world;
      if (!o) { if (par) { this._build(id, par); needMeshes = true; } continue; }
      if (par && o.parent !== par) par.add(o);
      this._sync(o, n);
      if (o.isMesh && n.mesh && o.userData.mesh !== n.mesh) {      // new geometry (a bent road): the old one shows until it loads
        o.userData.mesh = n.mesh;
        if (this.geoms.has(n.mesh)) o.geometry = this.geoms.get(n.mesh);
      }
      if (n.mesh && !this.geoms.has(n.mesh)) needMeshes = true;
    }
    if (needMeshes) this._loadMeshes();
    this._updateHelpers();
    if (this.sel.length === 1) this._attachGizmo();
    return null;
  }

  setOption(k, v) {
    this.opt[k] = v;
    if (k === 'notGame' || k === 'shade') for (const [id, o] of this.objs) this._sync(o, this.doc.nodes[id]);
    if (k === 'track') this.te.setVisible(v);
    if (k === 'wire') for (const m of this.mats.values()) m.wireframe = v;
  }

  // ---------------------------------------------------------------- track layer
  setTrack(t) {
    this.te.set(t);
    this._trackBox = this.te.bounds();
  }

  setEditMode(m) {
    if (m !== 'track' && this.brush) this.setBrush(null);
    this.editMode = m;
    if (m !== 'mesh') this.me.stop();
    this.te.setActive(m === 'track');
    this.te.setVisible(this.opt.track || m === 'track');
    if (m === 'track' || m === 'mesh') { this.setSelection([]); }
  }

  // orbit around a point from `dist` metres away (keeps the view direction)
  lookAt(p, dist = 30) {
    this.stopView();
    const t = new THREE.Vector3(p[0], p[1], p[2]);
    const dir = this.camera.position.clone().sub(this.controls.target).normalize();
    this.controls.target.copy(t);
    if (this.camera.isOrthographicCamera) this.camera.position.copy(t).add(dir.multiplyScalar(500));
    else this.camera.position.copy(t).add(dir.multiplyScalar(dist));
    this.controls.update();
  }

  // terrain brush in Track mode: null = off, else {radius}; a ring follows the cursor, a click calls cb.brushClick(point)
  setBrush(b) {
    if (!this.ring) {
      const pts = []; for (let i = 0; i <= 64; i++) { const a = i / 64 * Math.PI * 2; pts.push(new THREE.Vector3(Math.cos(a), 0, Math.sin(a))); }
      this.ring = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0xff9f1c, depthTest: false, transparent: true }));
      this.ring.renderOrder = 14; this.ring.visible = false;
      this.scene.add(this.ring);
    }
    this.brush = b;
    if (!b) this.ring.visible = false; else this.ring.scale.setScalar(b.radius);
  }

  // the point on the road under the cursor: collision surfaces first (not walls), then anything drawn, then a level plane
  groundAt(e, planeY) {
    this._setRay(e);
    const surf = [], other = [];
    this.world.traverseVisible((o) => {
      if (!o.isMesh || o.geometry === EMPTY) return;
      const n = this.doc.nodes[o.userData.id];
      if (n && n.category === 'sky') return;                 // the sky dome is never the ground
      (n && n.collision && n.collision !== 'WALL' ? surf : other).push(o);
    });
    for (const list of [surf, other]) {
      const h = this.ray.intersectObjects(list, false)[0];
      if (h) return h.point.toArray();
    }
    const pl = new THREE.Plane(new THREE.Vector3(0, 1, 0), -(planeY || 0));
    const p = this.ray.ray.intersectPlane(pl, new THREE.Vector3());
    return p ? p.toArray() : null;
  }

  _setRay(e) {
    const rc = this.renderer.domElement.getBoundingClientRect();
    const v = new THREE.Vector2(((e.clientX - rc.left) / rc.width) * 2 - 1, -((e.clientY - rc.top) / rc.height) * 2 + 1);
    this.ray.setFromCamera(v, this.camera);
  }

  // ---------------------------------------------------------------- camera
  _boundsOf(objs) {
    const box = new THREE.Box3();
    for (const o of objs) {
      o.updateWorldMatrix(true, true);
      o.traverseVisible((x) => {
        if (x.isMesh && x.geometry !== EMPTY && x.geometry.boundingBox && x.material !== NOT_GAME_MAT) {
          box.union(x.geometry.boundingBox.clone().applyMatrix4(x.matrixWorld));
        }
      });
    }
    return box;
  }

  frameAll() {
    // the racing line first: sky domes / backdrop panoramas are kilometres wide and would frame nothing useful
    let box = this._trackBox ? this._trackBox.clone() : new THREE.Box3();
    if (box.isEmpty()) box = this._boundsOf([this.world]);
    this._frameBox(box);
  }

  frameSelection() {
    const objs = this.sel.map((id) => this.objs.get(id)).filter(Boolean);
    if (!objs.length) return this.frameAll();
    let box = this._boundsOf(objs);
    if (box.isEmpty()) { box = new THREE.Box3(); for (const o of objs) box.expandByPoint(o.getWorldPosition(new THREE.Vector3())); box.expandByScalar(5); }
    this._frameBox(box);
  }

  _frameBox(box) {
    if (box.isEmpty()) return;
    this.stopView();
    const c = box.getCenter(new THREE.Vector3());
    const r = Math.max(2, box.getSize(new THREE.Vector3()).length() / 2);
    if (this.view !== 'persp') {
      const off = this.ortho.position.clone().sub(this.controls.target);
      this.controls.target.copy(c);
      this.ortho.position.copy(c).add(off);
      this.ortho.zoom = 1;
      this.ortho.userData.halfH = r * 1.05 / Math.min(1, this.persp.aspect);
      this.resize();
      return;
    }
    const dir = this.camera.position.clone().sub(this.controls.target);
    if (dir.lengthSq() < 1e-6) dir.set(0, 1, 1);
    dir.normalize();
    if (dir.y < 0.35) { dir.y = 0.35; dir.normalize(); }
    this.controls.target.copy(c);
    const vh = THREE.MathUtils.degToRad(this.camera.fov / 2);
    const hh = Math.atan(Math.tan(vh) * this.camera.aspect);     // narrow windows: the horizontal angle is the smaller one
    this.camera.position.copy(c).addScaledVector(dir, r / Math.sin(Math.min(vh, hh)) * 0.6);     // the track fills the view, as in v1
    this.camera.near = Math.max(0.05, r / 5000);
    this.camera.updateProjectionMatrix();
  }

  // ---------------------------------------------------------------- moving around (mouse lock, look, orbit, slide, fly)
  _lookInput(dom) {
    let st = null, lockT = 0;
    const lock = () => {
      if (document.pointerLockElement === dom || !dom.requestPointerLock) return;
      try {
        const r = dom.requestPointerLock({ unadjustedMovement: true });       // raw mouse (no Windows acceleration) when allowed
        if (r && r.catch) r.catch(() => { try { const r2 = dom.requestPointerLock(); if (r2 && r2.catch) r2.catch(() => {}); } catch (err) { /* no lock */ } });
      } catch (err) { try { dom.requestPointerLock(); } catch (err2) { /* no lock */ } }
    };
    const unlock = () => { try { if (document.pointerLockElement === dom) document.exitPointerLock(); } catch (err) { /* nothing locked */ } };
    const end = () => { this.flying = false; unlock(); };
    const start = () => {
      st.moved = true; this._looked = true;
      this.flying = st.mode === 'look';
      lock();                                   // the pointer is hidden and stays put while turning / sliding the view
    };
    document.addEventListener('pointerlockchange', () => {      // lock ended some other way (Esc, window switch): end the drag too
      lockT = performance.now();
      if (document.pointerLockElement !== dom && st && st.moved) { st = null; this.flying = false; }
    });
    addEventListener('blur', () => { if (st) { st = null; end(); } });
    dom.addEventListener('pointerdown', (e) => {
      if (e.button > 2 || st) return;
      if (e.button === 0 && (this._tdrag || this.gizmo.axis || this.gizmo.dragging || this.grab || (this.brush && this.editMode === 'track'))) return;
      let mode = e.button === 1 || e.shiftKey ? 'pan' : e.altKey ? 'orbit' : 'look';
      if (this.camera.isOrthographicCamera) mode = 'pan';       // top / front / side views stay on their axis
      st = { b: e.button, mode, moved: false, travel: 0 };
      if (e.button !== 0) start();               // right / middle: straight away; left: once it moves (a click still selects)
    });
    addEventListener('pointermove', (e) => {
      if (!st) return;
      if (st.b === 0 && !st.moved && (this._tdrag || this.gizmo.dragging || this.grab)) { st = null; return; }
      const dx = e.movementX || 0, dy = e.movementY || 0;
      if (!st.moved) {
        st.travel += Math.abs(dx) + Math.abs(dy);
        if (st.travel <= 4) return;
        start();
      }
      if (performance.now() - lockT < 60 && Math.abs(dx) + Math.abs(dy) > 120) return;      // lock-start spike some browsers send
      if (Math.abs(dx) > 400 || Math.abs(dy) > 400) return;
      this._viewInput(st.mode, dx, dy);
    });
    addEventListener('pointerup', (e) => {
      if (!st || e.button !== st.b) return;
      if (st.moved) end();
      st = null;
    });
    // Qt / Chrome send the button-up of a locked pointer as mouseup only on some builds: catch that too
    addEventListener('mouseup', (e) => { if (st && e.button === st.b) { if (st.moved) end(); st = null; } });
  }

  _viewInput(mode, dx, dy) {
    const p = this.pend;
    if (p.mode && p.mode !== mode && mode !== 'pan') this._applyTurn(1);
    if (mode === 'pan') { p.px += dx; p.py += dy; return; }
    p.mode = mode;
    const K = 0.0045 * this.lookSens;
    p.yaw -= dx * K;                            // mouse right = turn right (look) / swing the camera left round the point (orbit)
    p.pitch -= dy * K;                          // mouse up = look up (look) / the camera goes up (orbit)
  }

  stopView() { const p = this.pend; p.yaw = p.pitch = p.px = p.py = 0; p.mode = null; this.vel.set(0, 0, 0); }

  // turn by a share `a` of the pending mouse input: look = round the eye, orbit = round the target
  _applyTurn(a) {
    const p = this.pend, c = this.camera, t = this.controls.target;
    if (!p.mode || c.isOrthographicCamera) { p.yaw = p.pitch = 0; p.mode = null; return; }
    const dyaw = p.yaw * a, dpitch = p.pitch * a;
    p.yaw -= dyaw; p.pitch -= dpitch;
    const look = p.mode === 'look';
    const v = look ? t.clone().sub(c.position) : c.position.clone().sub(t);
    const len = v.length();
    if (len > 1e-6) {
      const yaw = Math.atan2(v.x, v.z) + dyaw;
      let el = Math.asin(THREE.MathUtils.clamp(v.y / len, -1, 1));
      el = look ? THREE.MathUtils.clamp(el + dpitch, -1.45, 1.45)
                : Math.max(Math.min(-0.35, el), Math.min(1.55, el + dpitch));   // orbit: a little under the horizon, never upside down
      v.set(Math.cos(el) * Math.sin(yaw), Math.sin(el), Math.cos(el) * Math.cos(yaw)).multiplyScalar(len);
      if (look) t.copy(c.position).add(v); else c.position.copy(t).add(v);
      c.lookAt(t);
    }
    if (Math.abs(p.yaw) + Math.abs(p.pitch) < 1e-5) { p.yaw = p.pitch = 0; p.mode = null; }
  }

  _applySlide(a) {
    const p = this.pend, c = this.camera, t = this.controls.target;
    const dx = p.px * a, dy = p.py * a;
    p.px -= dx; p.py -= dy;
    if (Math.abs(p.px) + Math.abs(p.py) < 0.05) p.px = p.py = 0;
    const h = this.el.clientHeight || 1;
    const k = c.isOrthographicCamera ? (c.top - c.bottom) / c.zoom / h
                                     : c.position.distanceTo(t) * Math.tan(THREE.MathUtils.degToRad(c.fov / 2)) * 2 / h;
    c.updateMatrixWorld();
    const right = new THREE.Vector3().setFromMatrixColumn(c.matrixWorld, 0), up = new THREE.Vector3().setFromMatrixColumn(c.matrixWorld, 1);
    const mv = right.multiplyScalar(-dx * k).addScaledVector(up, dy * k);
    c.position.add(mv); t.add(mv);
  }

  _tickView(dt) {
    const a = 1 - Math.exp(-Math.max(dt, 0) / 0.07);           // mouse input eased in over ~70 ms
    if (this.pend.mode) this._applyTurn(a);
    if (this.pend.px || this.pend.py) this._applySlide(a);
    // W A S D Q E fly while looking (W / E / R / Q are the gizmo keys otherwise); arrows / PgUp PgDn any time; eased start / stop
    const k = this.keys, c = this.camera, t = this.controls.target;
    const want = new THREE.Vector3();
    if (k.size && !this.gizmo.dragging) {
      const dist = c.position.distanceTo(t);
      const sp = Math.max(5, dist) * (k.has('ShiftLeft') || k.has('ShiftRight') ? 3 : 1);
      const fwd = new THREE.Vector3(); c.getWorldDirection(fwd);
      const right = new THREE.Vector3().crossVectors(fwd, c.up).normalize();
      const f = this.flying;
      if (k.has('ArrowUp') || (f && k.has('KeyW'))) want.add(fwd);
      if (k.has('ArrowDown') || (f && k.has('KeyS'))) want.sub(fwd);
      if (k.has('ArrowRight') || (f && k.has('KeyD'))) want.add(right);
      if (k.has('ArrowLeft') || (f && k.has('KeyA'))) want.sub(right);
      if (k.has('PageUp') || (f && k.has('KeyE'))) want.y += 1;
      if (k.has('PageDown') || (f && k.has('KeyQ'))) want.y -= 1;
      if (want.lengthSq()) want.normalize().multiplyScalar(sp);
    }
    const b = 1 - Math.exp(-Math.max(dt, 0) / 0.12);
    this.vel.lerp(want, b);
    if (this.vel.lengthSq() < 0.0025 && !want.lengthSq()) { this.vel.set(0, 0, 0); return; }
    const mv = this.vel.clone().multiplyScalar(dt);
    c.position.add(mv); t.add(mv);
  }

  // ---------------------------------------------------------------- picking + selection
  _pointer(dom) {
    let down = null;
    dom.addEventListener('pointerdown', (e) => {
      down = { x: e.clientX, y: e.clientY, b: e.button }; dom.focus();
      if (this.srcWorld) return;                          // compare view: look only
      if (this.editMode === 'track' && e.button === 0) {
        this._setRay(e);
        const h = this.te.pick(this.ray);
        if (h) {
          const p = this.te.list(h.kind)[h.i];
          const g = this.groundAt(e, p[1]);
          if (e.shiftKey && h.kind === 'line' && this.te.sel && this.te.sel.kind === 'line' && this.te.sel.i !== h.i) {
            this.te.setRange(this.te.sel.i, h.i); this.cb.trackSelect(this.te.sel);
            down.handle = true;
            return;
          }
          this.te.select(h); this.cb.trackSelect(h);
          if (g && !e.shiftKey) { this.te.startDrag(h, g); this._tdrag = { y: p[1], moved: false }; this.controls.enabled = false; dom.setPointerCapture(e.pointerId); }
          down.handle = true;
        }
      }
    });
    dom.addEventListener('pointermove', (e) => {
      if (!this._tdrag) return;
      if (!this._tdrag.moved && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 4) return;
      this._tdrag.moved = true;
      this.te.moveDrag(this.groundAt(e, this._tdrag.y));
    });
    dom.addEventListener('pointermove', (e) => {
      if (!this.brush || this.editMode !== 'track' || this._tdrag) return;
      const now = performance.now();
      if (now - (this._ringT || 0) < 60) return;
      this._ringT = now;
      const g = this.groundAt(e, this.controls.target.y);
      if (!g) return;
      this.ring.position.set(g[0], g[1] + 0.3, g[2]);
      this.ring.scale.setScalar(this.brush.radius);
      this.ring.visible = true;
    });
    dom.addEventListener('contextmenu', (e) => e.preventDefault());
    dom.addEventListener('pointerup', (e) => {
      if (this._tdrag) {
        const moved = this._tdrag.moved; this._tdrag = null; this.controls.enabled = true;
        const ch = this.te.endDrag();
        if (moved && ch) this.cb.trackEdit(ch);
        return;
      }
      if (down && down.handle) return;
      if (this._looked) { this._looked = false; return; }
      if (this.srcWorld) return;
      if (this.editMode === 'track') {
        if (down && down.b === 0 && Math.hypot(e.clientX - down.x, e.clientY - down.y) <= 4) {
          if (this.brush) { const g = this.groundAt(e, this.controls.target.y); if (g && this.cb.brushClick) this.cb.brushClick(g); return; }
          this.te.select(null); this.cb.trackSelect(null);
        }
        return;
      }
      if (this.editMode === 'mesh') {
        if (down && down.b === 0 && Math.hypot(e.clientX - down.x, e.clientY - down.y) <= 4) { this._setRay(e); this.me.click(this.ray, e.shiftKey || e.ctrlKey); }
        return;
      }
      if (!down || down.b !== 0 || this.gizmo.dragging) return;
      if (Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) return;
      if (this._gizmoHit) { this._gizmoHit = false; return; }
      const id = this.pick(e);
      this.cb.select(id ? [id] : [], e.shiftKey || e.ctrlKey);
    });
    // 2026-12-21 (user: every infield item, pole, wall... movable): double-click an item = it becomes its own object (AC merges
    // many items into one mesh); F still frames the selection
    dom.addEventListener('dblclick', (e) => {
      if (this.editMode !== 'objects' || this.srcWorld || !this.cb.pickItem) return this.frameSelection();
      const hit = this.pickHit(e);
      if (hit) this.cb.pickItem(hit.id, hit.face); else this.frameSelection();
    });
  }

  pickHit(e) {
    const rc = this.renderer.domElement.getBoundingClientRect();
    const v = new THREE.Vector2(((e.clientX - rc.left) / rc.width) * 2 - 1, -((e.clientY - rc.top) / rc.height) * 2 + 1);
    this.ray.setFromCamera(v, this.camera);
    const list = [];
    this.world.traverseVisible((o) => { if (o.isMesh && o.geometry !== EMPTY) list.push(o); });
    for (const hit of this.ray.intersectObjects(list, false)) {
      const id = hit.object.userData.id;
      if (this._locked(id)) continue;
      return { id, face: hit.faceIndex };
    }
    return null;
  }

  pick(e) {
    const rc = this.renderer.domElement.getBoundingClientRect();
    const v = new THREE.Vector2(((e.clientX - rc.left) / rc.width) * 2 - 1, -((e.clientY - rc.top) / rc.height) * 2 + 1);
    this.ray.setFromCamera(v, this.camera);
    const list = [];
    this.world.traverseVisible((o) => { if (o.isMesh && o.geometry !== EMPTY) list.push(o); });
    for (const hit of this.ray.intersectObjects(list, false)) {
      const id = hit.object.userData.id;
      if (this._locked(id)) continue;
      if (e.altKey) return id;
      return this._pickTarget(id);
    }
    return null;
  }

  _locked(id) {
    for (let n = this.doc.nodes[id]; n; n = n.parent ? this.doc.nodes[n.parent] : null) if (n.locked) return true;
    return false;
  }

  // a click on a part of an NR2003 placement selects the placement (the thing people move)
  _pickTarget(id) {
    let best = id;
    for (let n = this.doc.nodes[id]; n; n = n.parent ? this.doc.nodes[n.parent] : null) if (n.kind === 'placement') best = n.id;
    return best;
  }

  setSelection(ids) {
    this.sel = ids.filter((id) => this.objs.has(id));
    for (const h of this.helpers.values()) { h.removeFromParent(); h.dispose(); }
    this.helpers.clear();
    for (const id of this.sel) {
      const h = new THREE.BoxHelper(this.objs.get(id), SEL_COLOR);
      h.material.depthTest = false; h.renderOrder = 20;
      this.scene.add(h);
      this.helpers.set(id, h);
    }
    this._attachGizmo();
  }

  _updateHelpers() { for (const [id, h] of this.helpers) { const o = this.objs.get(id); if (o) h.setFromObject(o); } }

  _attachGizmo() {
    if (this.gizmo.dragging) return;
    const ids = this._movable();
    if (ids.length === 1) this.gizmo.attach(this.objs.get(ids[0]));
    else if (ids.length > 1) {
      const box = this._boundsOf(ids.map((i) => this.objs.get(i)));
      if (box.isEmpty()) for (const i of ids) box.expandByPoint(this.objs.get(i).getWorldPosition(new THREE.Vector3()));
      this.pivot.position.copy(box.getCenter(new THREE.Vector3()));
      this.pivot.quaternion.identity(); this.pivot.scale.set(1, 1, 1);
      this.pivot.updateMatrixWorld();
      this.gizmo.attach(this.pivot);
    } else this.gizmo.detach();
  }

  // selected, not locked, not deleted, and not inside another selected node (that one carries it)
  _movable() {
    const s = new Set(this.sel);
    return this.sel.filter((id) => {
      const n = this.doc.nodes[id];
      if (!n || n.deleted || this._locked(id)) return false;
      for (let p = n.parent; p; p = this.doc.nodes[p]?.parent) if (s.has(p)) return false;
      return true;
    });
  }

  _movePivotGroup() {
    if (this.gizmo.object !== this.pivot || !this._group) return;
    this.pivot.updateMatrixWorld();
    const delta = this.pivot.matrixWorld.clone().multiply(this._group.pivotInv);
    for (const g of this._group.items) {
      const W = delta.clone().multiply(g.start);
      g.o.parent.updateWorldMatrix(true, false);
      const L = g.o.parent.matrixWorld.clone().invert().multiply(W);
      L.decompose(g.o.position, g.o.quaternion, g.o.scale);
    }
  }

  setMode(m) { this.gizmo.setMode(m); }
  toggleSpace() { this.gizmo.setSpace(this.gizmo.space === 'local' ? 'world' : 'local'); return this.gizmo.space; }

  _gizmoDrag(on) {
    this.controls.enabled = !on;
    const o = this.gizmo.object;
    if (!o) return;
    if (o === this.pivot) return this._groupDrag(on);
    const id = o.userData.id;
    if (on) {
      this._gizmoHit = true;
      const n = this.doc.nodes[id];
      this._before = { t: n.t, r: n.r, s: n.s };
      return;
    }
    const r6 = (a) => a.map((x) => Math.round(x * 1e6) / 1e6);
    const now = { t: r6(o.position.toArray()), r: r6(o.quaternion.toArray()), s: r6(o.scale.toArray()) };
    const ch = [];
    for (const k of ['t', 'r', 's']) {
      if (JSON.stringify(now[k]) !== JSON.stringify(this._before[k])) ch.push({ doc: 'scene', path: ['nodes', id, k], old: this._before[k], new: now[k] });
    }
    const label = { translate: 'Move', rotate: 'Rotate', scale: 'Scale' }[this.gizmo.mode] + ' ' + (this.doc.nodes[id].name || 'object');
    if (ch.length) this.cb.edit(label, ch);
  }

  _groupDrag(on) {
    const r6 = (a) => a.map((x) => Math.round(x * 1e6) / 1e6);
    if (on) {
      this._gizmoHit = true;
      this.pivot.updateMatrixWorld();
      this._group = { pivotInv: this.pivot.matrixWorld.clone().invert(), items: this._movable().map((id) => {
        const o = this.objs.get(id); o.updateWorldMatrix(true, false);
        const n = this.doc.nodes[id];
        return { id, o, start: o.matrixWorld.clone(), before: { t: n.t, r: n.r, s: n.s } };
      }) };
      return;
    }
    const g = this._group; this._group = null;
    if (!g) return;
    const ch = [];
    for (const it of g.items) {
      const now = { t: r6(it.o.position.toArray()), r: r6(it.o.quaternion.toArray()), s: r6(it.o.scale.toArray()) };
      for (const k of ['t', 'r', 's']) {
        if (JSON.stringify(now[k]) !== JSON.stringify(it.before[k])) ch.push({ doc: 'scene', path: ['nodes', it.id, k], old: it.before[k], new: now[k] });
      }
    }
    const label = { translate: 'Move', rotate: 'Rotate', scale: 'Scale' }[this.gizmo.mode] + ` ${g.items.length} objects`;
    if (ch.length) this.cb.edit(label, ch);
  }

  // ---------------------------------------------------------------- Blender-style axis lines + G grab (2026-12-17, user: "for moving
  // objects make it have those lines you see in things like Blender so moving things up, down, left or right is easier")
  //   - three coloured lines through the selected object (X red = left / right, Y green = up / down, Z blue = forward / back), in
  //     the gizmo's space (Q = local / world); dragging one gizmo arrow (or a G-grab locked to an axis) shows only that axis, bright,
  //     reaching the horizon
  //   - G = grab: the object follows the mouse; X / Y / Z lock it to that axis (again = free); type a distance in metres
  //     (- for the other way); Enter / left click = done (one undo step), Esc / right click = put it back
  _makeAxes() {
    const L = 1;                 // unit lines, scaled each frame to the view distance (20 km lines were dropped by the renderer)
    this.axes = new THREE.Group();
    this.axes.renderOrder = 19;
    this.axisLines = {};
    for (const [ax, col, dir] of [['X', 0xff3653, [1, 0, 0]], ['Y', 0x8adb00, [0, 1, 0]], ['Z', 0x2c8fff, [0, 0, 1]]]) {
      // many short segments: with the logarithmic depth buffer a segment with one end behind the camera is lost, so a single
      // long line vanished whenever it pointed past the camera; now only the piece behind it goes
      const N = 400, pts = [];
      for (let k = 0; k < N; k++) {
        const a = -L + 2 * L * k / N, b = -L + 2 * L * (k + 1) / N;
        pts.push(a * dir[0], a * dir[1], a * dir[2], b * dir[0], b * dir[1], b * dir[2]);
      }
      const g = new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
      const m = new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.35, depthTest: false, depthWrite: false, fog: false });
      const line = new THREE.LineSegments(g, m);
      line.renderOrder = 19; line.frustumCulled = false;
      this.axes.add(line);
      this.axisLines[ax] = line;
    }
    this.axes.visible = false;
    this.scene.add(this.axes);
    this.hud = document.createElement('div');
    this.hud.className = 'vp-hud hidden';
    this.el.appendChild(this.hud);
    addEventListener('keydown', (e) => this._grabKey(e), true);
    const dom = this.renderer.domElement;
    dom.addEventListener('pointermove', (e) => { this._lastPtr = e; if (this.grab) this._grabMove(e); });
    dom.addEventListener('pointerdown', (e) => {
      if (!this.grab) return;
      e.stopImmediatePropagation(); e.preventDefault();
      this._gizmoHit = true;                       // the pointerup of this click must not select anything
      if (e.button === 0) this._grabEnd(true); else { this._grabJustEnded = true; this._grabEnd(false); }
    }, true);
    dom.addEventListener('contextmenu', (e) => { if (this._grabJustEnded) { e.preventDefault(); this._grabJustEnded = false; } });
  }

  _axisFrame() {
    const o = this.gizmo.object;
    if (!o) return null;
    o.updateWorldMatrix(true, false);
    const pos = o.getWorldPosition(new THREE.Vector3());
    const q = this.gizmo.space === 'local' && o !== this.pivot ? o.getWorldQuaternion(new THREE.Quaternion()) : new THREE.Quaternion();
    return { pos, q };
  }

  _tickAxes() {
    const show = this.editMode === 'objects' && this.gizmo.object && !this.srcWorld;
    this.axes.visible = !!show;
    if (!show) return;
    const f = this.grab ? this.grab.frame : this._axisFrame();
    if (!f) { this.axes.visible = false; return; }
    this.axes.position.copy(this.grab ? this.grab.obj.getWorldPosition(new THREE.Vector3()) : f.pos);
    this.axes.quaternion.copy(f.q);
    this.axes.scale.setScalar(Math.min(this.camera.far * 0.4, Math.max(200, this.camera.position.distanceTo(this.axes.position) * 4)));
    const active = this.grab ? (this.grab.axis || '') : (this.gizmo.dragging && this.gizmo.mode === 'translate' ? (this.gizmo.axis || '') : '');
    const moving = this.grab || (this.gizmo.dragging && this.gizmo.mode === 'translate');
    for (const [ax, line] of Object.entries(this.axisLines)) {
      const on = active.includes(ax);
      line.visible = !moving || !active || on;
      line.material.opacity = on ? 1.0 : (moving ? 0.6 : 0.55);
    }
  }

  grabStart() {
    if (this.grab || this.editMode !== 'objects' || !this.gizmo.object || this.gizmo.dragging) return false;
    const obj = this.gizmo.object;
    const frame = this._axisFrame();
    const single = obj !== this.pivot;
    if (single) { const n = this.doc.nodes[obj.userData.id]; this._before = { t: n.t, r: n.r, s: n.s }; }
    else this._groupDrag(true);
    this._gizmoHit = false;
    this.controls.enabled = false;
    const start = obj.getWorldPosition(new THREE.Vector3());
    this.grab = { obj, single, frame, start, axis: null, typed: '', mode0: this.gizmo.mode, origin: null };
    this.gizmo.setMode('translate');
    this.gizmo.enabled = false;
    if (this._lastPtr) this.grab.origin = this._grabPoint(this._lastPtr);
    this._grabHud();
    return true;
  }

  _axisDir(ax) {
    const v = new THREE.Vector3(ax === 'X' ? 1 : 0, ax === 'Y' ? 1 : 0, ax === 'Z' ? 1 : 0);
    return v.applyQuaternion(this.grab.frame.q).normalize();
  }

  // the point under the mouse on the move surface: along the locked axis (closest point of the mouse ray to the axis line) or
  // on the plane through the start facing the camera
  _grabPoint(e) {
    const g = this.grab;
    this._setRay(e);
    const ro = this.ray.ray.origin, rd = this.ray.ray.direction;
    if (g.axis) {
      const a = this._axisDir(g.axis), p0 = g.start;
      const w0 = new THREE.Vector3().subVectors(p0, ro);
      const b = a.dot(rd), d = a.dot(w0), e2 = rd.dot(w0), den = 1 - b * b;
      if (Math.abs(den) < 1e-6) return null;
      const t = (b * e2 - d) / den;                 // along the axis from p0
      return p0.clone().addScaledVector(a, t);
    }
    const n = new THREE.Vector3(); this.camera.getWorldDirection(n);
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(n, g.start);
    return this.ray.ray.intersectPlane(plane, new THREE.Vector3());
  }

  _grabMove(e) {
    const g = this.grab;
    if (g.typed) return;
    const p = this._grabPoint(e);
    if (!p) return;
    if (!g.origin) { g.origin = p; return; }
    let d = p.clone().sub(g.origin);
    if (g.axis) { const a = this._axisDir(g.axis); d = a.multiplyScalar(d.dot(a)); }
    if (this.gizmo.translationSnap) {
      if (g.axis) { const a = this._axisDir(g.axis); const k = Math.round(d.dot(a) / this.gizmo.translationSnap) * this.gizmo.translationSnap; d = a.multiplyScalar(k); }
      else d.set(Math.round(d.x), Math.round(d.y), Math.round(d.z));
    }
    this._grabSet(d);
  }

  _grabSet(dWorld) {
    const g = this.grab;
    g.delta = dWorld.clone();
    const target = g.start.clone().add(dWorld);
    const o = g.obj;
    if (o.parent) { o.parent.updateWorldMatrix(true, false); o.position.copy(o.parent.worldToLocal(target.clone())); }
    else o.position.copy(target);
    o.updateMatrixWorld();
    if (!g.single) this._movePivotGroup();
    this._updateHelpers();
    this._grabHud();
  }

  _grabHud() {
    const g = this.grab;
    if (!g) { this.hud.classList.add('hidden'); return; }
    const d = g.delta || new THREE.Vector3();
    const name = { X: 'X (red, left / right)', Y: 'Y (green, up / down)', Z: 'Z (blue, forward / back)' }[g.axis] || 'free (facing you)';
    const along = g.axis ? d.dot(this._axisDir(g.axis)) : d.length();
    this.hud.innerHTML = `<b>Move</b> ${name}: ${g.typed ? `<u>${g.typed}</u>` : along.toFixed(2)} m` +
      `<span>X / Y / Z lock an axis · type metres · Enter or click = done · Esc or right click = cancel</span>`;
    this.hud.classList.remove('hidden');
  }

  _grabKey(e) {
    if (!this.grab) {
      if (e.key.toLowerCase() === 'g' && !e.ctrlKey && !e.altKey && !e.metaKey && !this.flying &&
          !(e.target instanceof Element && e.target.closest('input,select,textarea')) && this.editMode === 'objects' &&
          this.el.offsetParent !== null && this.gizmo.object) {
        if (this.grabStart()) { e.preventDefault(); e.stopImmediatePropagation(); }
      }
      return;
    }
    const g = this.grab, k = e.key;
    e.preventDefault(); e.stopImmediatePropagation();
    if (k === 'Escape') return this._grabEnd(false);
    if (k === 'Enter' || k === ' ') return this._grabEnd(true);
    const up = k.toUpperCase();
    if (up === 'X' || up === 'Y' || up === 'Z') {
      g.axis = g.axis === up ? null : up;
      g.origin = this._lastPtr ? this._grabPoint(this._lastPtr) : null;
      if (g.typed) this._grabTyped(); else this._grabSet(new THREE.Vector3());
      return;
    }
    if (/^[0-9.]$/.test(k) || (k === '-' && !g.typed) || k === 'Backspace') {
      g.typed = k === 'Backspace' ? g.typed.slice(0, -1) : g.typed + k;
      this._grabTyped();
    }
  }

  _grabTyped() {
    const g = this.grab;
    const v = parseFloat(g.typed);
    if (!isFinite(v)) { this._grabSet(new THREE.Vector3()); return; }
    if (!g.axis) g.axis = 'X';                 // a typed distance needs an axis: X until you press Y / Z
    this._grabSet(this._axisDir(g.axis).multiplyScalar(v));
  }

  _grabEnd(keep) {
    const g = this.grab;
    if (!g) return;
    if (!keep) this._grabSet(new THREE.Vector3());
    this.grab = null;
    this.gizmo.enabled = true;
    const mode0 = g.mode0;
    this.controls.enabled = true;
    this._grabHud();
    if (g.single) {
      const id = g.obj.userData.id;
      if (keep) this._commitSingle(id, 'Move');
    } else {
      if (keep) this._groupDrag(false); else this._group = null;
    }
    this.gizmo.setMode(mode0);
    this._attachGizmo();
  }

  _commitSingle(id, verb) {
    const o = this.objs.get(id);
    if (!o || !this._before) return;
    const r6 = (a) => a.map((x) => Math.round(x * 1e6) / 1e6);
    const now = { t: r6(o.position.toArray()), r: r6(o.quaternion.toArray()), s: r6(o.scale.toArray()) };
    const ch = [];
    for (const k of ['t', 'r', 's']) {
      if (JSON.stringify(now[k]) !== JSON.stringify(this._before[k])) ch.push({ doc: 'scene', path: ['nodes', id, k], old: this._before[k], new: now[k] });
    }
    if (ch.length) this.cb.edit(verb + ' ' + (this.doc.nodes[id].name || 'object'), ch);
  }

  // ---------------------------------------------------------------- Sky and time preview (steps.js tabSky): sky colour, sun disc
  // and sunlight for the race clock. o = null -> the editor's plain light again. o.dir = unit vector to the sun (view coords),
  // o.el = its elevation (deg).
  setSky(o) {
    if (!this._sky0) this._sky0 = { bg: this.scene.background.clone(), hemi: this.hemi.intensity, sun: this.sunLight.intensity, pos: this.sunLight.position.clone(), col: this.sunLight.color.clone() };
    const k = this._sky0;
    if (!o) {
      this.scene.background.copy(k.bg); this.hemi.intensity = k.hemi; this.sunLight.intensity = k.sun;
      this.sunLight.position.copy(k.pos); this.sunLight.color.copy(k.col);
      this.shared.uSunDir.value.set(0.35, 0.85, 0.4); this.shared.uSunCol.value.set(1, 1, 1); this.shared.uAmb.value = 2.0;
      this.shared.uFogCol.value.set(0.74, 0.8, 0.87);
      if (this.sunDisc) this.sunDisc.visible = false;
      return;
    }
    const el = o.el;
    const day = new THREE.Color(0.55, 0.64, 0.74), dusk = new THREE.Color(0.86, 0.55, 0.36), night = new THREE.Color(0.04, 0.05, 0.10);
    const t = THREE.MathUtils.clamp;
    const bg = el > 8 ? day.clone() : el > -2 ? dusk.clone().lerp(day, t((el + 2) / 10, 0, 1)) : night.clone().lerp(dusk, t((el + 8) / 6, 0, 1));
    this.scene.background.copy(bg);
    const lit = t((el + 2) / 12, 0, 1);
    this.sunLight.intensity = 1.8 * lit;
    this.sunLight.color.setRGB(1, 0.75 + 0.25 * t(el / 20, 0, 1), 0.55 + 0.45 * t(el / 25, 0, 1));
    this.hemi.intensity = 0.25 + 1.35 * t((el + 6) / 20, 0, 1);
    const d = new THREE.Vector3(...o.dir).normalize();
    this.sunLight.position.copy(d);
    this.shared.uSunDir.value.copy(d);
    this.shared.uSunCol.value.set(this.sunLight.color.r * lit, this.sunLight.color.g * lit, this.sunLight.color.b * lit);
    this.shared.uAmb.value = 0.4 + 1.6 * t((el + 6) / 20, 0, 1);
    this.shared.uFogCol.value.set(bg.r, bg.g, bg.b);
    if (!this.sunDisc) {
      this.sunDisc = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 12), new THREE.MeshBasicMaterial({ color: 0xfff3c4, fog: false, depthWrite: false }));
      this.sunDisc.renderOrder = -1; this.sunDisc.frustumCulled = false;
      this.scene.add(this.sunDisc);
    }
    this.sunDisc.material.color.setRGB(1, 0.6 + 0.35 * t(el / 15, 0, 1), 0.35 + 0.5 * t(el / 20, 0, 1));
    this.sunDisc.visible = el > -3;
    this._sunDir = d;
  }

  _tickSun() {
    if (!this.sunDisc || !this.sunDisc.visible || !this._sunDir) return;
    const far = Math.min(this.camera.far * 0.8, 20000);
    this.sunDisc.position.copy(this.camera.position).addScaledVector(this._sunDir, far);
    this.sunDisc.scale.setScalar(far * 0.02);
  }

  thumbnail() {
    const c = this.renderer.domElement;
    const t = document.createElement('canvas');
    t.width = 320; t.height = 200;
    const k = Math.max(320 / c.width, 200 / c.height);
    const w = c.width * k, h = c.height * k;
    t.getContext('2d').drawImage(c, (320 - w) / 2, (200 - h) / 2, w, h);
    return t.toDataURL('image/png');
  }
}
