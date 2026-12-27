// The track's own look in the 3D view: the first Track Studio's shader as a three.js material, so a
// track shows exactly as it did in v1 and as in its source game:
//  - Assetto Corsa layered materials (ksMultilayer*): colour = base x (mask.r x detailR + ... + mask.a x detailA) x magicMult;
//    base and mask on the mesh UVs, each detail tiled over the ground (world x / z in metres x multR..A); a layer whose
//    multiplier is 0 is one colour (its corner texels). The mask's alpha comes as its own grey image (?ch=a), like v1.
//  - ksGrass ground sheets (tags.sheet, set by the importer): colour = base x variation (tiled over the ground) x gain
//  - other materials: the diffuse texture; opaque ones get the texture without alpha (?ch=rgb): AC keeps data there
//    (MultiMap blend factors, unused 0 alpha) that must not darken the colour
//  - cut-outs use the material's ksAlphaRef as AC does (v1: always 0.5)
//  - v1's light: hemisphere 0.38 + sun 0.72 from (0.35, 0.85, 0.4); cut-outs at least half lit; fog from 1.5 km
// Textures are used as stored (no colour-space conversion, as v1 and the games draw them).
import * as THREE from 'three';

const VS = `
#include <common>
#include <logdepthbuf_pars_vertex>
varying vec3 vN; varying vec2 vUV; varying vec3 vW;
void main() {
  vec4 w = modelMatrix * vec4(position, 1.0);
  vW = w.xyz; vN = mat3(modelMatrix) * normal; vUV = uv;
  gl_Position = projectionMatrix * viewMatrix * w;
  #include <logdepthbuf_vertex>
}`;

const FS = `
#include <common>
#include <logdepthbuf_pars_fragment>
varying vec3 vN; varying vec2 vUV; varying vec3 vW;
uniform sampler2D uTex; uniform float uHasTex; uniform float uAlpha; uniform float uFog; uniform float uRef;
uniform float uML; uniform sampler2D uMask; uniform sampler2D uMaskA;
uniform sampler2D uDet0; uniform sampler2D uDet1; uniform sampler2D uDet2; uniform sampler2D uDet3;
uniform vec4 uMult; uniform float uMagic; uniform float uKA; uniform float uKD; uniform float uKE;
uniform vec3 uSunDir; uniform vec3 uSunCol; uniform float uAmb; uniform vec3 uFogCol;
vec3 corner(sampler2D t) {
  return 0.25 * (texture2D(t, vec2(0.0005)).rgb + texture2D(t, vec2(0.9995, 0.0005)).rgb
               + texture2D(t, vec2(0.0005, 0.9995)).rgb + texture2D(t, vec2(0.9995)).rgb);
}
void main() {
  #include <logdepthbuf_fragment>
  vec4 c = uHasTex > 0.5 ? texture2D(uTex, vUV) : vec4(0.62, 0.62, 0.6, 1.0);
  if (uML > 0.5) {
    vec4 m = vec4(texture2D(uMask, vUV).rgb, texture2D(uMaskA, vUV).r);
    vec2 g = vW.xz;
    vec3 d0 = uMult.x > 0.0 ? texture2D(uDet0, g * uMult.x).rgb : corner(uDet0);
    vec3 d1 = uMult.y > 0.0 ? texture2D(uDet1, g * uMult.y).rgb : corner(uDet1);
    vec3 d2 = uMult.z > 0.0 ? texture2D(uDet2, g * uMult.z).rgb : corner(uDet2);
    vec3 d3 = uMult.w > 0.0 ? texture2D(uDet3, g * uMult.w).rgb : corner(uDet3);
    vec3 l = m.r * d0 + m.g * d1 + m.b * d2 + m.a * d3;
    c = vec4(clamp(c.rgb * l * uMagic, 0.0, 1.0), 1.0);
  }
  if (uAlpha > 0.5 && uAlpha < 1.5 && c.a < uRef) discard;
  if (uAlpha < 0.5) c.a = 1.0;
  vec3 n = normalize(vN); if (!gl_FrontFacing) n = -n;
  vec3 L = normalize(uSunDir);
  float d = max(dot(n, L), 0.0);
  if (uAlpha > 0.5 && uAlpha < 1.5) d = max(d, 0.5);
  float hemi = 0.75 + 0.25 * n.y;
  // AC's own lighting (gamma space): texture x (ksAmbient x ambient + ksDiffuse x sun x N.L) + ksEmissive. AC tracks pair dark
  // textures with strong ksAmbient / ksDiffuse (Sebring's campers: 33/255 with 0.7), so the material values matter as much as the
  // texture; daylight ambient ~2.0, sun ~2.7 put a white camper top at ~white, as in AC's own screenshots.
  vec3 light = uKA * uAmb * hemi * vec3(1.0) + uKD * 2.7 * d * uSunCol;
  vec3 col = min(c.rgb * light + c.rgb * uKE, vec3(1.0));
  float dist = length(vW - cameraPosition);
  col = mix(col, uFogCol, clamp((dist - uFog) / (uFog * 3.0), 0.0, 0.6));
  gl_FragColor = vec4(col, c.a);
}`;

const solid = (v) => { const t = new THREE.DataTexture(new Uint8Array([v, v, v, 255]), 1, 1); t.needsUpdate = true; return t; };
const WHITE = solid(255), BLACK = solid(0);
let RED = null;
const solidRed = () => { if (!RED) { RED = new THREE.DataTexture(new Uint8Array([255, 0, 0, 255]), 1, 1); RED.needsUpdate = true; } return RED; };

export function isLayered(d) {
  const t = d.tex || {};
  return /^ksMultilayer/.test(d.shader || '') && !!(t.txDiffuse || t.diffuse) && !!(t.txMask || t.mask);
}

const SHEET_DARK = 0.5;          // as aclayers.py: a sheet keeps at least this share of its picture's brightness (measured there)
export const isSheet = (d) => !!(d.tags && d.tags.sheet && d.tex && d.tex.txVariation && /^ksGrass$/i.test(d.shader || ''));

// d: the material document; tex(ref, ch) -> THREE.Texture; shared: {uFog} uniform shared by every material (set per frame)
export function trackMaterial(d, tex, shared, wire = false) {
  const t = d.tex || {}, p = d.props || {};
  const blend = d.blend === 'cutout' ? 1 : d.blend === 'blend' ? 2 : 0;
  const sheet = isSheet(d), ml = sheet || isLayered(d);
  const base = ml ? (t.txDiffuse || t.diffuse) : t.diffuse;
  const u = {
    uTex: { value: base ? tex(base, blend === 0 ? 'rgb' : null) : WHITE }, uHasTex: { value: base ? 1 : 0 },
    uAlpha: { value: ml ? 0 : blend }, uFog: shared.uFog,
    uSunDir: shared.uSunDir, uSunCol: shared.uSunCol, uAmb: shared.uAmb, uFogCol: shared.uFogCol,
    uRef: { value: +p.ksAlphaRef > 0 ? +p.ksAlphaRef : 0.5 },       // AC's own cut-out threshold (0.5 when the material has none)
    uML: { value: ml ? 1 : 0 }, uMask: { value: WHITE }, uMaskA: { value: WHITE },
    uDet0: { value: BLACK }, uDet1: { value: BLACK }, uDet2: { value: BLACK }, uDet3: { value: BLACK },
    uMult: { value: new THREE.Vector4() }, uMagic: { value: 1 },
    // AC light values; without them (NR2003, N21, AC projects that lost them) a neutral 0.27 = the old flat look
    uKA: { value: +p.ksAmbient > 0 ? +p.ksAmbient : 0.27 }, uKD: { value: +p.ksDiffuse >= 0 && p.ksDiffuse !== undefined ? +p.ksDiffuse : 0.27 },
    uKE: { value: Math.min(+p.ksEmissive || 0, 1) },
  };
  if (sheet) {
    const s = ((d.tags.props_vec || {}).scale || [p.scale || 0])[0];
    u.uMaskA.value = BLACK; u.uMask.value = solidRed();
    u.uDet0.value = tex(t.txVariation, 'rgb');
    u.uMult.value.set(Math.abs(+s || 0), 0, 0, 0);
    u.uMagic.value = Math.max(+(p.gain ?? 1) || 1, SHEET_DARK / Math.max(+d.tags.sheet || 1, 1e-3));
  } else if (ml) {
    const mk = t.txMask || t.mask;
    u.uMask.value = tex(mk, 'rgb'); u.uMaskA.value = tex(mk, 'a');
    const mult = ['R', 'G', 'B', 'A'].map((c, k) => {
      const ref = t['txDetail' + c];
      if (ref) u['uDet' + k].value = tex(ref, 'rgb');
      return ref ? +(p['mult' + c] || 0) : 0;        // no detail texture: the layer adds nothing (v1: const 0)
    });
    u.uMult.value.set(...mult);
    u.uMagic.value = +(p.magicMult ?? 1) || 1;
  }
  const m = new THREE.ShaderMaterial({ uniforms: u, vertexShader: VS, fragmentShader: FS, side: THREE.DoubleSide, wireframe: wire });
  if (blend === 2 && !ml) { m.transparent = true; m.depthWrite = false; }
  return m;
}
