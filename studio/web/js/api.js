// Server calls + the page's copy of the project documents (changed only by operations the server accepted).

export async function get(url) {
  const r = await fetch(url);
  const j = await r.json().catch(() => ({ error: r.statusText }));
  if (!r.ok) throw Object.assign(new Error(j.error || r.statusText), { status: r.status, body: j });
  return j;
}

export async function post(url, body) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
  const j = await r.json().catch(() => ({ error: r.statusText }));
  if (!r.ok) throw Object.assign(new Error(j.error || r.statusText), { status: r.status, body: j });
  return j;
}

export async function postBinary(url, body) {
  const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.arrayBuffer();
}

// ---- document paths (same rules as studio/core/docpath.py)
export const MISSING = Symbol('missing');

export function dget(doc, path) {
  let cur = doc;
  for (const k of path) {
    if (cur === null || typeof cur !== 'object') return MISSING;
    if (Array.isArray(cur)) { if (typeof k !== 'number' || k < -cur.length || k >= cur.length) return MISSING; cur = cur[k < 0 ? cur.length + k : k]; }
    else { if (!(k in cur)) return MISSING; cur = cur[k]; }
  }
  return cur;
}

export function dput(doc, path, value) {
  let par = doc;
  for (const k of path.slice(0, -1)) par = par[k];
  const k = path[path.length - 1];
  const v = value === MISSING ? MISSING : structuredClone(value);
  if (Array.isArray(par)) {
    if (v === MISSING) par.splice(k, 1);
    else if (k === par.length) par.push(v);
    else par[k] = v;
  } else if (v === MISSING) delete par[k];
  else par[k] = v;
}

export const clone = (x) => structuredClone(x);

// Long-running jobs: poll the log until done.
export async function followJob(id, onLines) {
  let since = 0;
  for (;;) {
    const j = await get(`/api/job/${id}?since=${since}`);
    if (j.lines.length) onLines(j.lines);
    since = j.next;
    if (j.status !== 'running') return j;
    await new Promise((r) => setTimeout(r, 400));
  }
}
