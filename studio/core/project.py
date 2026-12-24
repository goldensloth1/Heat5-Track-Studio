"""A v2 project folder (docs/PROJECT_FORMAT_V2.md): documents, operations, history tree, autosave, recovery, versions.

Every change goes through Project.apply(label, changes). A change = {"doc", "path", "new"} (+ "old" from the caller when it
wants the stale check); "new" absent = delete the key. history.jsonl holds every operation with old + new values and every
undo / redo cursor move, so the exact undo stack survives a reload or a crash. Operations form a tree (an edit after undos
starts a new branch; the old branch stays on disk). Documents carry the seq of the last operation they include ("_seq"), and
on open each document is walked from its own seq to the history cursor, so a crash at any point loses nothing that reached
the history file.
"""
import copy
import json
import os
import shutil
import threading
import time

from . import docpath as P
from .fsutil import atomic_write, read_json, write_json
from .store import Store

SCHEMA = 2
DOCS = ("scene", "track", "settings")
AUTOSAVE_S = 3.0


class ProjectError(Exception):
    pass


class StaleError(ProjectError):
    """The caller's "old" value does not match the project (a page working on an outdated copy)."""


class LockedError(ProjectError):
    pass


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def empty_scene():
    return {"schema": SCHEMA, "nodes": {}, "roots": [], "materials": {}}


def empty_track():
    return {"info": {}, "surfaces": {}, "line": None, "pit": None, "sf": None, "grid": [], "gates": [], "cameras": [],
            "events": {}, "notes": []}


def _process(pid):
    """-> (when it started, its program's file name) of a running process, or None. The start time is Windows' own number (100 ns since
    1601): with it a process number that was given to another program later is told apart."""
    if os.name != "nt":
        try:
            os.kill(int(pid), 0)
            return 0, "python"
        except (OSError, ValueError, TypeError):
            return None
    import ctypes
    from ctypes import wintypes as W
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype, k.OpenProcess.argtypes = W.HANDLE, [W.DWORD, W.BOOL, W.DWORD]
    k.CloseHandle.argtypes = [W.HANDLE]
    k.GetExitCodeProcess.argtypes = [W.HANDLE, ctypes.POINTER(W.DWORD)]
    k.GetProcessTimes.argtypes = [W.HANDLE] + [ctypes.POINTER(W.FILETIME)] * 4
    k.QueryFullProcessImageNameW.argtypes = [W.HANDLE, W.DWORD, W.LPWSTR, ctypes.POINTER(W.DWORD)]
    try:
        h = k.OpenProcess(0x1000, False, int(pid))                  # PROCESS_QUERY_LIMITED_INFORMATION
    except (ValueError, TypeError, ctypes.ArgumentError):
        return None
    if not h:
        return None
    try:
        code, t = W.DWORD(), [W.FILETIME() for _ in range(4)]
        if not k.GetExitCodeProcess(h, ctypes.byref(code)) or code.value != 259:      # STILL_ACTIVE
            return None
        if not k.GetProcessTimes(h, *(ctypes.byref(x) for x in t)):
            return None
        buf, n = ctypes.create_unicode_buffer(32768), W.DWORD(32768)
        name = buf.value if k.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)) else ""
        return (t[0].dwHighDateTime << 32) + t[0].dwLowDateTime, os.path.basename(name).lower()
    finally:
        k.CloseHandle(h)


def _lock_live(info):
    """Is the studio that wrote this .lock still running? A crashed one leaves its lock behind, and Windows gives its process number to
    any other program later: then the project stayed locked for good."""
    pid = info.get("pid")
    if pid == os.getpid():
        return False
    p = _process(pid)
    if p is None:
        return False
    start, name = p
    if isinstance(info.get("start"), int):                          # written by 1.0.10 or newer: exact
        return start == info["start"]
    if not name.startswith(("python", "heat 5 track studio")):
        return False
    try:
        since = time.mktime(time.strptime(str(info.get("since")), "%Y-%m-%dT%H:%M:%S"))
    except (ValueError, OverflowError):
        return True
    return start / 1e7 - 11644473600 <= since + 2                   # started before it took the lock


class History:
    """history.jsonl: {"t": "op", seq, parent, time, label, ch} and {"t": "cur", to} lines."""

    def __init__(self, path):
        self.path = path
        self.ops = {}          # seq -> op
        self.children = {}     # parent seq -> [seq, ...] in creation order
        self.cursor = 0
        self.last_seq = 0
        self.bad_tail = 0
        if os.path.exists(path):
            self._load()

    def _load(self):
        with open(self.path, "rb") as f:
            lines = f.read().split(b"\n")
        for i, ln in enumerate(lines):
            if not ln.strip():
                continue
            try:
                e = json.loads(ln.decode("utf-8"))
            except Exception:
                # only a torn LAST line is expected (crash mid-append); anything else is real damage
                if any(x.strip() for x in lines[i + 1:]):
                    raise ProjectError(f"history.jsonl damaged at line {i + 1}")
                self.bad_tail += 1
                break
            self._take(e)

    def _take(self, e):
        if e["t"] == "op":
            self.ops[e["seq"]] = e
            self.children.setdefault(e["parent"], []).append(e["seq"])
            self.last_seq = max(self.last_seq, e["seq"])
            self.cursor = e["seq"]
        elif e["t"] == "cur":
            self.cursor = e["to"]

    def _append(self, e):
        data = (json.dumps(e, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        if self.bad_tail:
            self._rewrite_clean()
        with open(self.path, "ab") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        self._take(e)

    def _rewrite_clean(self):
        lines = []
        for seq in sorted(self.ops):
            lines.append(json.dumps(self.ops[seq], ensure_ascii=False, separators=(",", ":")))
        lines.append(json.dumps({"t": "cur", "to": self.cursor}))
        atomic_write(self.path, ("\n".join(lines) + "\n").encode("utf-8"))
        self.bad_tail = 0

    def add(self, label, ch):
        e = {"t": "op", "seq": self.last_seq + 1, "parent": self.cursor, "time": now(), "label": label, "ch": ch}
        self._append(e)
        return e

    def move(self, to):
        self._append({"t": "cur", "to": to})

    def chain(self, seq):
        """[seq, parent, ..., 0]"""
        out = [seq]
        while seq:
            seq = self.ops[seq]["parent"]
            out.append(seq)
        return out

    def route(self, a, b):
        """Operations to undo (in order) and to redo (in order) to go from state a to state b."""
        ca, cb = self.chain(a), self.chain(b)
        sb = set(cb)
        lca = next(s for s in ca if s in sb)
        undo = [s for s in ca[:ca.index(lca)]]
        redo = list(reversed(cb[:cb.index(lca)]))
        return undo, redo

    def redo_target(self):
        kids = self.children.get(self.cursor) or []
        return kids[-1] if kids else None

    def stack(self, limit=200):
        """Undo list (newest first) and redo list (next first) along the active branch."""
        undo = [self.ops[s] for s in self.chain(self.cursor)[:-1]][:limit]
        redo, s = [], self.cursor
        while len(redo) < limit:
            kids = self.children.get(s) or []
            if not kids:
                break
            s = kids[-1]
            redo.append(self.ops[s])
        return undo, redo


class Project:
    def __init__(self, folder):
        self.folder = os.path.abspath(folder)
        self.store = Store(os.path.join(self.folder, "store"))
        self.header = None
        self.docs = {}
        self.hist = None
        self._lock = threading.RLock()
        self._dirty = set()
        self._timer = None
        self._locked = False
        self.notes = []
        self.listeners = []  # callables(event, payload) for the server's push channel

    # ---- paths
    def p(self, *parts):
        return os.path.join(self.folder, *parts)

    # ---- create / open / close
    @classmethod
    def create(cls, folder, pid, name, source=None, scene=None, track=None, settings=None, import_info=None):
        """New project. scene / track = the importer's output; they become the immutable source layer AND the working copy."""
        folder = os.path.abspath(folder)
        if os.path.exists(os.path.join(folder, "project.json")):
            raise ProjectError(f"a project already exists in {folder}")
        os.makedirs(folder, exist_ok=True)
        scene = copy.deepcopy(scene) if scene else empty_scene()
        track = copy.deepcopy(track) if track else empty_track()
        settings = copy.deepcopy(settings) if settings else {}
        for d in (scene, track, settings):
            d["_seq"] = 0
        write_json(os.path.join(folder, "source", "scene.json"), scene)
        write_json(os.path.join(folder, "source", "track.json"), track)
        write_json(os.path.join(folder, "source", "import.json"), import_info or {}, indent=1)
        for name_, d in (("scene", scene), ("track", track), ("settings", settings)):
            write_json(os.path.join(folder, name_ + ".json"), d)
        write_json(os.path.join(folder, "project.json"),
                   {"schema": SCHEMA, "id": pid, "name": name, "created": now(), "modified": now(), "source": source or {}},
                   indent=1)
        open(os.path.join(folder, "history.jsonl"), "wb").close()
        return cls.open(folder)

    @classmethod
    def open(cls, folder, readonly=False, take_over=False):
        """take_over: even when another studio window seems to have it open (the user said so); that one can't save any more"""
        pr = cls(folder)
        pr._open(readonly, take_over)
        return pr

    def _open(self, readonly, take_over=False):
        if not os.path.exists(self.p("project.json")):
            raise ProjectError(f"no project in {self.folder}")
        self.header = read_json(self.p("project.json"))
        if self.header.get("schema") != SCHEMA:
            raise ProjectError(f"project schema {self.header.get('schema')} (this studio reads {SCHEMA}): migrate it first")
        if not readonly:
            self._take_lock(take_over)
        self.readonly = readonly
        self.hist = History(self.p("history.jsonl"))
        if self.hist.bad_tail:
            self.notes.append("history: a half-written last entry was dropped (the studio was closed mid-save)")
        for name in DOCS:
            self.docs[name] = self._load_doc(name)
        self._recover()

    def _load_doc(self, name):
        try:
            d = read_json(self.p(name + ".json"))
            if d is None:
                raise ValueError("missing")
            return d
        except Exception as e:
            # rebuild from the source layer (settings: empty) + the whole history
            base = read_json(self.p("source", name + ".json")) if name != "settings" else {}
            base = base or ({} if name == "settings" else (empty_scene() if name == "scene" else empty_track()))
            base["_seq"] = 0
            self.notes.append(f"{name}.json could not be read ({e}); rebuilt from the source layer + history")
            self._dirty.add(name)
            return base

    def _recover(self):
        target = self.hist.cursor
        for name, d in self.docs.items():
            s = d.get("_seq", 0)
            if s != target:
                if s not in self.hist.ops and s != 0:
                    raise ProjectError(f"{name}.json is at operation {s}, which is not in the history")
                undo, redo = self.hist.route(s, target)
                for seq in undo:
                    self._play(self.hist.ops[seq]["ch"], reverse=True, only=name)
                for seq in redo:
                    self._play(self.hist.ops[seq]["ch"], reverse=False, only=name)
                self.docs[name]["_seq"] = target
                self._dirty.add(name)
                self.notes.append(f"recovered {name}: {len(undo)} undone, {len(redo)} replayed from the history")
        if self._dirty and not self.readonly:
            self.flush()

    def _take_lock(self, take_over=False):
        lp = self.p(".lock")
        try:
            info = read_json(lp) if os.path.exists(lp) else None
        except (OSError, ValueError):                               # cut off by a crash
            info = {}
        if info is not None and not isinstance(info, dict):
            info = {}
        if info and not take_over and _lock_live(info):
            raise LockedError(f"the project is open in another studio (pid {info.get('pid')}, since {info.get('since')})")
        if info is not None and info.get("pid") != os.getpid():
            self.notes.append("took the project over from another studio window" if take_over else
                              f"took over a lock left by pid {info.get('pid')} (that studio is gone)")
        me = _process(os.getpid())
        write_json(lp, {"pid": os.getpid(), "since": now(), "start": me[0] if me else None})
        self._locked = True

    def is_mine(self):
        """Another studio window may have taken the project over: this one must not write into its files any more"""
        if not self._locked:
            return True
        try:
            return (read_json(self.p(".lock")) or {}).get("pid") == os.getpid()
        except (OSError, ValueError, AttributeError):
            return False

    def _check_mine(self):
        if not self.is_mine():
            raise LockedError("another studio window took this project over: nothing more is saved here. Go to the home page and open "
                              "the project again")

    def close(self):
        with self._lock:
            if self._timer:
                self._timer.cancel()
                self._timer = None
            mine = self.is_mine()
            if not getattr(self, "readonly", True) and mine:
                self.flush()
            if self._locked:
                try:
                    if mine:
                        os.remove(self.p(".lock"))
                except OSError:
                    pass
                self._locked = False

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    # ---- reading
    @property
    def scene(self):
        return self.docs["scene"]

    @property
    def track(self):
        return self.docs["track"]

    @property
    def settings(self):
        return self.docs["settings"]

    @property
    def seq(self):
        return self.hist.cursor

    def source_doc(self, name):
        return read_json(self.p("source", name + ".json"))

    def get(self, doc, path):
        with self._lock:
            return copy.deepcopy(P.get(self.docs[doc], path))

    # ---- changing
    def _play(self, ch, reverse, only=None):
        seq_ = reversed(ch) if reverse else ch
        for c in seq_:
            if only and c["doc"] != only:
                continue
            val = c.get("old", P.MISSING) if reverse else c.get("new", P.MISSING)
            if not c["path"]:
                self.docs[c["doc"]] = copy.deepcopy(val)
            else:
                P.put(self.docs[c["doc"]], c["path"], val)

    def apply(self, label, changes):
        """Apply one operation. changes: [{"doc", "path", "new"?, "old"?}]. -> the recorded operation (with old values)."""
        if getattr(self, "readonly", False):
            raise ProjectError("project opened read only")
        with self._lock:
            self._check_mine()
            rec, done = [], []      # done: (doc, path, previous value) for the rollback
            touched = {c["doc"] for c in changes}
            for d in touched:
                if d not in DOCS:
                    raise ProjectError(f"unknown document {d!r}")
            try:
                # applied in place (no copy of the whole scene per edit: Long Beach is 4,700 nodes); any error rolls back
                for c in changes:
                    path = list(c.get("path") or [])
                    if any(k == "_seq" for k in path[:1]):
                        raise ProjectError("_seq is managed by the project")
                    doc = self.docs[c["doc"]]
                    cur = P.get(doc, path) if path else doc
                    if "old" in c:
                        want = c["old"]
                        if _norm(cur) != _norm(want):
                            raise StaleError(f"{c['doc']}:{path}: expected {_short(want)}, project has {_short(cur)}")
                    r = {"doc": c["doc"], "path": path}
                    if cur is not P.MISSING:
                        r["old"] = copy.deepcopy(cur)
                    if "new" in c:
                        r["new"] = copy.deepcopy(c["new"])
                    if path:
                        try:
                            P.put(doc, path, r.get("new", P.MISSING))
                        except P.PathError as e:
                            raise ProjectError(f"{c['doc']}:{path}: {e}") from None
                        done.append((c["doc"], path, r.get("old", P.MISSING)))
                    else:
                        if not isinstance(r.get("new"), dict):
                            raise ProjectError("a whole document must be replaced by an object")
                        new_doc = copy.deepcopy(r["new"])
                        new_doc["_seq"] = doc.get("_seq", 0)
                        self.docs[c["doc"]] = new_doc
                        done.append((c["doc"], None, doc))
                        r["new"] = _strip_seq(r["new"])
                        r["old"] = _strip_seq(r["old"])
                    if r.get("old", P.MISSING) != r.get("new", P.MISSING) or ("old" in r) != ("new" in r):
                        rec.append(r)
                if not rec:
                    return None
                op = self.hist.add(label, rec)
            except BaseException:
                for d, path, prev in reversed(done):
                    if path is None:
                        self.docs[d] = prev
                    else:
                        P.put(self.docs[d], path, prev)
                raise
            for d in DOCS:
                self.docs[d]["_seq"] = op["seq"]
            self._changed(set(DOCS))
            self._emit("op", {"seq": op["seq"], "label": label, "ch": rec, "dir": "do"})
            return op

    def undo(self):
        with self._lock:
            self._check_mine()
            if not self.hist.cursor:
                return None
            op = self.hist.ops[self.hist.cursor]
            self._play(op["ch"], reverse=True)
            self.hist.move(op["parent"])
            self._stamp()
            self._emit("op", {"seq": op["seq"], "label": op["label"], "ch": op["ch"], "dir": "undo"})
            return op

    def redo(self):
        with self._lock:
            self._check_mine()
            nxt = self.hist.redo_target()
            if nxt is None:
                return None
            op = self.hist.ops[nxt]
            self._play(op["ch"], reverse=False)
            self.hist.move(nxt)
            self._stamp()
            self._emit("op", {"seq": op["seq"], "label": op["label"], "ch": op["ch"], "dir": "redo"})
            return op

    def _stamp(self):
        for d in DOCS:
            self.docs[d]["_seq"] = self.hist.cursor
        self._changed(set(DOCS))

    def history(self, limit=200):
        with self._lock:
            undo, redo = self.hist.stack(limit)
            short = lambda o: {"seq": o["seq"], "label": o["label"], "time": o["time"]}
            return {"cursor": self.hist.cursor, "undo": [short(o) for o in undo], "redo": [short(o) for o in redo]}

    # ---- autosave
    def _changed(self, names):
        self._dirty |= names
        self.header["modified"] = now()
        if self._timer is None:
            self._timer = threading.Timer(AUTOSAVE_S, self._autosave)
            self._timer.daemon = True
            self._timer.start()

    def _autosave(self):
        with self._lock:
            self._timer = None
            try:
                self.flush()
            except Exception as e:  # never kill the server thread; the history still holds everything
                self.notes.append(f"autosave failed: {e}")

    def flush(self):
        with self._lock:
            if self._dirty:
                self._check_mine()
            for name in sorted(self._dirty):
                write_json(self.p(name + ".json"), self.docs[name])
            if self._dirty:
                write_json(self.p("project.json"), self.header, indent=1)
            self._dirty.clear()

    # ---- versions
    def save_version(self, label):
        with self._lock:
            self.flush()
            vroot = self.p("versions")
            os.makedirs(vroot, exist_ok=True)
            n = 1 + max([int(x) for x in os.listdir(vroot) if x.isdigit()] or [0])
            dst = os.path.join(vroot, str(n))
            os.makedirs(dst)
            for name in DOCS:
                shutil.copy2(self.p(name + ".json"), os.path.join(dst, name + ".json"))
            write_json(os.path.join(dst, "version.json"), {"n": n, "label": label, "seq": self.seq, "time": now()}, indent=1)
            return n

    def versions(self):
        vroot = self.p("versions")
        out = []
        for x in sorted(os.listdir(vroot), key=lambda s: int(s) if s.isdigit() else 0) if os.path.isdir(vroot) else []:
            v = read_json(os.path.join(vroot, x, "version.json"))
            if v:
                out.append(v)
        return out

    def restore_version(self, n):
        """Going back to a version is an operation (undoable)."""
        src = self.p("versions", str(n))
        ch = [{"doc": name, "path": [], "new": _strip_seq(read_json(os.path.join(src, name + ".json")))} for name in DOCS]
        return self.apply(f"Go back to version {n}", ch)

    def restore_source(self, doc, path, label=None):
        """Put one value back to what the import made (e.g. a node's transform)."""
        src = self.source_doc(doc)
        val = P.get(src, path)
        c = {"doc": doc, "path": list(path)}
        if val is not P.MISSING:
            c["new"] = val
        return self.apply(label or f"Restore {'/'.join(map(str, path))}", [c])

    # ---- store references (for clean_up)
    def referenced(self):
        from .scene import refs_in_scene
        keep = {"mesh": set(), "tex": set()}
        docs = [self.scene, self.source_doc("scene") or {}]
        vroot = self.p("versions")
        if os.path.isdir(vroot):
            for x in os.listdir(vroot):
                d = read_json(os.path.join(vroot, x, "scene.json"))
                if d:
                    docs.append(d)
        for op in self.hist.ops.values():
            for c in op["ch"]:
                if c["doc"] == "scene":
                    for k in ("old", "new"):
                        if k in c:
                            v = c[k]
                            for key in reversed(c["path"]):   # re-wrap so a bare ref keeps its key ("mesh", tex slot)
                                v = {str(key): v}
                            docs.append(v)
        for d in docs:
            refs_in_scene(d, keep)
        return keep

    def clean_store(self, dry_run=True):
        with self._lock:
            return self.store.clean_up(self.referenced(), dry_run=dry_run)

    def _emit(self, ev, payload):
        for fn in list(self.listeners):
            try:
                fn(ev, payload)
            except Exception:
                pass


def _strip_seq(d):
    if isinstance(d, dict) and "_seq" in d:
        d = dict(d)
        d.pop("_seq")
    return d


def _norm(v):
    """Compare JSON values the way they come back from a page: tuples = lists, 1 == 1.0."""
    if v is P.MISSING:
        return v
    return json.loads(json.dumps(v))


def _short(v):
    s = repr(v)
    return s if len(s) < 80 else s[:77] + "..."
