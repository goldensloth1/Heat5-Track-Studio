"""Track downloads as archives (.zip, .7z, .rar, .tar*): unpacked into their own new folder under work/imports, checked first.

Downloads are untrusted data: every entry name is checked before anything is written (no absolute paths, drive letters, '..', links or
device names; bounded count and size), zips are written member by member to paths proven inside the target, other formats go through
Windows' own bsdtar (C:\\Windows\\System32\\tar.exe, libarchive: zip / 7z / rar / tar) only after its listing passed the same checks, and
the result is walked again afterwards. Nothing from an archive is ever run: the importers only read the files as data.
An archive inside the archive (a zip of a zip, common for AC tracks) is unpacked too, one level deep.
"""
import hashlib
import os
import re
import shutil
import stat
import subprocess
import zipfile

EXTS = (".zip", ".7z", ".rar", ".tar", ".tgz", ".tar.gz", ".tar.xz", ".tar.bz2")
MAX_FILES = 200_000
MAX_BYTES = 40 * 1024 ** 3            # 40 GB unpacked
BSDTAR = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "tar.exe")
SEVENZIP = [os.path.join(os.environ.get(v) or d, "7-Zip", "7z.exe") for v, d in (("ProgramW6432", r"C:\Program Files"),
                                                                                    ("ProgramFiles(x86)", r"C:\Program Files (x86)"))]
_DEV = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$", re.I)


class ArchiveError(RuntimeError):
    pass


def is_archive(path):
    p = path.lower()
    return os.path.isfile(path) and p.endswith(EXTS)


def _bad_name(name):
    n = name.replace("\\", "/")
    if not n or n.startswith("/") or re.match(r"^[a-zA-Z]:", n) or "\x00" in n:
        return True
    parts = [x for x in n.split("/") if x not in ("", ".")]
    return any(x == ".." or _DEV.match(x) or x.endswith((" ", ".")) and x not in (".",) for x in parts)


def _inside(root, p):
    root = os.path.normcase(os.path.realpath(root))
    p = os.path.normcase(os.path.realpath(p))
    return p == root or p.startswith(root + os.sep)


def target_for(path, work_dir):
    st = os.stat(path)
    key = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:8]
    stem = os.path.basename(path)
    for e in sorted(EXTS, key=len, reverse=True):
        if stem.lower().endswith(e):
            stem = stem[:-len(e)]
            break
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._")[:60] or "track"
    return os.path.join(work_dir, "imports", f"{stem}_{key}")


def _unzip(path, dest, log):
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        if len(infos) > MAX_FILES:
            raise ArchiveError(f"{len(infos)} files in the archive: too many")
        total = sum(i.file_size for i in infos)
        if total > MAX_BYTES:
            raise ArchiveError(f"the archive unpacks to {total / 1024 ** 3:.1f} GB: too big")
        for i in infos:
            if _bad_name(i.filename):
                raise ArchiveError(f"unsafe name in the archive: {i.filename!r}")
            mode = (i.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise ArchiveError(f"the archive holds a link ({i.filename}): not unpacked")
        log(f"  {len(infos)} entries, {total / 1024 ** 2:.0f} MB")
        for k, i in enumerate(infos):
            out = os.path.join(dest, *[x for x in i.filename.replace("\\", "/").split("/") if x not in ("", ".")])
            if not _inside(dest, out):
                raise ArchiveError(f"unsafe name in the archive: {i.filename!r}")
            if i.is_dir():
                os.makedirs(out, exist_ok=True)
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with z.open(i) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            if k and k % 2000 == 0:
                log(f"  {k} / {len(infos)}")


def _bsdtar(path, dest, log):
    if not os.path.isfile(BSDTAR):
        raise ArchiveError("this archive type needs Windows' tar.exe (Windows 10 1803+); unpack it yourself and choose the folder")
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    r = subprocess.run([BSDTAR, "-tf", path], capture_output=True, creationflags=flags)
    if r.returncode != 0:
        if _sevenzip(path, dest, log, flags):
            return
        raise ArchiveError(_why(r.stderr) or "could not read the archive: " + r.stderr.decode("utf-8", "replace").strip()[:300])
    names = [x for x in r.stdout.decode("utf-8", "replace").splitlines() if x.strip()]
    if len(names) > MAX_FILES:
        raise ArchiveError(f"{len(names)} files in the archive: too many")
    for n in names:
        if _bad_name(n):
            raise ArchiveError(f"unsafe name in the archive: {n!r}")
    log(f"  {len(names)} entries")
    # -P is NOT given: bsdtar refuses absolute paths and '..' itself as well; links are checked after unpacking
    r = subprocess.run([BSDTAR, "-xf", path, "-C", dest], capture_output=True, creationflags=flags)
    if r.returncode != 0:
        if _sevenzip(path, dest, log, flags):
            return
        raise ArchiveError(_why(r.stderr) or "could not unpack the archive: " + r.stderr.decode("utf-8", "replace").strip()[:300])
    _files_marked_as_folders(path, dest, names, log, flags)


def _why(err):
    """Windows' tar can't read every kind of .rar: what to do about it, in plain words"""
    if b"support unavailable" in err or b"nsupported" in err:
        return ("Windows can't open this kind of archive. Install 7-Zip (7-zip.org) and try again, or unpack it yourself and choose the "
                "folder")
    return None


def _sevenzip(path, dest, log, flags=0):
    """An archive Windows' tar can't read (solid .rar files, the older kind) through an installed 7-Zip, after the same checks of its
    listing. Only from its own place in Program Files, never from the PATH or the download's folder. -> False without 7-Zip"""
    exe = next((x for x in SEVENZIP if os.path.isfile(x)), None)
    if not exe:
        return False
    # -p with nothing: an archive with a password fails instead of asking for one
    r = subprocess.run([exe, "l", "-ba", "-slt", "-sccUTF-8", "-p", "--", path], capture_output=True, stdin=subprocess.DEVNULL, creationflags=flags)
    if r.returncode != 0:
        return False
    n = total = 0
    for block in re.split(r"\r?\n\r?\n", r.stdout.decode("utf-8", "replace")):
        f = dict(x.split(" = ", 1) for x in block.splitlines() if " = " in x)
        name = f.get("Path")
        if name is None:
            continue
        n += 1
        total += int(f["Size"]) if f.get("Size", "").isdigit() else 0
        if _bad_name(name):
            raise ArchiveError(f"unsafe name in the archive: {name!r}")
        if f.get("Symbolic Link") or f.get("Hard Link"):
            raise ArchiveError(f"the archive holds a link ({name}): not unpacked")
        if f.get("Encrypted") == "+":
            raise ArchiveError("the archive has a password: unpack it yourself and choose the folder")
    if not n:
        return False
    if n > MAX_FILES or total > MAX_BYTES:
        raise ArchiveError("the archive unpacks to too much data")
    log(f"  {n} entries (read with 7-Zip: Windows can't open this kind of archive)")
    r = subprocess.run([exe, "x", "-y", "-aoa", "-p", "-bd", "-o" + dest, "--", path], capture_output=True, stdin=subprocess.DEVNULL, creationflags=flags)
    if r.returncode != 0:
        raise ArchiveError("could not unpack the archive: " + (r.stderr or r.stdout).decode("utf-8", "replace").strip()[-300:])
    return True


def _files_marked_as_folders(path, dest, names, log, flags=0):
    """Some .7z files carry a folder mark on real files (Chicago street course: its four biggest models). Windows' tar then makes an empty
    folder and drops the data, though it still reads it when asked for the file by name."""
    r = subprocess.run([BSDTAR, "-tvf", path], capture_output=True, creationflags=flags)
    rows = [x for x in r.stdout.decode("utf-8", "replace").splitlines() if x.strip()]
    if r.returncode != 0 or len(rows) != len(names):
        return
    for row, n in zip(rows, names):
        f = row.split(None, 5)
        if not row.startswith("d") or len(f) < 6 or not f[4].isdigit() or int(f[4]) == 0:
            continue
        size, out = int(f[4]), os.path.join(dest, *[x for x in n.replace("\\", "/").split("/") if x not in ("", ".")])
        if size > MAX_BYTES or not _inside(dest, out) or not os.path.isdir(out) or os.listdir(out):
            continue
        # the name goes to tar as an argument: never one it could read as an option ("--" ends its options, and a name that begins
        # with a dash is left alone), and never the target folder itself
        pat = re.sub(r"[\[\]*?\\]", "?", n)
        if pat.startswith("-") or os.path.normcase(os.path.realpath(out)) == os.path.normcase(os.path.realpath(dest)):
            continue
        tmp = out + ".part"
        with open(tmp, "wb") as fh:
            subprocess.run([BSDTAR, "-xOf", path, "--", pat], stdout=fh, stderr=subprocess.DEVNULL, creationflags=flags)
        if os.path.getsize(tmp) != size:
            os.remove(tmp)
            log(f"  {n}: marked as a folder in the archive and could not be read as a file")
            continue
        os.rmdir(out)
        os.replace(tmp, out)
        log(f"  {n}: a file marked as a folder in the archive, read as a file ({size / 1024 ** 2:.0f} MB)")


def _verify(dest):
    total, count = 0, 0
    for root, dirs, files in os.walk(dest):
        for n in dirs + files:
            p = os.path.join(root, n)
            if os.path.islink(p) or not _inside(dest, p):
                raise ArchiveError(f"the archive made a link ({os.path.relpath(p, dest)}): refused")
            if n in files:
                count += 1
                total += os.path.getsize(p)
    if count > MAX_FILES or total > MAX_BYTES:
        raise ArchiveError("the archive unpacked to too much data")
    return count, total


def extract(path, work_dir, log=print, depth=0):
    """-> folder holding the unpacked archive (reused when the same archive was unpacked before)."""
    path = os.path.abspath(path)
    dest = target_for(path, work_dir)
    done = os.path.join(dest, ".ts_unpacked")
    if os.path.exists(done):
        log(f"already unpacked: {dest}")
        return dest
    if os.path.isdir(dest):
        shutil.rmtree(dest)                # a half-finished earlier unpack of exactly this archive (our own folder)
    os.makedirs(dest)
    log(f"unpacking {os.path.basename(path)} -> {dest}")
    try:
        if path.lower().endswith(".zip") and zipfile.is_zipfile(path):
            _unzip(path, dest, log)
        else:
            _bsdtar(path, dest, log)
        count, total = _verify(dest)
        log(f"  {count} files, {total / 1024 ** 2:.0f} MB")
        if depth == 0:
            inner = [os.path.join(r, n) for r, _, fs in os.walk(dest) for n in fs if n.lower().endswith(EXTS)]
            for a in inner[:10]:
                sub = extract(a, os.path.join(dest, "_inner"), log, depth + 1)
                log(f"  inner archive {os.path.relpath(a, dest)} unpacked")
                _ = sub
    except Exception:
        shutil.rmtree(dest, ignore_errors=True)
        raise
    open(done, "w").write(path + "\n")
    return dest
