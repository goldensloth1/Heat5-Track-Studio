"""The user's computer: how much of it the studio may use, and how to share it politely.

Builds use every core the PC can spare, but never so many at once that the memory fills up (then Windows swaps to the disk and
everything, the studio included, becomes much slower than with one core). While a build runs the studio steps back behind whatever
the user does: a game, a browser and the desktop go first."""
import ctypes
import os
import threading
from concurrent.futures import ThreadPoolExecutor

GB = 1 << 30
ROOM = 2.0                # GB left free for everything else on the PC
_lock = threading.Lock()
_busy = [0]


class _Mem(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in (
        "total", "free", "page_total", "page_free", "virt_total", "virt_free", "ext_free")]


def memory():
    """(GB in the PC, GB free now); (8, 4) where that can't be asked"""
    try:
        m = _Mem()
        m.length = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return m.total / GB, min(m.free, m.page_free) / GB
    except (AttributeError, OSError):
        pass
    return 8.0, 4.0


class _Basic(ctypes.Structure):
    _fields_ = [("user_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong), ("flags", ctypes.c_ulong),
                ("min_set", ctypes.c_size_t), ("max_set", ctypes.c_size_t), ("processes", ctypes.c_ulong),
                ("affinity", ctypes.c_size_t), ("priority", ctypes.c_ulong), ("scheduling", ctypes.c_ulong)]


class _Limits(ctypes.Structure):
    _fields_ = [("basic", _Basic), ("io", ctypes.c_ulonglong * 6), ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]


_guard = [None, None]            # GB, the job's handle (kept: the limit lives as long as it)


def limit_gb():
    """GB the studio's own process may take at the most: what the PC has less ROOM, never under 3 (H5TS_MEMORY_GB sets another)"""
    try:
        want = float(os.environ.get("H5TS_MEMORY_GB") or 0)
    except ValueError:
        want = 0.0
    total = memory()[0]
    return want if want > 0 else max(3.0, min(total * 0.85, total - ROOM))


def guard(gb=None):
    """The studio's own process never takes more memory than the PC has: past the limit, the step that asks for more stops with an error
    (MemoryError) and the studio goes on. Without it Windows moves everything else to the disk first and the whole PC stands still (a
    lookup that listed every square metre under a ground polygon 60 km across asked for 161 GB, 2026-12-24). Only this process: the
    programs it starts (the app window's own helpers) are not counted or limited. -> the limit in GB, None where none could be set."""
    with _lock:
        if _guard[1] is not None:
            return _guard[0]
        gb = gb or limit_gb()
        try:
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.CreateJobObjectW.restype = ctypes.c_void_p
            k.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
            k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            k.CloseHandle.argtypes = [ctypes.c_void_p]
            job = k.CreateJobObjectW(None, None)
            if not job:
                return None
            lim = _Limits()
            lim.basic.flags = 0x100 | 0x1000            # this much per process; what it starts is not in the job
            lim.process_memory = int(gb * GB)
            if not k.SetInformationJobObject(job, 9, ctypes.byref(lim), ctypes.sizeof(lim)) \
                    or not k.AssignProcessToJobObject(job, k.GetCurrentProcess()):
                k.CloseHandle(job)
                return None
            _guard[:] = [gb, job]
            return gb
        except (AttributeError, OSError):
            return None


def out_of_memory(e):
    """what to tell the user when a step ran into the limit"""
    return (f"this step needs more memory than the PC has for it ({_guard[0] or limit_gb():.0f} GB of {memory()[0]:.0f}). Nothing is broken and the "
            "project is as it was: close other programs and build again. If it comes back, the track has a mesh far larger than a "
            f"track needs: hide it in the Surfaces step. ({str(e)[:160]})")


def cores():
    """logical cores this process may run on"""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = getattr(os, "process_cpu_count", os.cpu_count)() or os.cpu_count() or 2
    return max(n, 1)


def workers(each_gb=0.5, most=8):
    """how many jobs of each_gb GB may run at once: one core stays free for the desktop"""
    try:
        want = int(os.environ.get("H5TS_WORKERS") or 0)
    except ValueError:
        want = 0
    if want > 0:
        return want
    return int(max(1, min(most, cores() - 1, (memory()[1] - ROOM) / max(each_gb, 0.01))))


class _Counters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong), ("peak_set", ctypes.c_size_t), ("set", ctypes.c_size_t),
                ("q1", ctypes.c_size_t), ("q2", ctypes.c_size_t), ("q3", ctypes.c_size_t), ("q4", ctypes.c_size_t),
                ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t)]


def own_gb():
    """GB of memory this process has asked Windows for (what the limit of guard() counts); 0 where that can't be read"""
    try:
        k, c = ctypes.WinDLL("kernel32"), _Counters()
        c.cb = ctypes.sizeof(c)
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        return c.pagefile / GB if k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb) else 0.0
    except (AttributeError, OSError):
        return 0.0


def spare_gb():
    """GB a build step may still take: what is free on the PC less ROOM, and what is left under the limit of guard() less 1 GB for the
    studio's own window (it lives in the same process)"""
    free = memory()[1] - ROOM
    return min(free, _guard[0] - own_gb() - 1.0) if _guard[1] is not None else free


class Tasks:
    """Work handed to other threads: run(fn, gb) starts it, finish() waits for all of it and raises the first error. Every job says how
    much memory it may need and starts only while the jobs that run have left that much of what was free when the first of them began
    (one always runs, so it can't stand still). Until 2026-12-24 a job only looked at what was free at the moment it started: eight
    pictures of 1 - 4 GB each all saw the same free memory and started together."""

    ALONE = 1e6               # "GB" of a job that must have the memory to itself

    def __init__(self, each_gb=0.5, most=8):
        self.n, self.each = workers(each_gb, most), each_gb
        self.pool = ThreadPoolExecutor(self.n, thread_name_prefix="studio") if self.n > 1 else None
        self.jobs, self.running, self.cond, self.failed = [], 0, threading.Condition(), False
        self.held, self.budget, self.most_held = 0.0, 0.0, 0.0

    def _go(self, fn, gb):
        try:
            self._once(fn, gb)
        except MemoryError:                       # too many at once after all: once more, with nothing else running beside it
            if gb >= self.ALONE:
                raise
            self._once(fn, self.ALONE)

    def _once(self, fn, gb):
        with self.cond:
            while self.running and (self.held + gb > self.budget or memory()[1] < ROOM / 2 + min(gb, 8.0) / 4):
                self.cond.wait(0.2)
            if not self.running:
                self.budget = max(spare_gb(), 0.0)
            self.running += 1
            self.held += gb
            self.most_held = max(self.most_held, self.held)
        try:
            if not self.failed:
                fn()
        except BaseException as e:
            if gb >= self.ALONE or not isinstance(e, MemoryError):
                self.failed = True
            raise
        finally:
            with self.cond:
                self.running -= 1
                self.held -= gb
                self.cond.notify_all()

    def run(self, fn, gb=None):
        if self.pool is None:
            fn()
        else:
            self.jobs.append(self.pool.submit(self._go, fn, self.each if gb is None else float(gb)))

    def finish(self):
        jobs, self.jobs = self.jobs, []
        try:
            for j in jobs:
                j.result()
        finally:
            self.stop()

    def stop(self):
        """what has not started yet is dropped; what runs is waited for"""
        self.failed = True
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None


class Background:
    """with Background(): the studio's whole process runs below normal priority, and the PC doesn't go to sleep in the middle of a build"""
    BELOW, NORMAL, SYSTEM_ON, KEEP = 0x4000, 0x20, 0x1, 0x80000000

    def _set(self, prio, state):
        try:
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = ctypes.c_void_p
            k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
            k.SetThreadExecutionState.argtypes = [ctypes.c_ulong]
            if prio:
                k.SetPriorityClass(k.GetCurrentProcess(), prio)
            k.SetThreadExecutionState(state)
        except (AttributeError, OSError):
            pass

    def __enter__(self):
        with _lock:
            _busy[0] += 1
            self._set(self.BELOW if _busy[0] == 1 else 0, self.KEEP | self.SYSTEM_ON)
        return self

    def __exit__(self, *_):
        with _lock:
            _busy[0] -= 1
            self._set(self.NORMAL if not _busy[0] else 0, self.KEEP)
