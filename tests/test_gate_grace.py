#!/usr/bin/env python3
"""Unit tests of the busy-flag extensions of 2026-11-25 (gate.py, shim/hostflag.c; both default off):
  grace  (KIT_GATE_GRACE_US): the drafter counts the host as busy until <grace> after the flag last dropped, from the
         drop time the flag's WRITER publishes (gate offset 192), not from when the drafter happened to look;
  hybrid (KIT_SHIM_MODE=hybrid + gate.PreRaise + KIT_GATE_PRE=1): the host's front end raises the flag before the GPU work,
         the shim acknowledges that at its next up edge and lowers the flag when the work is really done.
Part 1 runs WITHOUT KIT_GATE_EXT and checks that the old code paths are untouched (sizes, bytes written, clock calls,
refusal of half-configured runs); part 2 sets KIT_GATE_EXT=1 and tests the mechanisms.
No GPU, no CUDA, no torch. The shim's flag logic is the real C code, built here with -DKIT_SHIM_TEST (no interposition,
fake clock, gate files in a temp directory) and driven through ctypes; skipped if no C compiler is found.
Clocks: Python's time module inside gate.py is replaced by a fake one, and the shim's clock is set to the same value.

  python3 tests/test_gate_grace.py          (exit 1 on a failed check)"""
import ctypes
import mmap
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
for k in ("KIT_GATE_GRACE_US", "KIT_GATE_PRE", "KIT_GATE_PRE_KEY", "KIT_SHIM_KEY", "KIT_SHIM_MODE", "KIT_GATE_EXT"):
    os.environ.pop(k, None)
import gate  # noqa: E402

TMP = tempfile.mkdtemp(prefix="kitgate-")
gate.SHM_DIR = TMP
FAILS = []


def check(cond, what):
    print(("ok    " if cond else "FAIL  ") + what)
    if not cond:
        FAILS.append(what)


class Clock:
    """Stands in for the time module inside gate.py (monotonic == perf_counter, as on Linux) and the shim's clock."""
    def __init__(self):
        self.t = 100.0
        self.libs = []
        self.calls = 0

    def monotonic(self):
        self.calls += 1
        return self.t

    perf_counter = monotonic

    def to(self, t):
        self.t = t
        for lib in self.libs:
            lib.kit_test_clock(ctypes.c_double(t))


CLK = Clock()
gate.time = CLK


def reader(key, grace_us=0, pre=False):
    os.environ.pop("KIT_GATE_GRACE_US", None)
    os.environ.pop("KIT_GATE_PRE", None)
    if grace_us:
        os.environ["KIT_GATE_GRACE_US"] = str(grace_us)
    if pre:
        os.environ["KIT_GATE_PRE"] = "1"
    try:
        return gate.Gate(key)
    finally:
        os.environ.pop("KIT_GATE_GRACE_US", None)
        os.environ.pop("KIT_GATE_PRE", None)


# --- the OLD code, verbatim in what it reads / writes (gate.py and shim/hostflag.c before the extension) ---
class OldGate:
    def __init__(self, key):
        fd = os.open(f"{TMP}/kit-gate-{key}", os.O_RDWR | os.O_CREAT, 0o600)
        if os.fstat(fd).st_size < 104:
            os.ftruncate(fd, 104)
        self.m = mmap.mmap(fd, 104)

    def set(self, busy):
        struct.pack_into("<Bd", self.m, 0, 1 if busy else 0, CLK.monotonic())

    def busy(self):
        b, ts = struct.unpack_from("<Bd", self.m, 0)
        return b == 1 and CLK.monotonic() - ts < gate.STALE


def size(key):
    return os.path.getsize(f"{TMP}/kit-gate-{key}")


# ======================================================================================================================
print("=== part 1: WITHOUT KIT_GATE_EXT (the old code paths)")
g = gate.Gate("plain")
check(size("plain") == 104 and len(g.m) == 104, "Gate maps and creates the old 104 bytes")
check("set" not in g.__dict__ and "busy" not in g.__dict__ and not g._ext,
      "set() / busy() are the class's old methods (no per-instance override)")
fb = open(f"{TMP}/kit-gate-plain", "rb").read()
CLK.to(150.0); c0 = CLK.calls
g.set(1)
c1 = CLK.calls
CLK.to(150.001); g.set(0)
c2 = CLK.calls
fa = open(f"{TMP}/kit-gate-plain", "rb").read()
diff = [i for i in range(len(fa)) if fa[i] != fb[i]]
check(c1 - c0 == 1 and c2 - c1 == 1, "set() reads the clock once per call, as before")
check(len(fa) == 104 and all(i < 9 for i in diff), "set() writes only bytes 0..8 (byte + timestamp), file stays 104 bytes")
check(g.m[0] == 0 and struct.unpack_from("<d", g.m, 1)[0] == 150.001, "set(0): byte 0, timestamp of the call")
c0 = CLK.calls
g.busy(); g.set(1); g.busy()
check(CLK.calls - c0 == 2, "busy(): one clock read only when the byte is up, as before")
check(gate.pre_from_env() is None, "KIT_GATE_PRE_KEY unset: hostsvc gets no PreRaise (inert)")
for var, val, fn in (("KIT_GATE_GRACE_US", "200", lambda: gate.Gate("half")), ("KIT_GATE_PRE", "1", lambda: gate.Gate("half")),
                     ("KIT_GATE_PRE_KEY", "half", gate.pre_from_env), (None, None, lambda: gate.PreRaise("half"))):
    if var:
        os.environ[var] = val
    try:
        fn()
        ok = False
    except SystemExit as e:
        ok = "KIT_GATE_EXT" in str(e)
    if var:
        os.environ.pop(var)
    check(ok, "refused without KIT_GATE_EXT: %s" % (var or "PreRaise()"))
check(not os.path.exists(f"{TMP}/kit-gate-half") or size("half") <= 104, "a refused start did not grow any file")

# old writer + new reader, new writer + old reader (both without the extension): identical answers
ow = OldGate("ow")
nr, orr = gate.Gate("ow"), OldGate("ow")
rnd, agree = random.Random(1), 0
t = 200.0
for i in range(2000):
    t += rnd.choice([1e-6, 5e-5, 2e-4, 1e-3, 0.3])
    CLK.to(t)
    if rnd.random() < 0.2:
        ow.set(rnd.random() < 0.5)
    agree += nr.busy() == orr.busy()
check(agree == 2000 and size("ow") == 104, "old writer: new reader == old reader on 2000 random steps, file stays 104")
nw, orr2, nr2 = gate.Gate("nw"), OldGate("nw"), gate.Gate("nw")
agree = 0
for i in range(2000):
    t += rnd.choice([1e-6, 5e-5, 2e-4, 1e-3, 0.3])
    CLK.to(t)
    if rnd.random() < 0.3:
        nw.set(rnd.random() < 0.5)
    agree += orr2.busy() == nr2.busy()
check(agree == 2000, "new writer: old reader == new reader on 2000 random steps")

# ======================================================================================================================
print("=== part 2: WITH KIT_GATE_EXT=1")
os.environ["KIT_GATE_EXT"] = "1"
print("--- interoperation")
os.environ.pop("KIT_GATE_GRACE_US", None)
g = gate.Gate("plainx")
check(size("plainx") == 256 and "set" in g.__dict__ and "busy" not in g.__dict__,
      "extension, no reader option: 256 bytes, set() publishes, busy() is still the old test")
ow = OldGate("owx")
nrg, orr = reader("owx", grace_us=300), OldGate("owx")
check(size("owx") == 256, "an extension reader grows an old writer's 104-byte file to 256; old mappings stay valid")
agree_g, state, last_up = 0, 0, None
for i in range(2000):
    t += rnd.choice([1e-6, 5e-5, 2e-4, 1e-3, 0.3])
    CLK.to(t)
    if rnd.random() < 0.2:
        state ^= 1
        ow.set(state)
    if state:
        last_up = t
    # with grace and an OLD writer (no published drop time) the reader counts from the last time it SAW the flag up
    exp = orr.busy() or (last_up is not None and t < nrg._seen + 300e-6 and nrg._seen > 0)
    agree_g += nrg.busy() == exp
check(agree_g == 2000, "old writer: grace falls back to the reader's own last sighting")
nw, orr2 = gate.Gate("nwx"), OldGate("nwx")
fb = bytes(nw.m[:104])
agree = 0
for i in range(2000):
    t += rnd.choice([1e-6, 5e-5, 2e-4, 1e-3, 0.3])
    CLK.to(t)
    if rnd.random() < 0.3:
        nw.set(rnd.random() < 0.5)            # repeated set(0) / set(1) as the Triton hook does
    agree += orr2.busy() == (nw.m[0] == 1 and t - struct.unpack_from("<d", nw.m, 1)[0] < gate.STALE)
check(agree == 2000, "extension writer: the old reader sees exactly the byte + timestamp")

# the hook publishes the drop time only on a real 1 -> 0 transition (Triton's hook calls set(0) repeatedly)
w = gate.Gate("drop")
CLK.to(300.0); w.set(1)
CLK.to(300.001); w.set(0)
CLK.to(300.005); w.set(0)
td = struct.unpack_from("<d", w.m, gate.OFF_DROP)[0]
check(td == 300.001, "hook: t_drop = time of the 1 -> 0 transition, a repeated set(0) does not move it (%.6f)" % td)
check(w.m[gate.OFF_CAP_HOOK] == 1, "hook: caps byte says it publishes the drop time")

# ======================================================================================================================
print("--- grace, Python hook as the writer")
for grace_us in (100, 300, 500):
    key = f"g{grace_us}"
    w, r = gate.Gate(key), reader(key, grace_us=grace_us)
    t_up, t_drop = 400.0, 400.002
    CLK.to(t_up); w.set(1)
    CLK.to(t_drop); w.set(0)
    # the reader looks for the first time only after the drop, at arbitrary times
    pts = sorted([t_drop + rnd.uniform(0, 2 * grace_us * 1e-6) for _ in range(200)])
    bad = 0
    for p in pts:
        CLK.to(p)
        bad += r.busy() != (p < t_drop + grace_us * 1e-6)
    CLK.to(t_drop + grace_us * 1e-6 - 1e-9)
    edge_in = r.busy()
    CLK.to(t_drop + grace_us * 1e-6)
    edge_out = r.busy()
    check(bad == 0 and edge_in and not edge_out,
          f"grace {grace_us} us: a reader that never saw the flag up reports busy until exactly t_drop + grace")

# accounting: spinning through a grace window adds ~grace to gracew, once to gracen
key = "gacc"
w, r = gate.Gate(key), reader(key, grace_us=300)
CLK.to(500.0); w.set(1)
CLK.to(500.001); w.set(0)
t = 500.001
while r.busy():
    t += 1e-6
    CLK.to(t)
check(abs(r.acc["grace"][0] - 300e-6) < 2e-6 and r.acc["grace"][1] == 1,
      "grace accounting: held %.1f us in %d hold(s)" % (r.acc["grace"][0] * 1e6, r.acc["grace"][1]))
st = r.ext_stat()
try:
    parsed = {k: float(v) for k, v in (x.split("=") for x in st.split())}
    check(set(parsed) == {"gracew", "gracen", "prew", "pren"}, "ext_stat: key=float fields as ablate_report.py parses them")
except ValueError:
    check(False, "ext_stat parses as key=float")
# a flag that is still up is busy whatever the grace; a stale flag is not
CLK.to(600.0); w.set(1)
CLK.to(600.0 + gate.STALE + 0.01)
check(not r.busy(), "a stale flag (writer died while up) is not busy, grace or not")


# ======================================================================================================================
def build_shim():
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return None
    out = os.path.join(TMP, "libhostflag_test.so")
    r = subprocess.run([cc, "-O2", "-fPIC", "-shared", "-DKIT_SHIM_TEST", "-o", out, os.path.join(ROOT, "shim", "hostflag.c")],
                       capture_output=True, text=True)
    if r.returncode:
        print(r.stderr)
        return None
    return out


def shim(lib_path, key, mode, ext=True):
    """A fresh instance of the shim (its own globals: one copy of the library per instance)."""
    p = os.path.join(TMP, f"lib-{key}-{mode}.so")
    shutil.copy(lib_path, p)
    e0 = os.environ.pop("KIT_GATE_EXT", None)
    if ext:
        os.environ["KIT_GATE_EXT"] = "1"
    lib = ctypes.CDLL(p)
    lib.kit_test_clock.argtypes = [ctypes.c_double]
    os.environ.update(KIT_SHM_DIR=TMP, KIT_SHIM_KEY=key, KIT_SHIM_MODE=mode)
    lib.kit_test_clock(ctypes.c_double(CLK.t))
    lib.kit_test_sync()                       # first call: init (maps the file, reads the mode); flag is down
    for k in ("KIT_SHIM_KEY", "KIT_SHIM_MODE", "KIT_GATE_EXT"):
        os.environ.pop(k, None)
    if e0 is not None:
        os.environ["KIT_GATE_EXT"] = e0
    CLK.libs.append(lib)
    return lib


LIB = build_shim()
if LIB is None:
    print("SKIP  shim tests: no C compiler / test build failed")
else:
    print("--- shim WITHOUT KIT_GATE_EXT: the old 192-byte mapping and the old stores")
    for mode in ("drive", "observe"):
        key = "old" + mode
        s = shim(LIB, key, mode, ext=False)
        check(size(key) == 192, f"shim {mode}: creates / maps the old 192 bytes")
        CLK.to(1000.0); s.kit_test_launch()
        CLK.to(1000.0002); s.kit_test_launch()
        CLK.to(1000.0010); s.kit_test_sync()
        m = open(f"{TMP}/kit-gate-{key}", "rb").read()
        up, t_up, t_dn, nl, ne, secs = m[104], *struct.unpack_from("<dd", m, 112), *struct.unpack_from("<QQd", m, 128)
        exp0 = (0, 1000.0010) if mode == "drive" else (0, 0.0)
        check(len(m) == 192 and (m[0], struct.unpack_from("<d", m, 1)[0]) == exp0 and up == 0 and t_up == 1000.0
              and t_dn == 1000.0010 and nl == 2 and ne == 1 and abs(secs - 0.001) < 1e-12 and m[9:104] == bytes(95),
              f"shim {mode}: exactly the old stores (byte/ts {'driven' if mode == 'drive' else 'untouched'}, statistics "
              f"104..191), nothing else, file still 192 bytes")
    p = os.path.join(TMP, "lib-hybrid-noext.so")
    shutil.copy(LIB, p)
    env = {k: v for k, v in os.environ.items() if k != "KIT_GATE_EXT"}
    env.update(KIT_SHIM_MODE="hybrid", KIT_SHIM_KEY="noext", KIT_SHM_DIR=TMP)
    r = subprocess.run([sys.executable, "-c", "import ctypes, sys; ctypes.CDLL(sys.argv[1]); print('loaded')", p],
                       env=env, capture_output=True, text=True)
    check(r.returncode == 2 and "KIT_GATE_EXT" in r.stderr and "loaded" not in r.stdout,
          "shim: KIT_SHIM_MODE=hybrid without KIT_GATE_EXT stops the process at load (exit %d)" % r.returncode)
    env["KIT_SHIM_MODE"] = "drive"
    r = subprocess.run([sys.executable, "-c", "import ctypes, sys; ctypes.CDLL(sys.argv[1]); print('loaded')", p],
                       env=env, capture_output=True, text=True)
    check(r.returncode == 0 and "loaded" in r.stdout, "shim: drive without KIT_GATE_EXT loads normally")

    print("--- grace, shim (drive) as the writer")
    s = shim(LIB, "sd", "drive")
    r, old = reader("sd", grace_us=200), OldGate("sd")
    m = r.m
    check(m[gate.OFF_CAP_SHIM] == 1, "shim drive: caps byte 1 (publishes the drop time)")
    CLK.to(700.0); s.kit_test_launch()
    check(r.busy() and old.busy(), "shim drive: flag up at the first launch (old reader too)")
    CLK.to(700.0004); s.kit_test_launch()     # more launches of the same batch: no edge
    CLK.to(700.0009); s.kit_test_sync()
    td = struct.unpack_from("<d", m, gate.OFF_DROP)[0]
    check(abs(td - 700.0009) < 1e-9, "shim drive: t_drop published at the sync return")
    CLK.to(700.0009 + 150e-6)
    check(r.busy() and not old.busy(), "shim drive: within grace the new reader says busy, the old one does not")
    CLK.to(700.0009 + 200e-6)
    check(not r.busy(), "shim drive: free exactly grace after the drop")

    print("--- hybrid: shim (hybrid) + front end PreRaise + reader with KIT_GATE_PRE=1")
    s = shim(LIB, "hy", "hybrid")
    fe = gate.PreRaise("hy", lead=300e-6, timeout=0.005)
    r, rg, old = reader("hy", pre=True), reader("hy", pre=True, grace_us=200), OldGate("hy")
    check(r.m[gate.OFF_CAP_SHIM] == 3 and r.m[gate.OFF_CAP_PRE] == 1, "hybrid: caps (shim 3 = drop time + acks, front end 1)")
    check(not r.busy(), "hybrid: idle at start")

    def run(events, probes):
        """events: [(t, 'pre'|'launch'|'sync')]; probes: [(t, expected busy of r)] -> number of mismatches."""
        allx = sorted([(t, 0, e) for t, e in events] + [(t, 1, x) for t, x in probes], key=lambda z: (z[0], z[1]))
        bad = []
        for t, kind, x in allx:
            CLK.to(t)
            if kind == 0:
                {"pre": fe.raise_, "launch": s.kit_test_launch, "sync": s.kit_test_sync}[x]()
            elif r.busy() != x:
                bad.append((round(t, 7), x))
        return bad

    # (a) pre-raise -> GPU up -> GPU down: flag up from the pre-raise to the true end
    T = 800.0
    ev = [(T, "pre"), (T + 0.0003, "launch"), (T + 0.0004, "launch"), (T + 0.0012, "sync")]
    pr = [(T - 1e-6, False)] + [(T + k * 1e-5, True) for k in range(120)] + [(T + 0.0012 + 1e-9, False), (T + 0.002, False)]
    bad = run(ev, pr)
    check(not bad, "hybrid (a) pre-raise -> GPU up -> GPU down: up from the pre-raise to the true end %s" % (bad or ""))
    seq, ack = struct.unpack_from("<QQ", r.m, gate.OFF_PRE + 8)
    check(seq == ack == 1, "hybrid (a) the up edge acknowledged the pre-raise (seq %d ack %d)" % (seq, ack))
    check(not old.busy() and struct.unpack_from("<d", r.m, gate.OFF_DROP)[0] == T + 0.0012,
          "hybrid (a) the old reader sees the shim's own flag (down), t_drop = the true end")

    # (b) pre-raise while the previous batch is still on the GPU; its drop comes after the pre-raise: stay up
    T = 810.0
    ev = [(T, "launch"), (T + 0.0005, "pre"), (T + 0.001, "sync"), (T + 0.0011, "launch"), (T + 0.002, "sync")]
    pr = [(T + k * 1e-5, True) for k in range(200)] + [(T + 0.002 + 1e-9, False)]
    bad = run(ev, pr)
    check(not bad, "hybrid (b) pre-raise during the previous batch survives its drop, ends with the next batch %s" % (bad or ""))
    # (b') same, but the announced batch never reaches the GPU: up until time-out after the previous batch's drop
    T = 820.0
    ev = [(T, "launch"), (T + 0.0005, "pre"), (T + 0.001, "sync")]
    pr = [(T + 0.001 + 0.005 - 1e-9, True), (T + 0.001 + 0.005, False)]
    bad = run(ev, pr)
    check(not bad, "hybrid (b') ... and with no GPU work following it times out 5 ms after that drop %s" % (bad or ""))

    # (c) pre-raise with no GPU work following: drops at the time-out; with grace, grace later
    T = 830.0
    ev = [(T, "pre")]
    pr = [(T + 0.001, True), (T + 0.005 - 1e-9, True), (T + 0.005, False)]
    bad = run(ev, pr)
    CLK.to(T + 0.005 + 100e-6)
    gin = rg.busy()
    CLK.to(T + 0.005 + 200e-6)
    gout = rg.busy()
    check(not bad and gin and not gout, "hybrid (c) lone pre-raise drops at t_pre + time-out (grace: + grace) %s" % (bad or ""))

    # (d) back-to-back requests through a single-threaded front end without a window: P1, GPU, P2 (read after the reply)
    T = 840.0
    ev, pr = [], []
    for k in range(5):
        t0 = T + k * 0.001                    # request k is read at t0; its batch runs t0+20us .. t0+950us
        ev += [(t0, "pre"), (t0 + 20e-6, "launch"), (t0 + 950e-6, "sync")]
        pr += [(t0 + x * 1e-6, True) for x in range(0, 950, 10)] + [(t0 + 975e-6, False)]
    bad = run(ev, pr)
    check(not bad, "hybrid (d) back-to-back: up over each request, down only in the 50 us gap between reply and next read %s"
          % (bad or ""))
    # the same with grace 200 us: the gap is closed
    CLK.to(T + 0.005 + 0.001)
    rg2 = reader("hy", pre=True, grace_us=200)
    T = 850.0
    bad = []
    for k in range(5):
        t0 = T + k * 0.001
        for t, e in ((t0, "pre"), (t0 + 20e-6, "launch"), (t0 + 950e-6, "sync")):
            CLK.to(t)
            {"pre": fe.raise_, "launch": s.kit_test_launch, "sync": s.kit_test_sync}[e]()
            CLK.to(t + 1e-7)
            if not rg2.busy():
                bad.append(round(t, 6))
        CLK.to(t0 + 975e-6)
        if not rg2.busy():
            bad.append(round(t0 + 975e-6, 6))
    check(not bad, "hybrid (d) + grace 200 us: no instant between back-to-back requests looks idle %s" % (bad or ""))
    # pre-raise accounting: time held only by the pre-raise between P and the up edge
    check(r.acc["pre"][1] >= 1, "hybrid: pre-raise holds counted (%d, %.1f us spun)" % (r.acc["pre"][1], r.acc["pre"][0] * 1e6))

    # (e) the reader reads the pre-raise words before the byte: a consumed pre-raise is never seen with the byte low
    T = 860.0
    CLK.to(T); fe.raise_()
    m = r.m
    seq, ack = struct.unpack_from("<QQ", m, gate.OFF_PRE + 8)
    # simulate the shim's two stores in order (byte up, then ack) with the reader looking between them: still busy
    struct.pack_into("<Bd", m, 0, 1, T)
    check(r.busy(), "hybrid (e) byte up, ack not yet written: busy")
    struct.pack_into("<Q", m, gate.OFF_PRE + 16, seq)
    check(r.busy(), "hybrid (e) byte up, ack written: busy")
    s.kit_test_launch()                       # the shim's own state catches up (already up: no edge)
    CLK.to(T + 0.0001); s.kit_test_sync()

    print("--- front end rule (PreRaise.on_pending): once per batch, at arrival / lead before the window closes")
    fe2 = gate.PreRaise("fe", lead=300e-6, timeout=0.005)
    CLK.to(900.0)
    n0 = fe2.n
    fe2.on_pending(900.0, 0.0)
    fe2.on_pending(900.0, 0.0)
    check(fe2.n == n0 + 1, "no window: raised once at arrival")
    seen = []
    for k in range(0, 1001, 50):              # window 1 ms from t_first = 901.0, polled every 50 us
        CLK.to(901.0 + k * 1e-6)
        n = fe2.n
        fe2.on_pending(901.0, 0.001)
        if fe2.n > n:
            seen.append(k)
    check(seen == [700], "window 1 ms, lead 300 us: raised once, 700 us after the window opened (%s)" % seen)
    CLK.to(901.0012)
    fe2.on_pending(901.0011, 0.0)             # overflow: the next batch starts at once
    check(fe2.n == n0 + 3, "the next batch (new oldest request) is raised again")
    fe3 = gate.PreRaise("fe3", lead=0.004, timeout=0.001)
    check(abs(fe3.timeout - 0.006) < 1e-12, "time-out is at least lead + 2 ms")

shutil.rmtree(TMP, ignore_errors=True)
print("\n%d failed" % len(FAILS) if FAILS else "\nall passed")
sys.exit(1 if FAILS else 0)
