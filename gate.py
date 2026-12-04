"""Host-busy flag shared through /dev/shm (scheme "gate": the host says when it has work, the drafter yields).

  KIT_GATE_KEY=<name>   host (hostsvc.py): sets the flag just before it launches a batch and clears it when its
                        queue is empty.  drafter (draftsrv2.py --gate): checks the flag before every short segment
                        of a round and waits while it is set.
The flag is one byte + a timestamp; a flag older than STALE seconds is ignored (host died / stuck).
Next to the flag the host also publishes three slow load signals (publish()/load()): its duty cycle (share of
wall time spent executing batches, ~1 s horizon), its mean batch size, and -- if KIT_SLO_MS is set -- the share
of its recent requests that took longer than that. A drafter with several fallback partitions (draftsrv2.py,
KIT_GATE_FALLBACK_SMS=14,20,28) picks the partition from them.
Category: "host provides information" (two lines in the host's serving loop); with the LD_PRELOAD shim
(shim/hostflag.c) the flag comes from the host's CUDA launches and the host is untouched.

Layout of /dev/shm/kit-gate-<key> (little endian; the file is grown, never shrunk, by whoever opens it):
EVERYTHING BELOW 192 IS THE OLD LAYOUT. The extension (bytes 192..255, the grace and the pre-raise) exists only with
KIT_GATE_EXT=1 (mech/gate/mode.sh sets it for host AND drafter with grace= or shim=hybrid): without it Gate maps the old
104 bytes, set() / busy() are the old code, and KIT_GATE_GRACE_US / KIT_GATE_PRE / KIT_GATE_PRE_KEY are refused.
    0 u8 busy   1 f64 its time (monotonic s)   12 u8 executing   16 f64 duty / batch / viol   40 f64 queue
   48 f64 slack / p99   64 i64 forced level   72 f64 notice start / duration   88 f64 window   96 f64 idle since
  104..191 the preload shim's own statistics (shim/hostflag.c)
  192..255 (2026-11-25, both mechanisms default off; old readers / writers never touch these bytes):
  192 f64 t_drop   monotonic time of the last 1 -> 0 transition of the busy byte, written BEFORE the byte is lowered by
                   whoever drives it (Gate.set(0) = the Python hook, or the shim with KIT_SHIM_MODE=drive|hybrid)
  200 f64 t_pre    the host front end's latest pre-raise (PreRaise.raise_, monotonic s)
  208 u64 pre_seq  number of pre-raises so far (written after t_pre)
  216 u64 pre_ack  the shim (KIT_SHIM_MODE=hybrid) copies pre_seq here at each up edge (first launch after a sync)
  224 f64 pre_to   pre-raise time-out (s), published by the front end
  232 u8  caps of the Python hook (1 = publishes t_drop)   233 u8 caps of the shim (1 = publishes t_drop, 2 = consumes
               pre-raises)   234 u8 caps of the front end (1 = pre-raises)   235..255 reserved
Reader options (drafter; environment; need KIT_GATE_EXT=1; both default off, and then busy() is exactly the old test):
  KIT_GATE_GRACE_US=<us>  the host counts as busy until <us> after the flag was last up: max(t_drop, the last time this
                          reader saw it up, the end of an expired pre-raise) + grace (Berth's 0.5 ms "grace").
  KIT_GATE_PRE=1          also OR in the front end's pre-raise ("hybrid"): it is up while pre_seq != pre_ack and
                          now < max(t_pre, t_drop) + pre_to, i.e. from the pre-raise until the shim's next up edge (from
                          then on the GPU flag itself covers the batch, and the shim lowers it when the work is really
                          done); a pre-raise that arrives while the GPU is still busy with the previous batch survives
                          that batch's drop (its time-out restarts at the drop); one never followed by GPU work dies at the
                          time-out. The pre-raise never lowers anything.
"""
import collections
import math
import mmap
import os
import struct
import time

STALE = 0.25
SHM_DIR = "/dev/shm"          # tests point this elsewhere
SIZE_OLD, SIZE = 104, 256      # bytes mapped without / with KIT_GATE_EXT (the file only ever grows)
OFF_DROP, OFF_PRE = 192, 200  # t_drop; t_pre, pre_seq, pre_ack, pre_to ("<dQQd" at 200)
OFF_CAP_HOOK, OFF_CAP_SHIM, OFF_CAP_PRE = 232, 233, 234
PRE_TIMEOUT = 0.005           # default pre-raise time-out (s)
_POLL = 1e-4                  # two busy() calls closer than this count as one continuous wait (grace / pre accounting)


def _open(key, size=SIZE):
    fd = os.open(f"{SHM_DIR}/kit-gate-{key}", os.O_RDWR | os.O_CREAT, 0o600)
    if os.fstat(fd).st_size < size:
        os.ftruncate(fd, size)
    return mmap.mmap(fd, size)


def ext_on():
    return os.environ.get("KIT_GATE_EXT", "") not in ("", "0")


def _refuse_half_config():
    """The extension's options without KIT_GATE_EXT would silently measure the old behaviour: stop instead."""
    bad = [k for k in ("KIT_GATE_GRACE_US", "KIT_GATE_PRE", "KIT_GATE_PRE_KEY") if os.environ.get(k, "") not in ("", "0")]
    if bad and not ext_on():
        raise SystemExit(f"gate.py: {', '.join(bad)} set without KIT_GATE_EXT=1 (the busy-flag extension is off): refusing "
                         f"to start (use mech/gate/mode.sh grace= / shim=hybrid, which set both)")


class Gate:
    def __init__(self, key):
        _refuse_half_config()
        self._ext = False                 # a reader option (grace / pre-raise) is on: draftsrv2.py adds STAT fields
        if not ext_on():                  # ---- the old code, unchanged ----
            path = f"{SHM_DIR}/kit-gate-{key}"
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            if os.fstat(fd).st_size < 104:
                os.ftruncate(fd, 104)
            self.m = mmap.mmap(fd, 104)
        else:                             # ---- KIT_GATE_EXT=1: 256 bytes, set() publishes the drop time ----
            self.m = _open(key)
            self.set = self._set_ext
            self._cap = False
            # reader options (see the module docstring); with neither set busy() stays the old one-line test
            self.grace = float(os.environ.get("KIT_GATE_GRACE_US", "0") or 0) / 1e6
            self.pre = os.environ.get("KIT_GATE_PRE", "") not in ("", "0")
            self._ext = self.grace > 0.0 or self.pre
            if self._ext:
                self.busy = self._busy_ext
            self._seen = 0.0                                      # last time this reader saw the flag up (monotonic)
            self._why, self._prev = None, 0.0                     # reason of the previous busy() answer, its time
            self.acc = {"grace": [0.0, 0], "pre": [0.0, 0]}       # seconds held, times entered, per reason
        self.duty = self.batch = self.viol = 0.0
        self._last = None
        self.slo = float(os.environ.get("KIT_SLO_MS", "0") or 0) / 1e3
        self.win, self._n = collections.deque(maxlen=512), 0     # recent latencies, for the slack signal

    def set(self, busy):
        struct.pack_into("<Bd", self.m, 0, 1 if busy else 0, time.monotonic())

    def _set_ext(self, busy):
        """set() with KIT_GATE_EXT: a real 1 -> 0 transition also publishes its time (written first, so that a reader
        that sees the byte low also sees it). Repeated set(0) calls (Triton's hook) do not move it."""
        if not busy and self.m[0] == 1:
            struct.pack_into("<d", self.m, OFF_DROP, time.monotonic())
            if not self._cap:
                self.m[OFF_CAP_HOOK], self._cap = 1, True
        struct.pack_into("<Bd", self.m, 0, 1 if busy else 0, time.monotonic())

    # --- advance notice: a host that batches dynamically knows, from the moment the first request
    # of a batch arrives, that it will start computing at most <batch delay> later, and about how long the batch
    # takes. It publishes that; the drafter then does not START a piece that would still be running at that time.
    def notice(self, t_start=None, dur=0.0):
        """Host: notice(t_start, expected batch seconds) with t_start on time.monotonic(); notice(0) clears.
        Drafter: notice() -> (t_start, expected seconds) or None when nothing is announced."""
        if t_start is None:
            ts, d = struct.unpack_from("<dd", self.m, 72)
            return (ts, d) if ts > 0.0 else None
        struct.pack_into("<dd", self.m, 72, float(t_start), float(dur))

    # --- what the drafter needs to choose the SIZE of its next piece: the host's batching window
    # (while nothing is announced, no host batch can start sooner than one window from now) and when the host last
    # went idle.
    def window(self, w=None):
        """Host: window(seconds) publishes its batching window. Drafter: window() -> seconds (0 = none / unknown)."""
        if w is None:
            return struct.unpack_from("<d", self.m, 88)[0]
        struct.pack_into("<d", self.m, 88, float(w))

    def idle_since(self, t=None):
        """Host: idle_since(time.monotonic()) when a batch ended with nothing pending. Drafter: idle_since()."""
        if t is None:
            return struct.unpack_from("<d", self.m, 96)[0]
        struct.pack_into("<d", self.m, 96, float(t))

    def executing(self, v=None):
        """Host: executing(1) just before a batch goes to the GPU, executing(0) right after it returns. Drafter:
        executing() -> bool. (The busy flag also covers the time a host WAITS with requests in hand; this byte is
        only for measuring how long both sides really run on the GPU at the same time.)"""
        if v is None:
            return self.m[12] == 1
        self.m[12] = 1 if v else 0

    def busy(self):
        b, ts = struct.unpack_from("<Bd", self.m, 0)
        return b == 1 and time.monotonic() - ts < STALE

    def _busy_ext(self):
        """busy() with KIT_GATE_GRACE_US and / or KIT_GATE_PRE. The pre-raise words are read BEFORE the busy byte: the
        shim raises the byte before it acknowledges the pre-raise, so a reader can never see the pre-raise consumed and
        the byte still low."""
        now = time.monotonic()
        t_drop, t_pre, seq, ack, to = struct.unpack_from("<ddQQd", self.m, OFF_DROP)
        b, ts = struct.unpack_from("<Bd", self.m, 0)
        why, end = None, max(self._seen, t_drop)
        if b == 1 and now - ts < STALE:
            self._seen, why = now, "up"
        elif self.pre and seq != ack and t_pre > 0.0:
            t_end = max(t_pre, t_drop) + (to if to > 0.0 else PRE_TIMEOUT)
            if now < t_end:
                self._seen, why = now, "pre"
            else:
                end = max(end, t_end)                 # expired, never followed by GPU work: the flag dropped at t_end
        if why is None and self.grace > 0.0 and now < end + self.grace:
            why = "grace"
        if why in self.acc:
            a = self.acc[why]
            if self._why == why and now - self._prev < _POLL:
                a[0] += now - self._prev              # spinning on it: count the time held
            elif self._why != why:
                a[1] += 1
        self._why, self._prev = why, now
        return why is not None

    def ext_stat(self):
        """Fields appended (at the end) to the drafter's STAT line when a reader option is on: seconds held only by the
        grace / only by a pre-raise, and how often each started holding."""
        return " gracew=%.4f gracen=%d prew=%.4f pren=%d" % (self.acc["grace"][0], self.acc["grace"][1],
                                                             self.acc["pre"][0], self.acc["pre"][1])

    def ext_info(self):
        """One line on who publishes what (from the caps bytes), for the drafter's log."""
        ch, cs, cp = self.m[OFF_CAP_HOOK], self.m[OFF_CAP_SHIM], self.m[OFF_CAP_PRE]
        seq, ack = struct.unpack_from("<QQ", self.m, OFF_PRE + 8)
        s = (f"reader grace {self.grace * 1e6:.0f} us, pre-raise {'on' if self.pre else 'off'}; drop time published by "
             f"hook {ch & 1} shim {cs & 1}; shim consumes pre-raises {(cs >> 1) & 1}; front end pre-raises {cp & 1} "
             f"(seq {seq}, ack {ack})")
        warn = []
        if self.grace > 0.0 and not (ch & 1 or cs & 1):
            warn.append("nobody publishes the drop time: grace counts from the last time THIS reader saw the flag up "
                        "(old shim binary? run shim/build.sh)")
        if self.pre and not (cs & 2):
            warn.append("no shim consumes pre-raises: each lasts its full time-out (KIT_SHIM_MODE=hybrid, new binary?)")
        if self.pre and not (cp & 1):
            warn.append("no front end pre-raises (KIT_GATE_PRE_KEY on the host?)")
        return s, warn


    # --- host side: slow load signals ---------------------------------------------------------------------
    def after_batch(self, t1, t2, lats):
        """One host batch ran from t1 to t2 (perf_counter); lats = server-side latencies of its requests (s)."""
        if self._last is not None:
            dt = max(t2 - self._last, 1e-6)
            a = 1.0 - math.exp(-dt / 1.0)                    # ~1 s horizon
            self.duty += a * (min(1.0, (t2 - t1) / dt) - self.duty)
            self.batch += a * (len(lats) - self.batch)
        self._last = t2
        if self.slo:
            for x in lats:                                    # ~1000-request horizon
                self.viol += 0.001 * ((1.0 if x > self.slo else 0.0) - self.viol)
        struct.pack_into("<ddd", self.m, 16, self.duty, self.batch, self.viol)
        if self.slo:
            # SLACK = 1 - (p99 of the last 512 requests) / (the latency the host wants to defend, KIT_SLO_MS):
            # the one number a control loop needs (Heracles' "latency slack"). Recomputed every 64 requests.
            self.win.extend(lats)
            self._n += len(lats)
            if self._n >= 64 and len(self.win) >= 128:
                self._n = 0
                p99 = sorted(self.win)[int(0.99 * len(self.win))]
                struct.pack_into("<dd", self.m, 48, 1.0 - p99 / self.slo, p99 * 1e3)

    def slack(self):
        """-> (latency slack of the host, its recent p99 in ms); (0, 0) until the host has published one."""
        return struct.unpack_from("<dd", self.m, 48)

    # --- external control of the drafter's fallback level (profiling; python gate.py force <key> <level>)
    def force(self, level=None):
        """Read (level is None) or set the forced fallback level: 0 = not forced, k >= 1 = ladder index k - 1,
        -1 = no fallback (wait for the host), -2 = ignore the host entirely (plain sharing)."""
        if level is None:
            return struct.unpack_from("<q", self.m, 64)[0]
        struct.pack_into("<q", self.m, 64, int(level))

    def set_queue(self, n):
        """Requests the host has in hand right now (the batch it is about to run + those still waiting): the
        instantaneous, lag-free load signal. 0 when idle."""
        struct.pack_into("<d", self.m, 40, float(n))

    # --- drafter side ---------------------------------------------------------------------------------------
    def load(self):
        """(duty cycle, mean batch size, share of requests over the SLO, requests in hand now) from the host."""
        return struct.unpack_from("<dddd", self.m, 16)


def from_env():
    key = os.environ.get("KIT_GATE_KEY")
    return Gate(key) if key else None


class PreRaise:
    """The host FRONT END's half of "hybrid" (gate option shim=hybrid; category "host provides information"): raise the
    drafter's busy flag BEFORE the host's GPU work starts. The preload shim (KIT_SHIM_MODE=hybrid) still raises the flag
    at the first launch and lowers it when the work is really done; a pre-raise only ever adds "busy":
      * it is a separate word pair (t_pre, pre_seq) that the reader ORs with the busy byte (KIT_GATE_PRE=1);
      * the shim acknowledges it (pre_ack = pre_seq) at its next up edge, from then on the GPU flag covers the batch;
      * a pre-raise made while the GPU is still busy with the PREVIOUS batch is not acknowledged by that batch (no new up
        edge), so it keeps the flag up across that batch's drop until the queued batch's own first launch;
      * a pre-raise never followed by GPU work (failed batch, dropped requests) expires pre_to after max(t_pre, t_drop).
    When to raise (on_pending, called on every pass of the serving loop while requests are waiting): without a batching
    window at once (the request reaches the GPU a moment later); with one, `lead` seconds before the window closes (the
    server knows when the batch starts; raising at arrival would hold the drafter off through the whole idle window).
    Once per batch (keyed by the oldest waiting request).
      KIT_GATE_PRE_KEY=<gate key>  KIT_GATE_PRE_LEAD_US (default 300)  KIT_GATE_PRE_TIMEOUT_MS (default 5, at least
      lead + 2 ms)."""

    def __init__(self, key, lead=300e-6, timeout=PRE_TIMEOUT):
        if not ext_on():
            raise SystemExit("gate.py: PreRaise (KIT_GATE_PRE_KEY) needs KIT_GATE_EXT=1: refusing to start")
        self.m = _open(key)
        self.lead = lead
        self.timeout = max(timeout, lead + 0.002)
        struct.pack_into("<d", self.m, OFF_PRE + 24, self.timeout)
        self.seq = struct.unpack_from("<Q", self.m, OFF_PRE + 8)[0]
        self.m[OFF_CAP_PRE] = 1
        self._for, self.n = None, 0

    def raise_(self):
        struct.pack_into("<d", self.m, OFF_PRE, time.monotonic())
        self.seq += 1
        struct.pack_into("<Q", self.m, OFF_PRE + 8, self.seq)
        self.n += 1

    def on_pending(self, t_first, window):
        """t_first: perf_counter time at which the oldest waiting request's batching window started (hostsvc: its
        t_in); window: how long the server holds that batch from t_first (0 = it starts as soon as the GPU is free)."""
        if t_first == self._for:
            return
        if window > 0.0 and time.perf_counter() < t_first + window - self.lead:
            return
        self._for = t_first
        self.raise_()


def pre_from_env():
    _refuse_half_config()
    key = os.environ.get("KIT_GATE_PRE_KEY")
    if not key:
        return None
    return PreRaise(key, float(os.environ.get("KIT_GATE_PRE_LEAD_US", "300") or 300) / 1e6,
                    float(os.environ.get("KIT_GATE_PRE_TIMEOUT_MS", "5") or 5) / 1e3)


class Ingress:
    """What the host's FRONT END knows (KIT_INGRESS_KEY, published by hostload.py = the load balancer / queue in
    front of the host): the monotonic send times of the last 32 requests and how many requests are outstanding
    (arrived, not answered). A burst is visible here within a few ms; the GPU-side busy flag needs 30-100 ms.
    Readers: a router over several cards and, optionally, the drafter."""
    N = 32

    def __init__(self, key):
        path = f"/dev/shm/kit-ingress-{key}"
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        size = 32 + 8 * self.N
        if os.fstat(fd).st_size < size:
            os.ftruncate(fd, size)
        self.m = mmap.mmap(fd, size)
        self.depth, self.i = 0, 0
        self.slo = float(os.environ.get("KIT_SLO_MS", "0") or 0) / 1e3
        self.win, self._n = collections.deque(maxlen=512), 0

    # --- front end -------------------------------------------------------------------------------------------
    def sent(self):
        self.depth += 1
        self.i += 1
        struct.pack_into("<d", self.m, 32 + 8 * (self.i % self.N), time.monotonic())
        struct.pack_into("<qq", self.m, 0, self.depth, self.i)

    def done(self, e2e=None):
        """A request was answered; e2e = its end-to-end latency in seconds as the front end saw it. With KIT_SLO_MS
        the front end also publishes the latency SLACK (1 - p99 of its last 512 requests / the bound): the server's
        own latency misses the time a request waits in the socket while a batch runs, the front end's does not."""
        self.depth -= 1
        struct.pack_into("<q", self.m, 0, self.depth)
        if self.slo and e2e is not None:
            self.win.append(e2e)
            self._n += 1
            if self._n >= 64 and len(self.win) >= 128:
                self._n = 0
                p99 = sorted(self.win)[int(0.99 * len(self.win))]
                struct.pack_into("<dd", self.m, 16, 1.0 - p99 / self.slo, p99 * 1e3)

    def count(self):
        """Total number of requests the front end has sent so far (for a request-rate estimate)."""
        return struct.unpack_from("<qq", self.m, 0)[1]

    def slack(self):
        """-> (latency slack, recent p99 in ms) as measured by the front end; (0, 0) until published."""
        return struct.unpack_from("<dd", self.m, 16)

    # --- readers ---------------------------------------------------------------------------------------------
    def read(self, window=0.010):
        """-> (requests outstanding, arrivals within the last `window` seconds (capped at 32))."""
        depth, _ = struct.unpack_from("<qq", self.m, 0)
        ts = struct.unpack_from("<%dd" % self.N, self.m, 32)
        now = time.monotonic()
        return depth, sum(1 for t in ts if 0 < now - t <= window)


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 4 and sys.argv[1] == "force":
        Gate(sys.argv[2]).force(int(sys.argv[3]))
    else:
        raise SystemExit("usage: python gate.py force <key> <level>")
