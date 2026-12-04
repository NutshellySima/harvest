#!/usr/bin/env python3
"""Unit tests of the two-tier round scheduler (draftsrv2.py --tiers K1; the logic is tiers.py). No GPU, no torch: a
fake time model (first unit 2, later units 1, in ms) and a fake clock drive tiers.TierSched / tiers.select the way
SegServer.serve_tiers does (admission with the tier-1 backlog, step, switch, unit, ran). A socket-level test runs the
real SegServer.serve_tiers() (taken out of draftsrv2.py by its syntax tree, with a stand-in for torch and a fake
launch()) against a client that sends every stream's line separately on one socket, as drafter_bench.py does. Plus
syntax-tree checks that with the switch off draftsrv2.py never enters the new code.

  python3 tests/test_tiers.py          (exit 1 on a failed check)
"""
import ast
import contextlib
import math
import os
import selectors
import socket
import sys
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import tiers  # noqa: E402

FAIL = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL.append(msg)


T0, T1 = 2.0, 1.0                     # ms: first unit, later units (the fake model; predicted = actual)
BUCKETS = [1, 2, 4]                   # 4 streams per batch = the largest bucket: one client batch = one server batch


def t_unit(n, j):
    return T0 if j == 0 else T1


def t_first(B, k):
    return T0 + (k - 1) * T1


def run(arrivals, k1, units=6, kmin=1, slots=8, order="bfs", guard=0.0):
    """arrivals: [(arrival time, label, streams, absolute deadline, max units)]. Returns (unit order as '<label><j>',
    answers [(label, time, tokens, ok, n)], rejected labels, scheduler)."""
    clock, need = 0.0, max(kmin, k1)
    sch = tiers.TierSched(k1, units, need, t_unit, slots, order=order, guard=guard)
    arr = sorted(arrivals)
    pending, order, answers, rejected, label = [], [], [], [], {}
    while True:
        while arr and arr[0][0] <= clock:
            t, lab, n, dl, cap = arr.pop(0)
            pending += [(lab, "%s%d" % (lab, i), t, dl, cap) for i in range(n)]
        while pending and sch.has_free():
            act, pending, dropped = tiers.select(pending, clock + sch.backlog() + guard, need, BUCKETS, t_first)
            rejected += sorted(set(r[0] for r in dropped))
            if not act:
                break
            label[sch.admit(act, clock).id] = act[0][0]
        if not sch.inflight:
            if not arr:
                break
            clock = max(clock, arr[0][0])
            continue
        ans, Y = sch.step(clock)
        for X, rs, tok, _ in ans:
            ok = tok >= need and all(clock <= r[3] for r in rs)
            answers.append((label[X.id], clock, tok, ok, len(rs)))
        if Y is None:
            continue
        sch.switch(Y)
        order.append("%s%d" % (label[Y.id], Y.j))
        clock += t_unit(len(Y.reqs), Y.j)
        sch.ran(Y)
    return order, answers, rejected, sch


def test_three_equal():
    print("three batches, equal deadlines, K1 = 2, 6 units, plenty of time")
    arr = [(0.0, L, 4, 50.0, 1 << 30) for L in "ABC"]
    order, answers, rejected, sch = run(arr, k1=2)
    want = "A0 A1 B0 B1 C0 C1 A2 B2 C2 A3 B3 C3 A4 B4 C4 A5 B5 C5".split()
    check(order == want, "unit order %s" % " ".join(order))
    check(sorted((a[0], a[2], a[3]) for a in answers) == [("A", 6, True), ("B", 6, True), ("C", 6, True)],
          "every batch answered once, 6 tokens, ok: %s" % answers)
    check(not rejected, "nothing rejected")
    check(sch.st["t1u"] == 6 and sch.st["t2u"] == 12, "tier-1 units 6, tier-2 units 12 (%s)" % sch.st)
    check(sch.st["agt"] == 3 and sch.st["aeq"] == 0 and sch.st["alt"] == 0, "3 answers with more than K1 tokens")


def test_late_arrival():
    print("a batch admitted during tier 2 gets its tier 1 first")
    arr = [(0.0, "A", 4, 50.0, 1 << 30), (0.0, "B", 4, 50.0, 1 << 30), (6.5, "C", 4, 60.0, 1 << 30)]
    order, answers, rejected, _ = run(arr, k1=2)
    # A0 0-2, A1 2-3, B0 3-5, B1 5-6, A2 6-7 (C arrives at 6.5, admitted at the next decision, t = 7), C0, C1; then
    # breadth-first: B (2 tokens, deadline 50) before C (2 tokens, deadline 60) before A (3 tokens)
    want = "A0 A1 B0 B1 A2 C0 C1 B2 C2 A3 B3 C3".split()
    check(order[:len(want)] == want, "unit order starts %s" % " ".join(order[:len(want)]))
    check(all(a[3] and a[2] == 6 for a in answers) and len(answers) == 3, "all three answered with 6 tokens on time")


def test_no_overrun():
    print("a unit that would end after the deadline is not started")
    order, answers, _, _ = run([(0.0, "A", 4, 4.5, 1 << 30)], k1=2)
    # A0 0-2, A1 2-3, A2 3-4; A3 would end at 5 > 4.5
    check(order == ["A0", "A1", "A2"], "units run %s" % order)
    check(answers == [("A", 4.0, 3, True, 4)], "answered at t = 4 with 3 tokens, ok: %s" % answers)

    print("another batch's unit: a batch that could not get a unit after it is answered BEFORE it, on time")
    order, answers, _, _ = run([(0.0, "A", 4, 5.5, 1 << 30), (0.0, "B", 4, 50.0, 1 << 30)], k1=1)
    # A0 0-2, B0 2-4, A1 4-5 (fewest tokens, earliest deadline); next B1 (5-6): A could only run after it, 7 > 5.5
    check(order[:4] == ["A0", "B0", "A1", "B1"], "unit order starts %s" % " ".join(order[:4]))
    a = [x for x in answers if x[0] == "A"]
    check(a == [("A", 5.0, 2, True, 4)], "A answered at t = 5 (before B1), 2 tokens, ok: %s" % a)

    print("a round that cannot get K1 tokens after the tier-1 backlog is rejected at admission")
    # A admitted at 0 (deadline 50); B arrives at 0.1 with deadline 5: decided at t = 2 (after A0); A1 still owed (1),
    # B needs 2 tokens = 3 -> 6 > 5: rejected (without the backlog it would fit: 2 + 3 = 5)
    order, answers, rejected, _ = run([(0.0, "A", 4, 50.0, 1 << 30), (0.1, "B", 4, 5.0, 1 << 30)], k1=2)
    check(rejected == ["B"], "B rejected: %s" % rejected)
    check(not any(o.startswith("B") for o in order), "no unit of B was run")

    print("a request whose max-units cap is below the next unit is answered at its cap")
    order, answers, _, _ = run([(0.0, "A", 4, 50.0, 3)], k1=2)
    check(order == ["A0", "A1", "A2"] and answers == [("A", 4.0, 3, True, 4)], "cap 3: %s %s" % (order, answers))


def test_switches():
    print("snapshots / restores for four batches at once, K1 = 2, 6 units")
    _, answers, _, sch = run([(0.0, L, 4, 50.0, 1 << 30) for L in "ABCD"], k1=2)
    # tier 1: B0, C0, D0 each snapshot the previous batch (3); tier 2 (16 units): every unit restores its batch (16)
    # and snapshots the previous one unless that one has just finished all 6 units (before B5, C5, D5): 13
    check(sch.st["snap"] == 16 and sch.st["rest"] == 16 and sch.st["sw"] == 19,
          "snapshots 16, restores 16, switches 19 (%s)" % sch.st)
    check(len(answers) == 4 and all(a[3] and a[2] == 6 for a in answers), "all answered with 6 tokens")
    check(len(sch.free) == 8 and not sch.inflight and sch.live is None, "every slot is free again")


def test_edf_order():
    print("--tier-order edf: the earliest-deadline batch keeps going; switches only when batches arrive / finish")
    order, answers, _, sch = run([(0.0, L, 4, 50.0, 1 << 30) for L in "ABC"], k1=2, order="edf")
    want = "A0 A1 B0 B1 C0 C1 A2 A3 A4 A5 B2 B3 B4 B5 C2 C3 C4 C5".split()
    check(order == want, "unit order %s" % " ".join(order))
    check(len(answers) == 3 and all(a[3] and a[2] == 6 for a in answers), "all answered with 6 tokens on time")
    # B0 and C0 snapshot A and B; A2 snapshots C and restores A; B2 and C2 only restore (A, B finished): 5 switches
    check(sch.st["sw"] == 5 and sch.st["snap"] == 3 and sch.st["rest"] == 3,
          "switches 5 (bfs: 14), snapshots 3, restores 3 (%s)" % sch.st)
    _, _, _, sb = run([(0.0, L, 4, 50.0, 1 << 30) for L in "ABC"], k1=2)
    check(sb.st["sw"] == 14, "same arrivals with bfs: 14 switches")
    order, answers, _, _ = run([(0.0, "A", 4, 50.0, 1 << 30), (0.0, "B", 4, 50.0, 1 << 30), (6.5, "C", 4, 60.0, 1 << 30)],
                               k1=2, order="edf")
    want = "A0 A1 B0 B1 A2 C0 C1 A3 A4 A5 B2 B3 B4 B5 C2 C3 C4 C5".split()
    check(order == want, "a batch arriving during tier 2 gets its tier 1 at the next unit boundary: %s" % " ".join(order))
    # edf with a tight deadline: A runs as far as it fits, B (later deadline) still gets its tier 1 first
    order, answers, _, _ = run([(0.0, "A", 4, 7.5, 1 << 30), (0.0, "B", 4, 12.0, 1 << 30)], k1=1, order="edf")
    # A0 0-2, B0 2-4, A1 4-5, A2 5-6, A3 6-7 (A4 would end at 8 > 7.5), then B1 7-8 ... B4 10-11, B5 would end at 12
    check(order == "A0 B0 A1 A2 A3 B1 B2 B3 B4 B5".split() or order == "A0 B0 A1 A2 A3 B1 B2 B3 B4".split(),
          "tight deadlines: %s" % " ".join(order))
    check([(a[0], a[2], a[3]) for a in answers][:1] == [("A", 4, True)], "A answered with 4 tokens on time: %s" % answers)


def test_guard_and_switch_cost():
    print("deadline guard and predicted switch cost")
    order, answers, _, _ = run([(0.0, "A", 4, 4.5, 1 << 30)], k1=2, guard=0.6)
    # with a 0.6 guard the deadline counts as 3.9: A2 (3-4) no longer fits
    check(order == ["A0", "A1"] and answers == [("A", 3.0, 2, True, 4)], "guard 0.6: %s %s" % (order, answers))
    sch = tiers.TierSched(2, 6, 2, t_unit, 4)
    sch.sw = 0.5
    A = sch.admit([("A", "a", 0.0, 3.4, 1 << 30)], 0.0)
    ans, Y = sch.step(0.0)
    check(Y is A and sch._swc(A) == 0.0, "no live batch, fresh batch: no switch cost")
    sch.switch(A)
    sch.ran(A)
    B = sch.admit([("B", "b", 0.0, 50.0, 1 << 30)], 2.0)
    check(sch._swc(B) == 0.5 and sch._swc(A) == 0.0, "B after a live A with a unit done pays the switch, A does not")
    # at t = 2: A's next unit fits (2 + 1 <= 3.4) only without a switch; tier 1 picks A (earliest deadline): A1 runs
    ans, Y = sch.step(2.0)
    check(Y is A and not ans, "A1 runs at t = 2 (no switch needed)")


def test_ready():
    print("burst coalescing rule (tiers.ready)")
    P = [("s", str(i), 10.0 + 0.00002 * i, 99.0, 6) for i in range(50)]          # 50 lines over 1 ms
    newest = P[-1][2]
    check(not tiers.ready(P, newest + 0.0002, 128, 0.0005, 0.004), "partial burst, still arriving: wait")
    check(tiers.ready(P, newest + 0.0006, 128, 0.0005, 0.004), "nothing new for quiet: admit")
    check(tiers.ready(P * 3, newest + 0.0001, 128, 0.0005, 0.004), "fills the largest bucket: admit at once")
    trickle = [("s", str(i), 10.0 + 0.0002 * i, 99.0, 6) for i in range(30)]
    check(tiers.ready(trickle, 10.0 + 0.0041, 128, 0.0005, 0.004), "steady trickle: admitted after hold")
    check(not tiers.ready([], 11.0, 128, 0.0005, 0.004), "nothing pending: no")


# --- socket-level test of SegServer.serve_tiers() ------------------------------------------------------------------
def load_server():
    """SegServer from draftsrv2.py by its syntax tree, in a namespace with a stand-in for torch (only inference_mode is
    used by serve_tiers) and the module globals the loop reads."""
    src = os.path.join(ROOT, "draftsrv2.py")
    tree = ast.parse(open(src).read(), src)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SegServer")
    fake_torch = types.SimpleNamespace(inference_mode=contextlib.nullcontext)
    ns = dict(torch=fake_torch, selectors=selectors, socket=socket, time=time, math=math, os=os, sys=sys,
              STOP={"now": False}, FAULT={"kind": None}, GRACEFUL=False, inject_fault=lambda: None)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), src, "exec"), ns)
    return ns


class FakeModel:
    want_conf, stepwise = False, True

    def __init__(self):
        self.tier_ev = types.SimpleNamespace(record=lambda: None, query=lambda: True)
        self.copies = []

    def tier_alloc(self, nslots):
        return 0

    def snapshot(self, slot, n, j):
        self.copies.append(("snap", slot, n, j))
        return 0

    def restore(self, slot, n, j):
        self.copies.append(("rest", slot, n, j))
        return 0


def spin(dt):
    t = time.perf_counter() + dt
    while time.perf_counter() < t:
        pass


CLIENT = r"""
import socket, sys, threading, time
port, spec, gap, burst = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
groups = [(float(a), int(b)) for a, b in (g.split(":") for g in spec.split(","))]
sock = socket.create_connection(("127.0.0.1", port))
sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
n_all, got = sum(n for _, n in groups), []
def reader():
    for line in sock.makefile("rb"):
        got.append(line)
        if len(got) >= n_all:
            return
rt = threading.Thread(target=reader, daemon=True)
rt.start()
def spin(dt):
    t = time.perf_counter() + dt
    while time.perf_counter() < t:
        pass
t0, i = time.perf_counter(), 0
for off, n in groups:
    while time.perf_counter() < t0 + off:
        pass
    for k in range(n):
        spin(gap + burst / n)
        sock.sendall(b"%d %.6f\n" % (i, time.time() + 0.3))      # one line per stream, as drafter_bench.py
        i += 1
    sys.stderr.write("burst %.2f ms\n" % ((time.perf_counter() - t0 - off) * 1e3))
rt.join(5.0)
sys.stdout.buffer.write(b"".join(got))
"""


def serve_case(quiet_ms, hold_ms, order="bfs", groups=((0.0, 128), (0.008, 128)), unit_s=(0.0020, 0.0018),
               gap_s=0.0, burst_s=0.0):
    """Runs serve_tiers() in a thread; a client PROCESS (its own interpreter, as drafter_bench.py is) sends `groups`
    [(start offset s, streams)], one sendall per line, a group spread over ~burst_s, deadline 0.3 s. Returns
    (replies {id: fields}, units [(B, j)], scheduler counters)."""
    import subprocess
    ns = load_server()
    SegServer = ns["SegServer"]
    units = []

    class Srv(SegServer):
        def launch(self, B, j, width=None):
            units.append((B, j))
            spin(unit_s[0] if j == 0 else unit_s[1])

    srv = Srv.__new__(Srv)
    buckets = [1, 2, 4, 8, 16, 32, 64, 128]
    srv.m, srv.buckets, srv.units, srv.tiers, srv.kmin = FakeModel(), buckets, 6, 2, 1
    srv.t0, srv.t1 = {B: unit_s[0] for B in buckets}, {B: unit_s[1] for B in buckets}
    srv.f, srv.margin, srv.plan_wait, srv.s_wait = 1.0, 1.0, False, 1.0
    srv.gate, srv.kv_sync, srv.plog, srv.fbs, srv.fbf, srv.lvl = None, False, None, [], None, 0
    srv.stats = {"batches": 0, "units": 0, "cut_pressure": 0, "rejected": 0}
    srv.gate_wait, srv.fb_parts = 0.0, 0
    srv.args = types.SimpleNamespace(tier_slots=8, tier_order=order, tier_guard_ms=1.0, tier_quiet_ms=quiet_ms,
                                     tier_hold_ms=hold_ms, degrade="adaptive", spin=True, sync_defer_ms=3000.0)
    tmp = socket.socket()
    tmp.bind(("127.0.0.1", 0))
    port = tmp.getsockname()[1]
    tmp.close()
    th = threading.Thread(target=srv.serve_tiers, args=(port,), daemon=True)
    th.start()
    time.sleep(0.2)
    spec = ",".join("%g:%d" % g for g in groups)
    r = subprocess.run([sys.executable, "-c", CLIENT, str(port), spec, str(gap_s), str(burst_s)],
                       capture_output=True, timeout=20)
    ns["STOP"]["now"] = True
    th.join(5.0)
    print("        client: %s" % ", ".join(r.stderr.decode().split("\n")[:-1]))
    got = {}
    for line in r.stdout.splitlines():
        x = line.split()
        got[int(x[0])] = x
    return got, units, srv.tsch.st


def test_serve_bursts():
    print("serve_tiers(): bursts of one-line requests (drafter_bench.py style) become whole 128-row batches")
    got, units, st = serve_case(1.0, 8.0)
    sizes = sorted(set(int(x[4]) for x in got.values()))
    check(len(got) == 256 and sizes == [128], "256 replies, every one from a batch of 128 (batch sizes %s)" % sizes)
    check(sorted(set(B for B, _ in units)) == [128] and len(units) == 12,
          "12 units, all at bucket 128 (%d units, buckets %s)" % (len(units), sorted(set(B for B, _ in units))))
    check(st["adm"] == 2 and st["admrows"] == 256 and st["rows"] == 12 * 128,
          "2 batches admitted, rows per unit %.1f (%s)" % (st["rows"] / max(1, st["t1u"] + st["t2u"]), st))
    check(len(got) == 256 and all(int(x[1]) == 1 and int(x[5]) == 6 for x in got.values()), "all ok with 6 tokens")
    got, units, st = serve_case(0.0, 0.0)
    sizes = sorted(set(int(x[4]) for x in got.values()))
    print("        (control, coalescing off: batch sizes %s, %d units, rows per unit %.1f)" % (
        sizes, len(units), st["rows"] / max(1, len(units))))
    check(len(got) == 256 and sizes != [128], "control: without coalescing the same client is split into smaller batches")
    got, units, st = serve_case(1.0, 8.0, burst_s=0.003)
    sizes = sorted(set(int(x[4]) for x in got.values()))
    check(len(got) == 256 and sizes == [128] and st["rows"] == 12 * 128,
          "slow bursts (~3 ms, the send lag p99 seen on one server): still whole batches (batch sizes %s)" % sizes)
    got, units, st = serve_case(1.0, 8.0, groups=((0.0, 128), (0.0003, 128)), burst_s=0.003)
    sizes = sorted(set(int(x[4]) for x in got.values()))
    check(len(got) == 256 and st["adm"] == 2 and st["rows"] == 12 * 128,
          "two overlapping bursts: 2 batches of 128 rows, the rest of the second is not admitted half-way "
          "(batch sizes %s, %s)" % (sizes, st))
    got, units, st = serve_case(1.0, 8.0, order="edf")
    check(len(got) == 256 and sorted(set(int(x[4]) for x in got.values())) == [128] and st["sw"] <= 3,
          "edf: whole batches, %d switches (%s)" % (st["sw"], st))


def test_switch_off():
    print("switch off: draftsrv2.py does not enter the new code")
    src = os.path.join(ROOT, "draftsrv2.py")
    tree = ast.parse(open(src).read(), src)
    parents = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            parents[ch] = node

    def chain(node):
        while node in parents:
            node = parents[node]
            yield node

    def guarded(node, attr):
        """node lies in the true branch of an `if <x>.tiers` / `<..> if self.tiers else <..>`."""
        prev = node
        for p in chain(node):
            if isinstance(p, (ast.If, ast.IfExp)) and isinstance(p.test, ast.Attribute) and p.test.attr == attr:
                body = p.body if isinstance(p, ast.If) else [p.body]
                if any(prev is b or prev in list(ast.walk(b)) for b in body):
                    return True
            prev = p
        return False

    def func_of(node):
        return next((p.name for p in chain(node) if isinstance(p, ast.FunctionDef)), None)

    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    st = [c for c in calls if c.func.attr == "serve_tiers"]
    check(len(st) == 1 and func_of(st[0]) == "main" and guarded(st[0], "tiers"),
          "serve_tiers() is called once, from main(), under `if args.tiers`")
    ts = [c for c in calls if c.func.attr == "tier_stat"]
    check(len(ts) == 1 and func_of(ts[0]) == "launch" and guarded(ts[0], "tiers"),
          "tier_stat() only in launch()'s STAT line, under `if self.tiers`")
    for name in ("tier_alloc", "snapshot", "restore"):
        cs = [c for c in calls if c.func.attr == name and ast.unparse(c.func.value) in ("m", "self.m")]
        check(cs and all(func_of(c) == "serve_tiers" for c in cs), "m.%s() is called from serve_tiers() only" % name)
    tc = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "tier_check"]
    check(len(tc) == 1 and guarded(tc[0], "tiers"), "tier_check() only under `if args.tiers`")
    imps = [n for n in ast.walk(tree) if isinstance(n, ast.Import) and any(a.name == "tiers" for a in n.names)]
    check(len(imps) == 1 and func_of(imps[0]) == "serve_tiers", "`import tiers` only inside serve_tiers()")
    serve = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "serve")
    check("tier" not in ast.unparse(serve), "serve() does not mention tiers")
    dflt = [kw.value.value for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "add_argument"
            and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == "--tiers"
            for kw in n.keywords if kw.arg == "default"]
    check(dflt == [0], "--tiers defaults to 0")
    ms = open(os.path.join(ROOT, "mech", "gate", "mode.sh")).read()
    check('[ -n "$tier" ]' in ms and " tier=;" in ms.split("\n")[10] and "--tier-order" in ms,
          "mode.sh: tier= defaults to empty and adds --tiers only when set")


if __name__ == "__main__":
    test_three_equal()
    test_late_arrival()
    test_no_overrun()
    test_switches()
    test_edf_order()
    test_guard_and_switch_cost()
    test_ready()
    test_serve_bursts()
    test_switch_off()
    print("FAILED: %d" % len(FAIL) if FAIL else "all passed")
    sys.exit(1 if FAIL else 0)
