#!/usr/bin/env python3
"""Open-loop load for hostsvc.py: Poisson arrivals, steady or bursty (on/off).

  python hostload.py --port 31000 --rate 50 --duration 60 --out host.jsonl
  python hostload.py --port 31000 --burst 200,10,2,8 --duration 120 --out host.jsonl
        (--burst HI,LO,ON_S,OFF_S: HI req/s for ON_S seconds, then LO req/s for OFF_S seconds, repeating)
  python hostload.py --port 31000 --ping [--wait 600]     # readiness check

Latency (e2e) is measured from the *scheduled* arrival time, so client lag counts against the
server instead of hiding load (no coordinated omission). Output:
one JSON line per request in --out and a summary in <out>.summary.json.
"""
import argparse
import os
import random
import socket
import threading
import time

from kitlib import lat_stats, pct, write_out


# KIT_HOST_STAMP=1: every request carries its send time ("<id> @<time.monotonic()>"; client and server are on the same
# machine), so that a server started with --delay-from arrival can time its batching window from the true arrival
STAMP = os.environ.get("KIT_HOST_STAMP") == "1"

def arrivals(args, rng):
    """Arrival times in [0, warmup+duration) and the phase ('on'/'off'/'steady') of each."""
    end = args.warmup + args.duration
    out = []
    if not args.burst:
        t = 0.0
        while True:
            t += rng.expovariate(args.rate)
            if t >= end:
                return out
            out.append((t, "steady", 0.0))
    hi, lo, on_s, off_s = args.burst
    t, seg_start, on = 0.0, 0.0, False          # start in the low phase so warmup is not a burst onset
    while seg_start < end:
        if args.burst_random:                   # independent bursts: exponential on / off times (per-card --seed)
            seg_end = seg_start + rng.expovariate(1.0 / (on_s if on else off_s))
        else:
            seg_end = seg_start + (on_s if on else off_s)
        rate = hi if on else lo
        t = seg_start
        while rate > 0:
            t += rng.expovariate(rate)          # memoryless, so restarting at a boundary is exact
            if t >= min(seg_end, end):
                break
            out.append((t, "on" if on else "off", t - seg_start))
        seg_start, on = seg_end, not on
    return out


def ping(port, wait):
    deadline = time.time() + wait
    while True:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
                c.sendall(b"PING\n")
                if c.makefile("rb").readline().strip() == b"PONG":
                    return True
        except OSError:
            pass
        if time.time() > deadline:
            return False
        time.sleep(1)


def run_closed(args):
    """Closed loop for THROUGHPUT hosts (training, offline batch inference): keep --closed requests outstanding,
    so the host is always busy; what is measured is completions per second, not latency."""
    sock = socket.create_connection(("127.0.0.1", args.port))
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    end = args.warmup + args.duration
    t0 = time.perf_counter()
    recs = []

    def send():
        i = len(recs)
        recs.append({"tag": args.tag, "sched": time.perf_counter() - t0, "ok": False, "phase": "closed", "into_phase": 0.0})
        recs[i]["send"] = recs[i]["sched"]
        sock.sendall(b"%d @%.6f\n" % (i, time.monotonic()) if STAMP else b"%d\n" % i)
    for _ in range(args.closed):
        send()
    for line in sock.makefile("rb"):
        now = time.perf_counter() - t0
        rid, ok, q_ms, s_ms, b = line.split()
        rec = recs[int(rid)]
        rec.update(ok=ok == b"1", e2e=now - rec["sched"], done=now, queue_ms=float(q_ms), svc_ms=float(s_ms), batch=int(b))
        if now >= end:
            break
        send()
    for r in recs:
        if "e2e" not in r:
            r["error"] = "unfinished at the end"
    return [r for r in recs if "e2e" in r]


def run(args):
    """Sender thread with precise sleeps + receiver thread blocking on the socket.

    Both threads spend their time blocked in syscalls (GIL released), so scheduling error stays
    ~0.1 ms; an asyncio client rounds timers to 1 ms and showed 2 ms p99 lag.
    """
    rng = random.Random(args.seed)
    sched = arrivals(args, rng)
    sock = socket.create_connection(("127.0.0.1", args.port))
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    recs = [None] * len(sched)
    left = threading.Semaphore(0)
    ing = None
    if os.environ.get("KIT_INGRESS_KEY"):       # publish what a front end would know (arrivals, outstanding)
        import gate
        ing = gate.Ingress(os.environ["KIT_INGRESS_KEY"])
    t0 = time.perf_counter()

    def reader():
        for line in sock.makefile("rb"):
            now = time.perf_counter()
            rid, ok, q_ms, s_ms, b = line.split()
            rec = recs[int(rid)]
            rec.update(ok=ok == b"1", e2e=now - t0 - rec["sched"], queue_ms=float(q_ms), svc_ms=float(s_ms),
                       batch=int(b))
            if not rec["ok"]:
                rec["error"] = "server reported failure"
            if ing:
                ing.done(rec["e2e"])
            left.release()
    threading.Thread(target=reader, daemon=True).start()
    # KIT_NOTICE_LEAD_MS=L (+ KIT_NOTICE_GATE_KEY): the front end knows about a request L ms before it reaches the
    # host (one network hop / deserialisation / preprocessing upstream of the GPU) and tells the drafter on that card
    # at once: "a host batch starts at <time>". The request itself is still sent at its scheduled time, and latency
    # is counted from then (the hop is the same with and without the drafter, so leaving it out is conservative).
    lead = float(os.environ.get("KIT_NOTICE_LEAD_MS", "0") or 0) / 1e3
    ng = None
    if lead > 0 and os.environ.get("KIT_NOTICE_GATE_KEY"):
        import gate
        ng = gate.Gate(os.environ["KIT_NOTICE_GATE_KEY"])
    nxt = 0                                              # next request whose notice has not been published yet
    for i, (t, phase, into) in enumerate(sched):
        while True:
            if ng is not None:
                now = time.perf_counter() - t0
                while nxt < len(sched) and sched[nxt][0] - lead <= now:
                    # the slot always holds the EARLIEST announced request that has not been sent yet (a later
                    # arrival must not overwrite it: the drafter would think it has until then)
                    if nxt == i:
                        ng.notice(time.monotonic() + max(0.0, sched[nxt][0] - now), 0.0)
                    nxt += 1
            delay = t0 + t - time.perf_counter()
            if delay <= 0:
                break
            wake = delay if ng is None or nxt >= len(sched) else min(delay, max(0.0, t0 + sched[nxt][0] - lead - time.perf_counter()))
            if wake > 0:
                time.sleep(wake)
        recs[i] = {"tag": args.tag, "sched": t, "send": time.perf_counter() - t0, "ok": False, "phase": phase,
                   "into_phase": round(into, 4)}
        if ing:
            ing.sent()
        sock.sendall(b"%d @%.6f\n" % (i, time.monotonic()) if STAMP else b"%d\n" % i)
        if ng is not None and nxt > i + 1:               # the next request has been announced already: it is now the earliest
            ng.notice(time.monotonic() + max(0.0, sched[i + 1][0] - (time.perf_counter() - t0)), 0.0)
    # wait for stragglers, then give up on them
    give_up = time.perf_counter() + args.request_timeout
    for _ in sched:
        if not left.acquire(timeout=max(0.0, give_up - time.perf_counter())):
            break
    for r in recs:
        if "e2e" not in r:
            r["error"] = "timeout"
    return recs


def summarize(recs, args):
    if args.closed:                      # throughput host: completions inside the measured window
        kept = [r for r in recs if args.warmup <= r["done"] < args.warmup + args.duration]
        ok = [r for r in kept if r["ok"]]
        out = {"tag": args.tag, "mode": "closed", "model": args.model, "rate": None, "burst": None,
               "concurrency": args.closed, "duration": args.duration, "n": len(kept), "n_ok": len(ok),
               "n_err": len(kept) - len(ok), "req_per_s": round(len(ok) / args.duration, 4), "e2e_from": "send"}
        lat_stats(out, "e2e", [r["e2e"] * 1e3 for r in ok])
        lat_stats(out, "svc", [r["svc_ms"] for r in ok], ps=(50, 99))
        return out
    kept = [r for r in recs if r["sched"] >= args.warmup]
    ok = [r for r in kept if r["ok"]]
    out = {"tag": args.tag, "mode": "open", "model": args.model, "rate": args.rate if not args.burst else None,
           "burst": args.burst, "concurrency": None, "duration": args.duration, "n": len(kept), "n_ok": len(ok),
           "n_err": len(kept) - len(ok), "req_per_s": round(len(ok) / args.duration, 3), "e2e_from": "sched"}
    lat_stats(out, "e2e", [r["e2e"] * 1e3 for r in ok])
    lat_stats(out, "svc", [r["svc_ms"] for r in ok], ps=(50, 99))
    lat_stats(out, "queue", [r["queue_ms"] for r in ok], ps=(50, 99))
    out["batch_mean"] = round(sum(r["batch"] for r in ok) / len(ok), 3) if ok else None
    out["client_lag_p99_ms"] = round(pct([(r["send"] - r["sched"]) * 1e3 for r in kept], 99), 3) if kept else None
    if args.burst:
        for name, sel in (("on", lambda r: r["phase"] == "on"), ("off", lambda r: r["phase"] == "off"),
                          ("onset", lambda r: r["phase"] == "on" and r["into_phase"] < args.onset_s)):
            vals = [r["e2e"] * 1e3 for r in ok if sel(r)]
            out[f"e2e_{name}_n"] = len(vals)
            v = pct(vals, 99)
            out[f"e2e_{name}_p99_ms"] = round(v, 3) if v is not None else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=31000)
    ap.add_argument("--ping", action="store_true")
    ap.add_argument("--wait", type=float, default=0, help="--ping: keep retrying for this many seconds")
    ap.add_argument("--rate", type=float, default=10.0, help="steady Poisson rate, req/s")
    ap.add_argument("--burst", default=None, help="HI,LO,ON_S,OFF_S (overrides --rate)")
    ap.add_argument("--burst-random", action="store_true",
                    help="--burst with exponentially distributed on / off durations (means ON_S / OFF_S) instead of fixed "
                         "ones: hosts with different --seed then get busy independently of each other")
    ap.add_argument("--closed", type=int, default=0, help="closed loop with this many requests outstanding (throughput hosts)")
    ap.add_argument("--onset-s", type=float, default=0.5, help="'onset' = first this many seconds of each burst")
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--warmup", type=float, default=10)
    ap.add_argument("--request-timeout", type=float, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="host")
    ap.add_argument("--model", default=None, help="label only")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.ping:
        raise SystemExit(0 if ping(args.port, args.wait) else 1)
    if not args.out:
        ap.error("--out is required")
    if args.burst:
        args.burst = [float(x) for x in args.burst.split(",")]
        if len(args.burst) != 4:
            ap.error("--burst needs HI,LO,ON_S,OFF_S")
    recs = run_closed(args) if args.closed else run(args)
    write_out(args.out, recs, summarize(recs, args))


if __name__ == "__main__":
    main()
