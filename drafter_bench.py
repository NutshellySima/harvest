#!/usr/bin/env python3
"""Load client for draftsrv.py: closed loop (concurrency C) or open loop (N streams, one round every period).

  python drafter_bench.py --port 32000 --mode closed --concurrency 4 --duration 60 --out g.jsonl
  python drafter_bench.py --port 32000 --mode open --streams 32 --period-ms 50 --duration 60 --out g.jsonl

Open loop models N sequences being decoded by a remote target: each stream asks for one draft round per
verify period. Stream phases are uniform-random in [0, period) (--groups G puts the streams in G groups
that arrive together, G=1 = every stream at the same instant, i.e. one big synchronous verify batch).
--jitter J adds uniform +-J*period noise to every arrival. A round for stream i is issued on schedule
even if its previous round is still outstanding (the target does not wait; a late draft is a miss).

Latency (e2e) is measured from the scheduled arrival. A round misses the deadline if it is not answered
within --deadline-ms (failed / unanswered rounds count as misses). Output: JSONL + summary in the
format of hostload.py, plus miss_frac and goodput_per_s (on-time rounds per second).
"""
import argparse
import random
import socket
import os
import threading
import time

from kitlib import deadline_stats, lat_stats, write_out


def open_schedule(args, rng):
    P = args.period_ms / 1e3
    end = args.warmup + args.duration
    G = args.groups or args.streams
    gs = getattr(args, "group_size", 0)       # --group-size B: whole groups of B and one last smaller group (default off)
    if gs:
        G = (args.streams + gs - 1) // gs
    phase = [rng.uniform(0, P) for _ in range(G)]
    out = []
    for s in range(args.streams):
        ph = phase[s // gs if gs else s % G]
        k = 0
        while True:
            t = ph + k * P + (rng.uniform(-args.jitter, args.jitter) * P if args.jitter else 0.0)
            if t >= end:
                break
            if t >= 0:
                out.append((t, s))
            k += 1
    out.sort()
    return out


class Chains:
    """Trace-driven acceptance: every stream walks a REAL recorded sequence (an .npz you provide; it is unpickled, so open only your own:
    per start position the drafter's per-token confidence and how many draft tokens the target accepted). A round's
    accepted tokens = min(tokens returned on time, recorded accepted prefix); the next round starts after them
    (+ the target's own token). The per-request draft length is decided here, by a rule that only uses what the
    drafter would know at that point:
      uniform        every request asks for --max-units tokens (or the full chain)
      thr:<t>        stop after the first token whose running confidence product falls below t (that token is
                     computed, so it counts as returned), at most --max-units
    --kfloor n: never ask for fewer than n tokens."""

    def __init__(self, path, policy, kmax, kfloor, streams):
        import numpy as np
        d = np.load(path, allow_pickle=True)
        self.conf, self.acc = d["conf"].astype("float32"), d["acc"].astype("int32")
        self.start, self.len = d["seq_start"].astype("int64"), d["seq_len"].astype("int64")
        K = self.conf.shape[1]
        self.K = min(kmax or K, K)
        if policy.startswith("thr:"):
            t = float(policy[4:])
            below = np.cumprod(self.conf, axis=1) < t
            first = np.where(below.any(axis=1), below.argmax(axis=1) + 1, K)
            self.ask = np.clip(first, max(1, kfloor), self.K).astype("int32")
        else:
            self.ask = np.full(len(self.acc), self.K, dtype="int32")
        self.S, self.Kfull = len(self.len), K
        self.seq = [(s * 7919) % self.S for s in range(streams)]
        self.pos = [0] * streams
        self.last = [None] * streams

    def next(self, stream, recs, deadline_ms):
        """-> (tokens to ask for, accepted prefix of this start) and advances the stream past its previous round."""
        r = self.last[stream]
        if r is not None:
            got = r.get("tok", 0) if (r.get("ok") and r.get("e2e", 9e9) * 1e3 <= deadline_ms) else 0
            r["acc_real"] = min(got, r["a"])
            self.pos[stream] += r["acc_real"] + 1
        sq = self.seq[stream]
        while self.len[sq] < self.Kfull + 3 or self.pos[stream] > self.len[sq] - 1 - self.Kfull:   # censored tail: next sequence
            sq = self.seq[stream] = (sq + 1) % self.S
            self.pos[stream] = 0
        i = int(self.start[sq] + self.pos[stream])
        return int(self.ask[i]), int(self.acc[i])


def run(args):
    rng = random.Random(args.seed)
    chains = Chains(args.chains, args.kpolicy, args.max_units, args.kfloor, max(args.streams, args.concurrency)) if args.chains else None
    sock = socket.create_connection(("127.0.0.1", args.port))
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    recs, lock, bad = [], threading.Lock(), [0]
    done = threading.Event()
    t0, wall0 = time.perf_counter(), time.time()
    end = args.warmup + args.duration

    def send(stream, sched):
        with lock:
            i = len(recs)
            recs.append({"tag": args.tag, "stream": stream, "sched": sched, "send": time.perf_counter() - t0,
                         "ok": False})
            if chains:
                k, a = chains.next(stream, recs, args.deadline_ms)
                recs[i].update(k=k, a=a)
                chains.last[stream] = recs[i]
        if chains:
            sock.sendall(b"%d %.6f %d\n" % (i, wall0 + sched + args.deadline_ms / 1e3, k))
        elif args.no_deadline_tag:
            sock.sendall(b"%d\n" % i)
        else:       # tag the round with its absolute deadline (wall clock) so the server can batch / shed by it
            if args.max_units:
                sock.sendall(b"%d %.6f %d\n" % (i, wall0 + sched + args.deadline_ms / 1e3, args.max_units))
            else:
                sock.sendall(b"%d %.6f\n" % (i, wall0 + sched + args.deadline_ms / 1e3))

    def reader():
        for line in sock.makefile("rb"):
            now = time.perf_counter() - t0
            try:
                f = line.split()
                rid, ok, q_ms, s_ms, b = f[:5]
                r = recs[int(rid)]
                r.update(ok=ok == b"1", e2e=now - r["sched"], queue_ms=float(q_ms), svc_ms=float(s_ms), batch=int(b))
                if len(f) > 5:                  # draftsrv2: number of draft tokens actually returned
                    r["tok"] = int(f[5])
            except (ValueError, IndexError):    # keep draining the socket whatever the server sends: a dead
                bad[0] += 1                     # reader fills the socket buffers and deadlocks both sides
                continue
            if not r["ok"]:
                r["error"] = "server reported failure"
            if args.mode == "closed" and now < end:
                send(r["stream"], now)
    rt = threading.Thread(target=reader, daemon=True)
    rt.start()
    if args.mode == "closed":
        for c in range(args.concurrency):
            send(c, time.perf_counter() - t0)
        time.sleep(end)
    else:
        for t, s in open_schedule(args, rng):
            delay = t0 + t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            send(s, t)
    done.set()
    give_up = time.perf_counter() + args.request_timeout
    while time.perf_counter() < give_up:
        with lock:
            if all("e2e" in r for r in recs):
                break
        time.sleep(0.05)
    for r in recs:
        if "e2e" not in r:
            r["error"] = "timeout"
    if bad[0]:
        print(f"!! {bad[0]} unparsable reply lines (server / client version mismatch?)", flush=True)
    return recs


def summarize(recs, args):
    kept = [r for r in recs if r["sched"] >= args.warmup]
    ok = [r for r in kept if r["ok"]]
    out = {"tag": args.tag, "mode": args.mode, "model": args.model,
           "concurrency": args.concurrency if args.mode == "closed" else None,
           "streams": args.streams if args.mode == "open" else None,
           "period_ms": args.period_ms if args.mode == "open" else None,
           "groups": args.groups if args.mode == "open" else None, "jitter": args.jitter,
           "duration": args.duration, "n": len(kept), "n_ok": len(ok), "n_err": len(kept) - len(ok),
           "req_per_s": round(len(ok) / args.duration, 3), "e2e_from": "sched"}
    e2e = [r["e2e"] * 1e3 for r in ok]
    lat_stats(out, "e2e", e2e, ps=(50, 90, 99, 99.9))
    lat_stats(out, "svc", [r["svc_ms"] for r in ok], ps=(50, 99))
    lat_stats(out, "queue", [r["queue_ms"] for r in ok], ps=(50, 99))
    out["batch_mean"] = round(sum(r["batch"] for r in ok) / len(ok), 3) if ok else None
    out["client_lag_p99_ms"] = (round(sorted((r["send"] - r["sched"]) * 1e3 for r in kept)[int(0.99 * len(kept))], 3)
                                if kept and args.mode == "open" else None)
    deadline_stats(out, e2e, len(kept), args.duration, args.deadline_ms)
    # --- what the target actually receives: tokens per round (0 for a missed / rejected / late round) -----------
    D = args.deadline_ms
    if any("tok" in r for r in kept):
        toks = [r["tok"] if (r["ok"] and r["e2e"] * 1e3 <= D) else 0 for r in kept]
        full = max(toks) if toks else 0
        th = [0] * (full + 1)
        for t in toks:
            th[t] += 1
        out["tok_hist"] = th
        out["tok_mean"] = round(sum(toks) / len(toks), 4) if toks else None
        out["tok_full"] = full
        out["full_frac"] = round(th[full] / len(toks), 5) if toks else None
        out["tok_per_s"] = round(sum(toks) / args.duration, 1)
        rej = [r for r in kept if not r["ok"] and "e2e" in r]
        out["reject_n"] = len(rej)
        out["reject_latency_p50_ms"] = (round(sorted(r["e2e"] * 1e3 for r in rej)[len(rej) // 2], 3) if rej else None)
    # --- do misses come in clumps? -----------------------------------------------------------------------------
    miss = [not (r["ok"] and r["e2e"] * 1e3 <= D) for r in kept]
    nm = sum(miss)
    if nm:
        runs, cur = [], {}
        for r, m in zip(kept, miss):            # consecutive misses of the same stream
            s = r["stream"]
            if m:
                cur[s] = cur.get(s, 0) + 1
            elif cur.get(s):
                runs.append(cur.pop(s))
        runs += [v for v in cur.values() if v]
        bins = {}
        for r, m in zip(kept, miss):            # 100 ms wall-clock bins
            k = int(r["sched"] * 10)
            a = bins.setdefault(k, [0, 0])
            a[0] += 1
            a[1] += m
        hot = sum(b[1] for b in bins.values() if b[1] >= 0.5 * b[0])
        out["miss_runs"] = {"max": max(runs), "mean": round(sum(runs) / len(runs), 2),
                            "share_in_runs_ge2": round(sum(x for x in runs if x >= 2) / nm, 4),
                            "share_in_100ms_bins_with_ge50pct_miss": round(hot / nm, 4),
                            "bins_with_any_miss_frac": round(sum(1 for b in bins.values() if b[1]) / len(bins), 4)}
    # 1 ms histogram of e2e (last bin = >= 200 ms) so the raw JSONL is not needed to re-derive tail numbers
    if any("a" in r for r in kept):                  # trace-driven acceptance (--chains)
        D = args.deadline_ms
        per = {}
        tot_acc = tot_tok = tot_ask = 0
        for r in kept:
            got = r.get("tok", 0) if (r["ok"] and r.get("e2e", 9e9) * 1e3 <= D) else 0
            a = min(got, r.get("a", 0))
            tot_acc += a
            tot_tok += got
            tot_ask += r.get("k", 0)
            p = per.setdefault(r["stream"], [0, 0, 0, 0, 0, 0])   # rounds, accepted, zero-accepted, zero-returned, run, longest run
            p[0] += 1
            p[1] += a
            p[2] += a == 0
            p[3] += got == 0
            p[4] = p[4] + 1 if got == 0 else 0
            p[5] = max(p[5], p[4])
        n = max(1, len(kept))
        q = lambda xs, f: sorted(xs)[min(len(xs) - 1, int(f * len(xs)))] if xs else None
        acc_s = [p[1] / p[0] for p in per.values()]
        zero_s = [p[3] / p[0] for p in per.values()]
        out.update(chains=os.path.basename(args.chains), kpolicy=args.kpolicy, kfloor=args.kfloor,
                   acc_real_mean=round(tot_acc / n, 4), tok_returned_mean=round(tot_tok / n, 4), tok_asked_mean=round(tot_ask / n, 4),
                   acc_per_returned=round(tot_acc / max(1, tot_tok), 4),
                   # per request (stream): accepted tokens per round of the worst streams, and how often a stream got nothing back
                   stream_acc_p05=round(q(acc_s, 0.05), 4), stream_acc_p50=round(q(acc_s, 0.5), 4), stream_acc_min=round(min(acc_s), 4),
                   stream_zero_returned_p50=round(q(zero_s, 0.5), 4), stream_zero_returned_p95=round(q(zero_s, 0.95), 4),
                   stream_zero_returned_max=round(max(zero_s), 4), stream_longest_zero_run=max(p[5] for p in per.values()))
    hist = [0] * 201
    for v in e2e:
        hist[min(200, int(v))] += 1
    out["e2e_hist_1ms"] = hist
    out["e2e_max_ms"] = round(max(e2e), 3) if e2e else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=32000)
    ap.add_argument("--mode", choices=["closed", "open"], required=True)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--streams", type=int, default=8)
    ap.add_argument("--period-ms", type=float, default=50)
    ap.add_argument("--groups", type=int, default=0, help="0 = every stream has its own random phase")
    ap.add_argument("--group-size", type=int, default=0,
                    help="open loop: groups of exactly this many streams plus one smaller last group (overrides --groups; 0 = off)")
    ap.add_argument("--jitter", type=float, default=0.0)
    ap.add_argument("--deadline-ms", type=float, default=50)
    ap.add_argument("--no-deadline-tag", action="store_true", help="do not send the deadline with each round")
    ap.add_argument("--max-units", type=int, default=0, help="ask for at most this many draft tokens per round (draftsrv2)")
    ap.add_argument("--chains", default="", help="profiles/acceptance/chains-<head>.npz: trace-driven acceptance (see class Chains)")
    ap.add_argument("--kpolicy", default="uniform", help="with --chains: uniform | thr:<t>")
    ap.add_argument("--kfloor", type=int, default=1)
    ap.add_argument("--duration", type=float, default=60)
    ap.add_argument("--warmup", type=float, default=10)
    ap.add_argument("--request-timeout", type=float, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="guest")
    ap.add_argument("--model", default=None, help="label only")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    recs = run(args)
    write_out(args.out, recs, summarize(recs, args))


if __name__ == "__main__":
    main()
