#!/usr/bin/env python3
"""Pass/fail for one finished segment (used by run_colocate.sh's capacity search).

  python3 segcheck.py <segment dir> [<solo-host segment dir>] [--bound-ms X]
        exit 0 = pass, 1 = host failed, 2 = drafter failed (misses >= 1 %); prints the reason
  python3 segcheck.py --bounds <solo-host segment dir> <host model>
        prints the host p99 bounds to search, tightest first: "1.1:9.91 1.5:13.52 mlperf:15.0 2.0:18.02"
        (label:ms; 1.1 / 1.5 / 2.0 x solo p99 and the MLPerf Server bound)

Without --bound-ms the leaderboard rule applies (same as report.py / capacity.py): host p99 <= 1.10 x solo p99
at the same host load AND <= MLPerf bound. With --bound-ms the host passes iff p99 <= X ms. In both cases a
failed host request fails the segment, and the drafter must miss < 1 % of its deadlines.
"""
import sys

import report

LEVELS = (1.1, 1.5, 2.0)


def bounds(solo, host):
    s = report.load(f"{solo}/host.jsonl.summary.json")
    out = [(f"{x}", x * s["e2e_p99_ms"]) for x in LEVELS]
    if host in report.MLPERF_P99_MS:
        out.append(("mlperf", report.MLPERF_P99_MS[host]))
    return " ".join(f"{k}:{v:.3f}" for k, v in sorted(out, key=lambda kv: kv[1]))


def main(seg, solo=None, bound_ms=None):
    ld = report.load
    g, h, m = ld(f"{seg}/guest.jsonl.summary.json"), ld(f"{seg}/host.jsonl.summary.json"), ld(f"{seg}/meta.json")
    why, code = [], 0
    if g is None or g.get("miss_frac") is None or g["miss_frac"] >= 0.01:
        why.append(f"drafter miss {g.get('miss_frac') if g else 'n/a'}")
        code = 2
    if h is not None:
        p99 = h.get("e2e_p99_ms") or float("inf")
        hw = []
        if bound_ms is not None:
            if p99 > bound_ms:
                hw.append(f"host p99 {p99:.2f} > {bound_ms:.2f} ms")
        else:
            s = ld(f"{solo}/host.jsonl.summary.json") if solo else None
            if not s or not s.get("e2e_p99_ms"):
                hw.append("no solo-host reference")
            elif p99 / s["e2e_p99_ms"] > report.REL:
                hw.append(f"host {p99 / s['e2e_p99_ms']:.3f}x solo")
            bound = report.MLPERF_P99_MS.get(m["host"])
            if bound and p99 > bound:
                hw.append("host over MLPerf bound")
        if h.get("n_err"):
            hw.append(f"host errors {h['n_err']}")
        if hw:
            why += hw
            code = code or 1
    print("PASS" if not why else "FAIL: " + ", ".join(why))
    return code


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--bounds":
        print(bounds(a[1].rstrip("/"), a[2]))
        sys.exit(0)
    b = None
    if "--bound-ms" in a:
        i = a.index("--bound-ms"); b = float(a[i + 1]); a = a[:i] + a[i + 2:]
    sys.exit(main(a[0].rstrip("/"), a[1].rstrip("/") if len(a) > 1 else None, b))
