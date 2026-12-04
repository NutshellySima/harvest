#!/usr/bin/env python3
"""Table for one or more run dirs written by run_colocate.sh.

  python3 report.py results/<RUN> [results/<RUN2> ...] [--solo results/<RUN_WITH_SOLO_HOST>] [--json]

Host limits: (a) p99 <= 1.10 x solo p99 at the same host load, (b) p99 <= MLPerf Server bound,
and no failed requests. Solo p99 comes from the solo-host mode of the same run dir (or --solo).
A p99 is only trusted when it rests on >= MIN_N samples (flag "lowN" otherwise).
"""
import csv
import glob
import json
import os
import sys

MLPERF_P99_MS = {"resnet50": 15.0, "dlrm": 60.0, "bert": 130.0}
REL = 1.10
MIN_N = 2000


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def gpu_util(path):
    try:
        with open(path) as f:
            rows = [r for r in csv.reader(x.replace("\0", "") for x in f) if len(r) >= 2]
        u = [float(r[1]) for r in rows if r[1].strip().replace('.', '').isdigit()]
        return round(sum(u) / len(u), 1) if u else None
    except (OSError, csv.Error):
        return None


def collect(run_dir):
    out = []
    for seg in sorted(glob.glob(f"{run_dir}/*/*/meta.json")):
        s = os.path.dirname(seg)
        m = load(seg)
        out.append(dict(meta=m, dir=s, host=load(f"{s}/host.jsonl.summary.json"),
                        guest=load(f"{s}/guest.jsonl.summary.json"), util=gpu_util(f"{s}/gpu.csv")))
    return out


def evaluate(rows, solo_rows=None):
    solo = {}
    for r in (solo_rows or []) + rows:
        m, h = r["meta"], r["host"]
        if m["mode"] == "solo-host" and h:
            solo[(m["host"], m["host_load"])] = h
    for r in rows:
        m, h, g = r["meta"], r["host"] or {}, r["guest"] or {}
        s = solo.get((m["host"], m["host_load"]))
        p99 = h.get("e2e_p99_ms")
        r["host_ratio"] = round(p99 / s["e2e_p99_ms"], 3) if p99 and s and s.get("e2e_p99_ms") else None
        r["host_abs_ok"] = (p99 <= MLPERF_P99_MS[m["host"]]) if p99 and m["host"] in MLPERF_P99_MS else None
        r["host_ok"] = (None if not h else bool(r["host_ratio"] is not None and r["host_ratio"] <= REL
                                                 and r["host_abs_ok"] and h.get("n_err") == 0))
        r["host_lowN"] = bool(h) and h.get("n_ok", 0) < MIN_N
        r["guest_lowN"] = bool(g) and g.get("n_ok", 0) < MIN_N
    return rows


def f(v, nd=1):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def table(rows):
    print("| mode | guest load | host load | GPU util % | host p50 | host p99 | x solo | MLPerf ok | host n / err | "
          "host ok | drafter p50 | drafter p99 | miss@DL | on-time rounds/s | drafter n | batch |")
    print("|" + "---|" * 16)
    for r in rows:
        m, h, g = r["meta"], r["host"] or {}, r["guest"] or {}
        print("| " + " | ".join([
            m["mode"], m["guest_load"] if g else "-", m["host_load"] if h else "-", f(r["util"]),
            f(h.get("e2e_p50_ms"), 2), f(h.get("e2e_p99_ms"), 2), f(r["host_ratio"], 2),
            {True: "yes", False: "NO", None: "-"}[r["host_abs_ok"]],
            (f"{h.get('n_ok')} / {h.get('n_err')}" + (" lowN" if r["host_lowN"] else "")) if h else "-",
            {True: "yes", False: "NO", None: "-"}[r["host_ok"]],
            f(g.get("e2e_p50_ms"), 2), f(g.get("e2e_p99_ms"), 2), f(g.get("miss_frac"), 4),
            f(g.get("goodput_per_s"), 0), (str(g.get("n_ok")) + (" lowN" if r["guest_lowN"] else "")) if g else "-",
            f(g.get("batch_mean"), 1),
        ]) + " |")


def main(argv):
    as_json = "--json" in argv
    argv = [a for a in argv if a != "--json"]
    solo_rows = []
    if "--solo" in argv:
        i = argv.index("--solo")
        solo_rows = collect(argv[i + 1].rstrip("/"))
        argv = argv[:i] + argv[i + 2:]
    if not argv:
        sys.exit(__doc__)
    for d in argv:
        d = d.rstrip("/")
        rows = evaluate(collect(d), solo_rows)
        if as_json:
            print(json.dumps([{k: v for k, v in r.items()} for r in rows]))
            continue
        m0 = rows[0]["meta"] if rows else {}
        print(f"\n### {os.path.basename(d)}  ({m0.get('machine')} GPU{m0.get('gpu_idx')} {m0.get('gpu')}, "
              f"host={m0.get('host')}, guest={m0.get('guest')} {m0.get('guest_args') or ''}, "
              f"{m0.get('duration')} s per segment after {m0.get('warmup')} s warmup, deadline {m0.get('deadline_ms')} ms)\n")
        table(rows)
        bad = [r["dir"] for r in rows if r["meta"].get("contaminated_by", "").strip()]
        if bad:
            print("\nCONTAMINATED (other users' processes appeared on the GPU):", *bad)


if __name__ == "__main__":
    main(sys.argv[1:])
