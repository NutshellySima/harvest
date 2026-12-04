"""Shared helpers for hostload.py / drafter_bench.py."""
import json
import math


def pct(xs, p):
    """Nearest-rank percentile; None for an empty list."""
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(p / 100 * len(s)) - 1))]


def lat_stats(out, key, vals_ms, ps=(50, 90, 99)):
    for p in ps:
        v = pct(vals_ms, p)
        out[f"{key}_p{p}_ms"] = round(v, 3) if v is not None else None
    out[f"{key}_mean_ms"] = round(sum(vals_ms) / len(vals_ms), 3) if vals_ms else None
    return out


def deadline_stats(out, e2e_ms_ok, n_total, duration, deadline_ms):
    """Deadline accounting for drafter rounds. Failed / unanswered rounds count as misses."""
    on_time = sum(1 for v in e2e_ms_ok if v <= deadline_ms)
    out["deadline_ms"] = deadline_ms
    out["miss_frac"] = round(1 - on_time / n_total, 5) if n_total else None
    out["goodput_per_s"] = round(on_time / duration, 3) if duration else None
    return out


def write_out(path, recs, summary):
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    with open(path + ".summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary), flush=True)
