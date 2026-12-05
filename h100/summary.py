#!/usr/bin/env python3
"""Tables for the H100 round (h100/first.sh). Only reads results/.
  summary.py table <TAG>          drafters alone, hosts alone, shared runs, how many batches fit, and how many requests per deadline fit
  summary.py check results/<run>  verdict for the short pipeline check (exit 1 on failure)
Definitions: host ratio = host p99 / p99 of the solo-host run in the same directory. on time = mean draft tokens that were back before the
deadline / the drafter's full round, 7 for DSpark and 6 for EAGLE-3 (a late round counts 0). A load passes when on time >= 97 % and the ratio is <= the limit (1.20 main, 1.10 also shown)."""
import glob, json, os, re, sys

FULL, ONTIME, LIMITS = {"dspark": 7, "eagle3": 6}, 0.97, (1.10, 1.20)
K = FULL["dspark"]          # the check runs DSpark


def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def segs(run):
    """[(mode dir, load dir, meta, host summary, guest summary)]"""
    out = []
    for mp in sorted(glob.glob(f"{run}/*/*/meta.json")):
        d = os.path.dirname(mp)
        out.append((os.path.basename(os.path.dirname(d)), os.path.basename(d), load(mp) or {},
                    load(d + "/host.jsonl.summary.json"), load(d + "/guest.jsonl.summary.json")))
    return out


def label(mode):
    if mode.startswith("mps-pct"):
        return f"direct sharing, drafter capped at {mode[7:]}% of the SMs"
    return {"solo-host": "host alone", "mps": "direct sharing"}.get(mode) or \
        ("yield, not cut" if "coarse=1" in mode else variant(mode))


BASE = [dict(arows="16", mlp="4", voc="16", sync="tick", gq="1", shim="drive"), dict(arows="16", voc="2", sync="tick", plan="1", shim="drive")]
WHAT = {"arows=32": "coarser pieces", "arows=8": "finer pieces", "sync=event": "pieces waited for, not timed", "plan=1": "planning counts the time spent yielding",
        "shim=": "flag raised by the host's own code"}


def variant(mode):
    """A yielding mode in words: the full setting, or what is different from it."""
    o = dict(kv.split("=", 1) for kv in mode.split("maxb=", 1)[-1].split("+")[1:] if "=" in kv)
    if o in BASE:
        return "full setting"
    base = BASE[0] if "mlp" in o else BASE[1]
    if "hsm" in o:
        return f"full setting + compute units beyond the host's first {o['hsm']}"
    diff = [f"{k}={o.get(k, '')}" for k in sorted(set(o) | set(base)) if o.get(k) != base.get(k)]
    words = [WHAT[d] for d in diff if d in WHAT]
    return "full setting, but " + (", ".join(words) if words else " ".join(diff))


def flag(m, h, g):
    e = []
    if (m.get("contaminated_by") or "").strip():
        e.append("OTHER USER ON GPU")
    for n, s in (("host", h), ("drafter", g)):
        if s and n == "host" and s.get("n_err"):
            e.append(f"{n} errors {s['n_err']}")
        if s and (s.get("client_lag_p99_ms") or 0) > (1 if n == "host" else 4):      # a batch of 128 draft requests takes 1-2 ms to send
            e.append(f"{n} load generator late by {s['client_lag_p99_ms']} ms (CPU contention?)")
    return "; ".join(e)


def table(tag):
    print("## drafters alone (piece profile)\n")
    for p in sorted(glob.glob(f"results/{tag}-drafter/*.log")):
        hit = [ln.strip()[:400] for ln in open(p, errors="replace") if "PIECES" in ln or "Error" in ln]
        print(f"- {os.path.basename(p)[:-4]}: " + (" | ".join(hit) or "NO RESULT, see the log"))
    print("\n## hosts alone\n\n| run | requests/s | p50 ms | p99 ms | mean batch | errors | GPU util % | notes |\n|---|---|---|---|---|---|---|---|")
    for run in sorted(glob.glob(f"results/{tag}-host-*") + glob.glob(f"results/{tag}-share-*")):
        for mode, ld, m, h, g in segs(run):
            if mode == "solo-host" and h:
                u = []
                for ln in open(f"{run}/{mode}/{ld}/gpu.csv"):
                    try:
                        u.append(float(ln.split(",")[1]))
                    except (ValueError, IndexError):
                        pass
                print(f"| {os.path.basename(run)} | {h.get('req_per_s')} | {h.get('e2e_p50_ms')} | {h.get('e2e_p99_ms')} | {h.get('batch_mean')} | "
                      f"{h.get('n_err')} | {sum(u) / max(1, len(u)):.0f} | {flag(m, h, None)} |")
    print("\n## shared runs\n\n| run | way of sharing | batches per deadline | host p99 ms | host ratio | on time | full rounds | round p50 / p99 ms | notes |\n"
          "|---|---|---|---|---|---|---|---|---|")
    fit, most, rfit, rmost = {}, {}, {}, {}
    for run in sorted(glob.glob(f"results/{tag}-share-*")):
        ss, name = segs(run), os.path.basename(run)
        solo = [h for mode, _, _, h, _ in ss if mode == "solo-host" and h]
        for mode, ld, m, h, g in ss:
            if mode == "solo-host":
                continue
            n = int(re.match(r"open-(\d+)", ld).group(1)) / int(m.get("guest_batch") or 64)
            if not (h and g and solo):
                print(f"| {name} | {label(mode)} | {n:g} | FAILED, see {run}/{mode} |||||| |")
                continue
            r, ot = h["e2e_p99_ms"] / solo[-1]["e2e_p99_ms"], (g.get("tok_mean") or 0) / FULL[m["guest"]]
            most[(name, label(mode))] = max(n, most.get((name, label(mode)), 0))
            print(f"| {name} | {label(mode)} | {n:g} | {h['e2e_p99_ms']} | {r:.2f} | {100 * ot:.1f}% | {100 * (g.get('full_frac') or 0):.1f}% | "
                  f"{g.get('e2e_p50_ms')} / {g.get('e2e_p99_ms')} | {flag(m, h, g)} |")
            f = fit.setdefault((name, label(mode)), {L: 0 for L in LIMITS})
            rk, nr = (re.sub(r"-b\d+", "", name), label(mode)), reqs(ld)      # requests per deadline, over all batch sizes of a run family
            rf = rfit.setdefault(rk, {L: 0 for L in LIMITS})
            rmost[rk] = max(nr, rmost.get(rk, 0))
            for L in LIMITS:
                if r <= L and ot >= ONTIME:
                    f[L] = max(f[L], n)
                    rf[L] = max(rf[L], nr)
    print("\n## drafter on an otherwise empty card\n\n| run | batches per deadline | on time | round p50 / p99 ms | notes |\n|---|---|---|---|---|")
    ded, rded = {}, {}
    for run in sorted(glob.glob(f"results/{tag}-alone-*")):
        for mode, ld, m, h, g in segs(run):
            n = int(re.match(r"open-(\d+)", ld).group(1)) / int(m.get("guest_batch") or 64)
            if not g:
                print(f"| {os.path.basename(run)} | {n:g} | FAILED, see {run} | | |")
                continue
            ot = (g.get("tok_mean") or 0) / FULL[m["guest"]]
            print(f"| {os.path.basename(run)} | {n:g} | {100 * ot:.1f}% | {g.get('e2e_p50_ms')} / {g.get('e2e_p99_ms')} | {flag(m, None, g)} |")
            k = os.path.basename(run)
            ded.setdefault(k, [0, 0])[1] = max(n, ded.get(k, [0, 0])[1])
            rk = re.sub(r"-b\d+", "", k)
            rded.setdefault(rk, [0, 0])[1] = max(reqs(ld), rded.get(rk, [0, 0])[1])
            if ot >= ONTIME:
                ded[k][0] = max(ded[k][0], n)
                rded[rk][0] = max(rded[rk][0], reqs(ld))
    plus = lambda v, top: f"{v:g}" + ("+" if v and v >= top else "")
    print("\n## batches that fit (a + means the largest number that was tried still fits: repeat with a larger one in SETS)\n\n"
          "| run | way of sharing | " + " | ".join(f"host <= {L:.2f}x" for L in LIMITS) + " |\n|---|---|" + "---|" * len(LIMITS))
    for k, (v, top) in ded.items():
        print(f"| {k} | no host | " + " | ".join([plus(v, top)] * len(LIMITS)) + " |")
    for key, f in fit.items():
        print(f"| {key[0]} | {key[1]} | " + " | ".join(plus(f[L], most[key]) for L in LIMITS) + " |")
    print("\n## requests per deadline that fit (largest over all batch sizes tried; a + means the largest that was tried still fits)\n\n"
          "| runs | way of sharing | " + " | ".join(f"host <= {L:.2f}x" for L in LIMITS) + " |\n|---|---|" + "---|" * len(LIMITS))
    for k, (v, top) in rded.items():
        print(f"| {k} | no host | " + " | ".join([plus(v, top)] * len(LIMITS)) + " |")
    for key, f in rfit.items():
        print(f"| {key[0]} | {key[1]} | " + " | ".join(plus(f[L], rmost[key]) for L in LIMITS) + " |")


def reqs(ld):
    return int(re.match(r"open-(\d+)", ld).group(1))


def check(run):
    bad, ss = [], segs(run)
    solo = [h for mode, _, _, h, _ in ss if mode == "solo-host" and h]
    sh = [(h, g) for mode, _, _, h, g in ss if mode != "solo-host" and h and g]
    if not solo or not solo[-1].get("n_ok"):
        bad.append("the host alone gave no result (see solo-host/host.server.log)")
    if not sh or not sh[0][1].get("n_ok"):
        bad.append("the shared run gave no result (see x-gate*/host.server.log and guest.server.log)")
    elif solo:
        print(f"host p99 alone {solo[-1]['e2e_p99_ms']} ms, shared {sh[0][0]['e2e_p99_ms']} ms; drafter round p99 {sh[0][1]['e2e_p99_ms']} ms, "
              f"mean tokens on time {sh[0][1].get('tok_mean')} of {K}")
    txt = open(f"{run}/flag.txt").read() if os.path.exists(f"{run}/flag.txt") else ""
    up, la = re.search(r"exact ([0-9.]+)%", txt), re.search(r"per second: (\d+) launches", txt)
    sy = re.search(r"(\d+) sync returns", txt)
    if not (up and la and sy):
        bad.append("the host flag was not sampled (flag.txt)")
    elif not (int(la.group(1)) > 0 and int(sy.group(1)) > 0 and 0.5 < float(up.group(1)) < 95):
        bad.append(f"the host flag does not follow the GPU work: up {up.group(1)}% of the time, {la.group(1)} launches/s, {sy.group(1)} sync returns/s. "
                   "The drafter would not yield correctly; do NOT run 'share' (the shim does not see this TensorRT build's CUDA calls)")
    print("CHECK " + ("FAILED: " + " | ".join(bad) if bad else "OK"))
    sys.exit(bool(bad))


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("table", "check"):
        sys.exit(__doc__)
    {"table": table, "check": check}[sys.argv[1]](sys.argv[2])
