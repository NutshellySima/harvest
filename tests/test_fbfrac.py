#!/usr/bin/env python3
"""Unit tests of the partial-release decision logic of draftsrv2.py (KIT_GATE_FB_FRAC / KIT_GATE_FB_BUDGET):
FracRelease (which eligible pieces go onto the fall-back partition) and FracBudget (f from the host's recent p99).
No GPU and no torch needed: the two classes and their constants are taken out of draftsrv2.py by their syntax tree.

  python3 tests/test_fbfrac.py          (exit 1 on a failed check)

Piece lists: kinds exactly as SegDrafter.plist0 / plist name them; durations are plausible values (ms) from the
mode.sh comments (EAGLE-3 128 streams, arows=16 voc=2: one-pass attention 0.0069 ms per row + 0.005, vocabulary
projection 0.30 ms unsplit), not measurements."""
import ast
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("FBFRAC_SRC") or os.path.join(os.path.dirname(HERE), "draftsrv2.py")


def load():
    tree = ast.parse(open(SRC).read(), SRC)
    keep_names = {"FB_COST_CLASS", "FB_CLASS_UNKNOWN", "FB_NCLASS", "FB_W_DEFAULT"}
    body = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in keep_names for t in node.targets):
            body.append(node)
        elif isinstance(node, ast.ClassDef) and node.name in ("FracRelease", "FracBudget"):
            body.append(node)
    mod = ast.Module(body=body, type_ignores=[])
    ns = {"math": math}
    exec(compile(mod, SRC, "exec"), ns)
    return ns


NS = load()
FracRelease, FracBudget, COST = NS["FracRelease"], NS["FracBudget"], NS["FB_COST_CLASS"]
FAIL = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL.append(msg)


# --- realistic rounds: a list of units (one CUDA-graph unit = one launch()), each a list of (kind, seconds) ----------
def eagle_round(B=128, steps=6, arows=16, voc=2):
    ra = (0.0069 * arows + 0.005) / 1e3
    out = []
    for j in range(steps):
        u = [("af", 0.06e-3)] * (B // 32) if j == 0 else []
        u += [("rq", 0.05e-3)] + [("ra", ra)] * (B // arows) + [("ro", 0.04e-3)]
        u += [("1", 0.15e-3), ("2", 0.08e-3)]
        u += [("ln", 0.01e-3)] + [("lv", 0.30e-3 / voc)] * voc + [("lf", 0.005e-3)]
        out.append(u)
    return out


def dspark_round(B=64, layers=5, arows=16, mlp=2, voc=2, G=7):
    out = [("inj", 0.20e-3)]
    for _ in range(layers):
        out += [("dq", 0.08e-3)] + [("da", 0.10e-3)] * (B // arows) + [("do", 0.05e-3)]
        out += [("dm", 0.10e-3)] * mlp + [("dd", 0.06e-3)] * mlp
    out += [("lmn", 0.01e-3)] + [("lmv", 0.25e-3)] * voc
    out += [("h0", 0.02e-3)] + [("hd", 0.03e-3)] * (G - 1) + [("hc", 0.02e-3)]
    return [out]                                    # a block drafter: the whole block is one unit


def standalone_round(B=32, layers=28, arows=16, voc=2, steps=4):
    out = []
    for _ in range(steps):
        u = [("emb", 0.005e-3)]
        for _ in range(layers):
            u += [("dq", 0.02e-3)] + [("da", 0.03e-3)] * (B // arows) + [("do", 0.015e-3)] + [("dm", 0.04e-3), ("dd", 0.03e-3)]
        u += [("lmn", 0.005e-3)] + [("lmv", 0.12e-3)] * voc + [("lmf", 0.003e-3)]
        out.append(u)
    return out


ROUNDS = {"eagle3": eagle_round(), "dspark": dspark_round(), "standalone": standalone_round()}


class Checked(FracRelease):
    """FracRelease that verifies the class order at EVERY decision: with 0 < f < 1 a class cheaper than the current
    marginal class is always released and a more expensive one never."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.viol = 0

    def decide(self, kind, w):
        m, c = self.m, self.cls(kind)
        go = super().decide(kind, w)
        if 0.0 < self.f < 1.0 and kind not in self.deny and ((c < m and not go) or (c > m and go)):
            self.viol += 1
        return go


def busy_mask(n, seed, p_start=0.04, mean_len=8):
    """STATIC eligibility pattern (stress test): busy episodes of geometric length over the piece sequence, ~30 % of
    pieces, independent of the decisions. (Random numbers here only make the TEST's host pattern; the decision logic
    itself uses none.)"""
    rng, m, left = random.Random(seed), [], 0
    for _ in range(n):
        if left == 0 and rng.random() < p_start:
            left = 1 + int(rng.expovariate(1.0 / mean_len))
        m.append(left > 0)
        left = max(0, left - 1)
    return m


def flat(rnd):
    return [p for u in rnd for p in u]


def simulate(f, rnd, rounds=20, deny=(), seed=0, extra_kind=None, fr=None):
    """Static mask: rnd = one round as a list of units; FracRelease.unit() at the start of every unit with the whole
    round as the plan scope (as SegServer.launch does). Returns (FracRelease, decisions, eligible / released per class)."""
    fr = fr or Checked(f, deny)
    units = [list(u) for u in rnd]
    if extra_kind:                                  # a few pieces of an unknown kind
        units = [[(extra_kind, 0.05e-3) if i % 50 == 0 else p for i, p in enumerate(u)] for u in units]
    seq = [(i == 0, p) for _ in range(rounds) for u in units for i, p in enumerate(u)]
    mask = busy_mask(len(seq), seed)
    dec, el, rl = [], [0.0] * 4, [0.0] * 4
    for (first, (k, w)), e in zip(seq, mask):
        if first:
            fr.unit("round", lambda: flat(units))
        if not e:
            continue
        go = fr.decide(k, w)
        dec.append((k, go))
        if k in deny:                               # refused and not counted
            continue
        c = FracRelease.cls(k)
        el[c] += w
        rl[c] += w if go else 0.0
    return fr, dec, el, rl




def simulate_time(f, rnd, rounds=20, seed=0, host=(1.5e-3, 4e-3), slow=1.4, deny=(), fr=None):
    """Time-based: the host alternates busy (host[0] s, +-20 %) and idle (exponential, mean host[1] s); the drafter
    runs its rounds back to back. A piece that starts while the host is busy is eligible (patience 0, sat 1.1): released
    -> it runs on the partition (slow x its duration); held -> the drafter waits for the host to go idle (level 2) and
    then runs it on the whole card. This is the feedback launch() has: a held piece ends the eligible run."""
    rng = random.Random(seed)
    eps, t = [], 0.0
    while t < 10.0:
        t += rng.expovariate(1.0 / host[1])
        d = host[0] * (0.8 + 0.4 * rng.random())
        eps.append((t, t + d))
        t += d
    fr = fr or Checked(f, deny)
    el, rl, now, k = [0.0] * 4, [0.0] * 4, 0.0, 0
    units = [list(u) for u in rnd]
    for _ in range(rounds):
        for u in units:
            fr.unit("round", lambda: flat(units))
            for kind, w in u:
                while k < len(eps) and eps[k][1] <= now:
                    k += 1
                busy = k < len(eps) and eps[k][0] <= now < eps[k][1]
                if busy and kind not in deny:
                    go = fr.decide(kind, w)
                    c = FracRelease.cls(kind)
                    el[c] += w
                    if go:
                        rl[c] += w
                        now += slow * w
                    else:
                        now = eps[k][1] + w
                elif busy:
                    now = eps[k][1] + w
                else:
                    now += w
    return fr, el, rl, now


def main():
    print("1. f = 0 / f = 1 reproduce level 2 ('never') / level 3 ('always'), every kind incl. unknown ones")
    for name, rnd in ROUNDS.items():
        for f, want in ((0.0, False), (1.0, True)):
            fr, dec, _, _ = simulate(f, rnd, extra_kind="???")
            check(all(go is want for _, go in dec) and len(dec) > 0,
                  f"{name} f={f:.0f}: {len(dec)} eligible pieces, all {'released' if want else 'held'}")
        # also the K/V-sync graph / an unsplit unit: kind None
        check(FracRelease(1.0).decide(None, 1e-3) and not FracRelease(0.0).decide(None, 1e-3), f"{name}: kind None at f=1 / f=0")

    def cs(el, rl):
        return "/".join("%.2f" % (r / e) if e else "-" for r, e in zip(rl[:3], el[:3]))

    def leak(el, rl):
        """Largest share of a more expensive class while a cheaper one is below 0.99 (aggregate class-order leak)."""
        sh = [r / e if e else None for r, e in zip(rl[:3], el[:3])]
        return max([sh[b] for a in range(3) for b in range(a + 1, 3)
                    if sh[a] is not None and sh[b] is not None and sh[a] < 0.99] or [0.0])

    print("2. f = 0.3 / 0.6 / 0.8 over 20 rounds, STATIC eligibility pattern (independent of the decisions; coarse busy")
    print("   episodes over the piece sequence, ~30 % of pieces): released share within 2 points, class order checked at")
    print("   every decision")
    for name, rnd in ROUNDS.items():
        for f in (0.3, 0.6, 0.8):
            for seed in (0, 1, 2):
                fr, dec, el, rl = simulate(f, rnd, seed=seed)
                sh = sum(rl) / sum(el)
                check(abs(sh - f) <= 0.02 and fr.viol == 0 and abs(fr.share() - sh) < 1e-12,
                      f"{name} f={f} seed {seed}: share {sh:.4f} (|err| {abs(sh - f):.4f}); class shares attn/mlp/vocab "
                      f"{cs(el, rl)}; order violations {fr.viol}; aggregate leak {leak(el, rl):.2f}")

    print("3. TIME-BASED model with the feedback launch() has (a held piece waits for the host to go idle, which ends the")
    print("   run of eligible pieces of that host batch): ResNet-50-like host (busy 1.5 ms +-20 %, idle ~exp 4 ms), BERT-like")
    print("   host (busy 8 ms, idle ~exp 25 ms). Asserted: within 2 points after 200 rounds (BERT-like: 1000, it is busy")
    print("   less often), no order violation at any decision. Reported only: the same after 20 rounds, and the plan alone")
    allr = []
    for hname, host, R in (("resnet-like", (1.5e-3, 4e-3), 200), ("bert-like", (8e-3, 25e-3), 1000)):
        for name, rnd in ROUNDS.items():
            for f in (0.3, 0.6, 0.8):
                for seed in (0, 1, 2):
                    fr, el, rl, T = simulate_time(f, rnd, rounds=R, seed=seed, host=host)
                    sh = sum(rl) / sum(el)
                    fr2, el2, rl2, T2 = simulate_time(f, rnd, rounds=20, seed=seed, host=host)
                    sh2 = sum(rl2) / sum(el2) if sum(el2) else float("nan")
                    allr.append((abs(sh - f), leak(el, rl), abs(sh2 - f)))
                    check(abs(sh - f) <= 0.02 and fr.viol == 0 and fr2.viol == 0,
                          f"{hname} {name} f={f} seed {seed}: {R} rounds share {sh:.4f} (|err| {abs(sh - f):.4f}), class "
                          f"shares {cs(el, rl)}, leak {leak(el, rl):.2f}, {1e3 * sum(el):.0f} ms eligible, fe {fr.fe:.2f} | "
                          f"20 rounds: share {sh2:.3f} ({1e3 * sum(el2):.1f} ms eligible)")
    e1 = sorted(x[0] for x in allr); e2 = sorted(x[2] for x in allr)
    print(f"     summary: long runs max |err| {e1[-1]:.3f}, mean leak {sum(x[1] for x in allr) / len(allr):.3f}, max leak "
          f"{max(x[1] for x in allr):.2f}; 20 rounds: median |err| {e2[len(e2) // 2]:.3f}, max {e2[-1]:.3f}, "
          f"{sum(e > 0.02 for e in e2)}/{len(e2)} beyond 2 points")
    print("   convergence (time-based, ResNet-like host, seed 5): cumulative share after 1, 2, 3, 5, 10, 20, 50, 100, 200 rounds")
    for name, rnd in ROUNDS.items():
        for f in (0.3, 0.6):
            msg = []
            for r in (1, 2, 3, 5, 10, 20, 50, 100, 200):
                fr, el, rl, _ = simulate_time(f, rnd, rounds=r, seed=5)
                msg.append("%.3f" % (sum(rl) / sum(el) if sum(el) else 0))
            print(f"     {name} f={f}: {', '.join(msg)}")
    print("   the plan alone (KIT_GATE_FB_FRAC_LOOP=off), time-based, ResNet-like host, 200 rounds, seed 0:")
    for name, rnd in ROUNDS.items():
        out = []
        for f in (0.3, 0.6, 0.8):
            fr0, el, rl, _ = simulate_time(f, rnd, rounds=200, seed=0, fr=Checked(f, scale=float("inf"), tau=0.0))
            out.append("f %.1f -> share %.3f leak %.2f" % (f, sum(rl) / sum(el), leak(el, rl)))
        print(f"     {name}: {'; '.join(out)}")

    print("4. denied kinds: never released and not counted as eligible")
    deny = ("ln", "lv", "lf")
    fr, dec, el, rl = simulate(0.6, ROUNDS["eagle3"], deny=deny)
    check(not any(go for k, go in dec if k in deny), "eagle3 f=0.6 deny ln-lv-lf: no denied piece released")
    check(fr.elig[2] == 0.0 and fr.rel[2] == 0.0, f"eagle3 deny: vocabulary class eligible time {fr.elig[2]} (0 = not counted)")
    check(abs(fr.share() - 0.6) <= 0.02, f"eagle3 deny: share of the rest {fr.share():.4f}")
    fr1, dec1, _, _ = simulate(1.0, ROUNDS["eagle3"], deny=deny)
    check(all(go for k, go in dec1 if k not in deny) and not any(go for k, go in dec1 if k in deny),
          "eagle3 f=1 + deny = today's level 3 with fbdeny (all others released)")

    print("5. deterministic: the same inputs give the same decisions")
    a = simulate(0.45, ROUNDS["dspark"], seed=3)[1]
    b = simulate(0.45, ROUNDS["dspark"], seed=3)[1]
    check(a == b, f"dspark f=0.45: {len(a)} decisions identical in two runs")

    print("6. kind -> class map covers every piece kind of the three drafters")
    kinds = {k for rnd in ROUNDS.values() for u in rnd for k, _ in u} | {"0", "3", "aq", "as", "am", "av", "ao", "attn", "mlp",
                                                              "layers", "lm", "head"}
    missing = sorted(k for k in kinds if k not in COST)
    check(not missing, f"all {len(kinds)} kinds mapped (missing: {missing or '-'}); unknown -> class {NS['FB_CLASS_UNKNOWN']}")

    print("7. budget controller on a synthetic host: p99 / p99 alone = 1 + 0.10 x (largest f seen by its last 512 requests)")

    def run_budget(budget, rate, T, f0=0.0, fmax=1.0, margin=0.01, period=2.0, pub_none=False, noise=0.0, seed=0):
        solo = 2.0                                   # ms; a power of two: p99 / solo is exact
        ctl = FracBudget(budget, solo, f0=f0, fmax=fmax, period=period, margin=margin)
        rng = random.Random(seed)
        dt, t, hist, pub, next_pub, n_pubs = 0.01, 0.0, [], (0.0, 0.0), 64.0 / rate, 0
        traj, f_used = [], ctl.f
        while t < T:
            hist.append((t, f_used))
            if not pub_none and t >= next_pub:       # the host republishes after every 64 requests
                next_pub += 64.0 / rate
                win = 512.0 / rate
                fw = max(f for (ts, f) in hist[-int(win / dt) - 1:])
                x = 1.0 + 0.10 * fw
                if noise:
                    x *= 1.0 + rng.gauss(0.0, noise)
                n_pubs += 1
                # p99 in ms, and a slack against some SLO: the pair changes with every publication
                pub = (1.0 - x * solo / (budget * solo) + 1e-9 * n_pubs, x * solo)
            nf = ctl.update(t, pub)
            if nf is not None:
                traj.append((round(t, 2), round(nf, 3)))
            f_used = ctl.f
            t += dt
        return ctl, traj

    for budget, want in ((1.03, 0.3), (1.05, 0.5), (1.10, 1.0), (1.15, 1.0)):
        for margin in (0.01, 0.0):
            ctl, traj = run_budget(budget, 1000.0, 120.0, margin=margin)
            rf = 1.0 + 0.10 * ctl.f
            late = [m for m in traj if m[0] > 60.0]
            ok = rf <= budget + 1e-12 and ctl.f >= want - 0.1 - 1e-9 and not late
            check(ok, f"budget {budget} margin {margin} @1000 req/s: final f {ctl.f:.3f} (largest f under the budget "
                      f"{want}), p99 x{rf:.3f}, mean f {ctl.mean_f():.3f}, moves {traj[:8]}{' ...' if len(traj) > 8 else ''}, "
                      f"down {ctl.n_down}, no moves after 60 s: {not late}")
    ctl, traj = run_budget(1.05, 30.0, 300.0)
    check(ctl.f >= 0.4 - 1e-9 and 1 + 0.1 * ctl.f <= 1.05 + 1e-12,
          f"budget 1.05 @30 req/s (BERT-like): final f {ctl.f:.3f}, moves {traj} (one move per >= 8 publications "
          f"= 512 requests ~ 17 s), holds {ctl.n_hold}")
    ctl, traj = run_budget(1.05, 1000.0, 60.0, f0=1.0, fmax=1.0)
    check(ctl.n_down >= 1 and 1 + 0.1 * ctl.f <= 1.05 + 1e-12 and ctl.f <= 1.0,
          f"KIT_GATE_FB_FRAC=1 as start and ceiling, budget 1.05: moves {traj}, final f {ctl.f:.3f}")
    ctl, traj = run_budget(1.05, 1000.0, 60.0, f0=0.3, fmax=0.3)
    check(ctl.f <= 0.3 + 1e-12 and not ctl.n_down, f"KIT_GATE_FB_FRAC=0.3 ceiling, budget 1.05: final f {ctl.f:.3f}, moves {traj}")

    print("8. too few samples: f is held")
    ctl, traj = run_budget(1.05, 5.0, 100.0)
    check(ctl.f == 0.0 and not traj and ctl.n_hold >= 40,
          f"5 req/s for 100 s (< 8 publications = 512 requests): f {ctl.f}, moves {traj}, holds {ctl.n_hold}")
    ctl, traj = run_budget(1.05, 1000.0, 60.0, pub_none=True)
    check(ctl.f == 0.0 and not traj, f"host never publishes a p99 (no KIT_SLO_MS): f {ctl.f}, holds {ctl.n_hold}")

    print("9. (report only) noise: p99 ratio x (1 + N(0, 0.01)) per publication, budget 1.05, 1000 req/s, 300 s")
    for seed in range(3):
        ctl, traj = run_budget(1.05, 1000.0, 300.0, noise=0.01, seed=seed)
        print(f"     seed {seed}: final f {ctl.f:.3f}, mean f {ctl.mean_f():.3f}, down {ctl.n_down}, up {ctl.n_up}, holds {ctl.n_hold}")

    print("\n%s" % ("ALL OK" if not FAIL else f"{len(FAIL)} FAILED"))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
