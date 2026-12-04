#!/usr/bin/env python3
"""Tests of draftsrv2.py --fine-inj (DSpark's injection piece "inj" cut into "injf" = fc + block input and one "injk" per
layer = that layer's K / V of the accepted tokens). CPU only, needs torch (no GPU):

  (a) tiny DSpark drafters built through the real draftsrv2.SegDrafter (DRAFTERS patched with small shapes, float32
      weights), --seg fine --fine-arows: for batch sizes 1, 16, 64 and block widths with accepted >= width and < width,
      (a1) after the injection pieces alone the K / V caches, s_x (block input) and every other state are BIT-identical
      to the uncut "inj" piece; (a2) after a full round the drafted tokens, caches and carried state are bit-identical;
      also with --fine-mlp / --fine-vocab / --attn-grouped on top;
  (b) piece lists: with the switch off plist() is exactly what the unmodified code built (reference copy of that branch
      below), for DSpark and standalone, several batch sizes / widths; with it on, "inj" is replaced by "injf" + one
      "injk" per layer and nothing else moves; the new kinds have fall-back cost classes (not FB_CLASS_UNKNOWN);
  (c) refused (SystemExit "ERROR --fine-inj ...") for standalone, EAGLE-3, DFlash and for DSpark without the --fine-arows
      cut (--seg step, --fine-layers, --fine-sub); switch off builds normally, allocates no s_f; argparse default off.

  <python with torch> tests/test_fine_inj.py          (exit 1 on a failed check)
"""
import argparse
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import torch                      # noqa: E402

import draftsrv                   # noqa: E402
import draftsrv2                  # noqa: E402

FAIL = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL.append(msg)


TINY = {
    # DSpark head ratio 32 / 8, block 7 (3 layers: several injk pieces)
    "t-dspark": dict(kind="dspark", hidden=64, heads=32, kv_heads=8, head_dim=8, inter=96, layers=3, vocab=300,
                     block=7, markov_rank=8, target_feats=5, qk_norm=True),
    "t-qwen": dict(kind="standalone", hidden=64, heads=16, kv_heads=8, head_dim=8, inter=96, layers=3, vocab=300,
                   qk_norm=True, steps=3),
    "t-eagle3": dict(kind="eagle3", hidden=64, heads=8, kv_heads=2, head_dim=16, inter=96, layers=1, vocab=300,
                     draft_vocab=100, target_feats=3, qk_norm=False, steps=3),
    "t-dflash": dict(kind="dflash", hidden=64, heads=8, kv_heads=2, head_dim=16, inter=96, layers=2, vocab=300,
                     block=8, target_feats=5, qk_norm=True),
}


def mk_args(drafter, B, seg="fine", arows=0, mlp=0, voc=0, layers=0, sub=False, rows=0, grouped=False, inj=None,
            accept=4):
    ns = argparse.Namespace(
        drafter=drafter, max_batch=B, ctx=20, accept=accept, steps=0, seg=seg, fine_rows=rows, fine_ctx=0,
        fine_vocab=voc, fine_arows=arows, fine_mlp=mlp, fine_align=False, fine_layers=layers, fine_sub=sub, conf=False,
        lean_extend=False, kv_streams=0, rows=0, jacobi=-1, refresh=-1, eager=False, attn_grouped=grouped)
    if inj is not None:                       # None: an older Namespace without the field
        ns.fine_inj = inj
    return ns


def build(drafter, B, inj, **kw):
    torch.manual_seed(0)
    return draftsrv2.SegDrafter(drafter, mk_args(drafter, B, inj=inj, **kw), torch.device("cpu"))


def state(m):
    st = dict(out=m.out.clone(), kc=[x.clone() for x in m.kc], vc=[x.clone() for x in m.vc])
    for name in ("s_x", "s_ao2", "s_base", "s_q2", "s_hn2", "s_act2", "s_prev", "s_lat", "s_tok"):
        if hasattr(m, name):
            st[name] = getattr(m, name).clone()
    return st


def same(a, b):
    """Bit-identical (shape, dtype and every element, incl. NaN positions) for tensors / lists of tensors."""
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a.shape == b.shape and a.dtype == b.dtype and bool(torch.equal(a, b))


def n_inj(pl):
    return sum(1 for pc in pl if pc[0] in ("inj", "injf", "injk"))


# ------------------------------------------------------------------------------------------------------------ (a)
def test_rounds():
    print("(a) DSpark --fine-arows: injection pieces and full rounds, --fine-inj on vs off (tiny shapes, float32, CPU)")
    S = 64
    variants = [("--fine-arows 16", dict(arows=16)),
                ("--fine-arows 4 --fine-mlp 2 --fine-vocab 3", dict(arows=4, mlp=2, voc=3)),
                ("--fine-arows 8 --attn-grouped", dict(arows=8, grouped=True))]
    for label, kw in variants:
        for accept in (4, 8):
            for b in (1, 16, 64):
                for G in (7, 3):
                    tag = f"{label} accept {accept} b {b} width {G} (acc {'>=' if accept >= G else '<'} G)"
                    m_off = build("t-dspark", S, False, accept=accept, **kw)
                    m_on = build("t-dspark", S, True, accept=accept, **kw)
                    check(same(m_on.feats, m_off.feats) and same(m_on.ids, m_off.ids) and
                          same(m_on.layers[0].wqkv, m_off.layers[0].wqkv) and same(m_on.fc, m_off.fc),
                          f"{tag}: same random weights / inputs in both builds")
                    pl_off, pl_on = m_off.plist(b, G), m_on.plist(b, G)
                    k_off, k_on = n_inj(pl_off), n_inj(pl_on)
                    with torch.inference_mode():
                        for pc in pl_off[:k_off]:
                            m_off.micro(b, G, *pc)
                        for pc in pl_on[:k_on]:
                            m_on.micro(b, G, *pc)
                    s_off, s_on = state(m_off), state(m_on)
                    diff = [n for n in s_off if not same(s_on[n], s_off[n])]
                    check(not diff, f"{tag}: after the {k_on} injection pieces (vs 1) caches, s_x and all state "
                                    f"bit-identical{' (differ: %s)' % diff if diff else ''}")
                    with torch.inference_mode():
                        for pc in pl_off[k_off:]:
                            m_off.micro(b, G, *pc)
                        for pc in pl_on[k_on:]:
                            m_on.micro(b, G, *pc)
                    s_off, s_on = state(m_off), state(m_on)
                    check(same(s_on["out"][:b, :G], s_off["out"][:b, :G]), f"{tag}: drafted tokens equal")
                    diff = [n for n in s_off if not same(s_on[n], s_off[n])]
                    check(not diff, f"{tag}: after the full round caches and carried state bit-identical"
                                    f"{' (differ: %s)' % diff if diff else ''}")
                    # the switch really did something: the pieces ran, s_f holds the fc output of the b streams
                    check(sum(1 for pc in pl_on if pc[0] == "injk") == len(m_on.layers) and
                          not bool((m_on.s_f[:b] == 0).all()), f"{tag}: injf / injk pieces ran (s_f written)")


# ------------------------------------------------------------------------------------------------------------ (b)
def ref_plist_arows2(m, b, G=None):
    """Verbatim copy of the --fine-arows branch of SegDrafter.plist BEFORE --fine-inj was added (the reference)."""
    n = -(-b // m.fine_arows2)
    st = -(-b // n)
    rr = [(r, min(b, r + st)) for r in range(0, b, st)]
    N, nl = m.fine_mlp, len(m.layers)
    out = [("inj",)] if m.kind == "dspark" else [("emb",)]
    for i in range(nl):
        out += [("dq", i)] + [("da", i, a, z) for a, z in rr] + [("do", i)]
        out += [("dm", i, c, N) for c in range(N)] + [("dd", i, c, N) for c in range(N)]
    V, M = m.lm.shape[0], m.fine_vocab2
    if M > 1:
        sv = -(-V // M)
        out += [("lmn",)] + [("lmv", v, min(V, v + sv)) for v in range(0, V, sv)]
        out += [("lmf",)] if m.kind == "standalone" else []
    else:
        out.append(("lm", 0, b))
    if m.kind == "dspark":
        out += [("h0",)] + [("hd", g) for g in range(1, G or m.steps)] + [("hc",)]
    return out


def test_plist():
    print("(b) piece lists: unchanged with the switch off, inj -> injf + injk x layers with it on")
    for drafter in ("t-dspark", "t-qwen"):
        for kw in (dict(arows=16), dict(arows=4, mlp=2, voc=3), dict(arows=1, mlp=3)):
            for inj in (False, None):         # None: Namespace without the field (older callers)
                m = build(drafter, 64, inj, **kw)
                ok = all(m.plist(b, G) == ref_plist_arows2(m, b, G) for b in (1, 5, 16, 63, 64) for G in (None, 7, 5, 3, 2))
                check(ok and not hasattr(m, "s_f") and m.fine_inj is False,
                      f"{drafter} {kw} fine_inj={inj}: plist identical to the unmodified branch, no s_f allocated")
    for drafter, kw in (("t-dspark", dict(seg="step")), ("t-dspark", dict(layers=1)), ("t-dspark", dict(sub=True, rows=4)),
                        ("t-qwen", dict(layers=2)), ("t-eagle3", dict()), ("t-eagle3", dict(rows=4))):
        m = build(drafter, 16, False, **kw)
        pls = [m.plist(b) if m.stepwise else m.plist(b, 7) for b in (1, 16)] if m.fine else []
        check(not any(pc[0] in ("injf", "injk") for pl in pls for pc in pl),
              f"{drafter} {kw}: no injf / injk pieces with the switch off")
    m_off, m_on = build("t-dspark", 64, False, arows=4, mlp=2, voc=3), build("t-dspark", 64, True, arows=4, mlp=2, voc=3)
    nl = len(m_on.layers)
    for b in (1, 16, 64):
        for G in (7, 3):
            off, on = m_off.plist(b, G), m_on.plist(b, G)
            check(off[0] == ("inj",) and on[:1 + nl] == [("injf",)] + [("injk", i) for i in range(nl)] and
                  on[1 + nl:] == off[1:] and "inj" not in [pc[0] for pc in on],
                  f"b {b} width {G}: switch on = injf + injk 0..{nl - 1} + the rest unchanged ({len(off)} -> {len(on)} pieces)")
    for k in ("injf", "injk"):
        check(draftsrv2.FB_COST_CLASS.get(k, draftsrv2.FB_CLASS_UNKNOWN) != draftsrv2.FB_CLASS_UNKNOWN,
              f"FB_COST_CLASS has '{k}' (class {draftsrv2.FB_COST_CLASS.get(k)})")
    check(draftsrv2.FB_COST_CLASS["inj"] == 1, "FB_COST_CLASS 'inj' unchanged (1)")


# ------------------------------------------------------------------------------------------------------------ (c)
def test_refuse():
    print("(c) refused where it would do nothing; argparse default off")
    cases = [("t-qwen", dict(arows=4)), ("t-qwen", dict(seg="step")), ("t-eagle3", dict(seg="step")),
             ("t-eagle3", dict(arows=4)), ("t-dflash", dict(seg="step")),
             ("t-dspark", dict(seg="step")), ("t-dspark", dict(layers=1)), ("t-dspark", dict(sub=True, rows=4)),
             ("t-dspark", dict(seg="step", arows=4))]
    for d, kw in cases:
        try:
            build(d, 4, True, **kw)
            check(False, f"{d} {kw}: --fine-inj refused")
        except SystemExit as e:
            check(str(e).startswith("ERROR --fine-inj"), f"{d} {kw}: refused with '{str(e)[:70]}...'")
        try:
            build(d, 4, False, **kw)
            check(True, f"{d} {kw}: builds normally with the switch off")
        except SystemExit as e:
            check(False, f"{d} {kw}: switch off must build ({e})")
    src = open(os.path.join(ROOT, "draftsrv2.py")).read()
    found = None
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument" and node.args and \
                isinstance(node.args[0], ast.Constant) and node.args[0].value == "--fine-inj":
            found = {k.arg: getattr(k.value, "value", None) for k in node.keywords}
    check(found is not None and found.get("action") == "store_true" and "default" not in found,
          f"argparse --fine-inj is store_true without a default (= False): {found and found.get('action')}")


if __name__ == "__main__":
    saved = dict(draftsrv.DRAFTERS)
    d0 = draftsrv.Drafter.__init__.__defaults__
    draftsrv.DRAFTERS.update(TINY)
    draftsrv.Drafter.__init__.__defaults__ = (torch.float32,)        # exact comparisons: float32 weights on CPU
    try:
        test_rounds()
        test_plist()
        test_refuse()
    finally:
        draftsrv.Drafter.__init__.__defaults__ = d0
        draftsrv.DRAFTERS.clear()
        draftsrv.DRAFTERS.update(saved)
    print("FAILED %d check(s)" % len(FAIL) if FAIL else "all checks passed (%s)" % "rounds, plist, refuse")
    sys.exit(1 if FAIL else 0)
