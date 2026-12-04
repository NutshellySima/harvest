#!/usr/bin/env python3
"""Tests of draftsrv2.py --attn-grouped (grouped-query attention with the query heads of a KV head folded into the query
length; draftsrv.sdpa_grouped). CPU only, needs torch (no GPU):

  (a) sdpa_grouped == F.scaled_dot_product_attention(..., enable_gqa=True) == an explicit repeat_interleave reference,
      float32, for several (H, KV, t, T, rows) incl. the DSpark (32 / 8, t 7) and Qwen3-0.6B (16 / 8, t 4) head ratios,
      with q / K / V given exactly as the drafter gives them (strided slices, transposed views) and with out= into a
      strided slice of a larger buffer (nothing outside the slice is touched);
  (b) tiny DSpark / standalone drafters built through the real draftsrv2.SegDrafter (DRAFTERS patched with small shapes,
      float32 weights): one full round with the switch on gives the same tokens and the same K / V caches / carried state
      (to 1e-5) as with it off, for the uncut path (--seg step), --fine-layers, --fine-sub and --fine-arows;
  (c) behaviour: with the switch off every SDPA call of a round is the old one (enable_gqa=True) and sdpa_grouped is never
      called; with it on every call with > 1 query token per stream goes through sdpa_grouped and one-token calls keep the
      old call; the switch is refused (SystemExit "ERROR ...") for EAGLE-3 and DFlash; argparse default is off.

  <python with torch> tests/test_attn_grouped.py          (exit 1 on a failed check)
"""
import argparse
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import torch                      # noqa: E402
import torch.nn.functional as F   # noqa: E402

import draftsrv                   # noqa: E402
import draftsrv2                  # noqa: E402

FAIL = []
TOL = 1e-5


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL.append(msg)


def rel(a, b):
    a, b = a.detach().float(), b.detach().float()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


# ------------------------------------------------------------------------------------------------------------ (a)
def ref_repeat(q_bhtd, k, v):
    """Explicit reference: KV head h // G for query head h (repeat_interleave), plain softmax attention."""
    G = q_bhtd.shape[1] // k.shape[1]
    kk, vv = k.repeat_interleave(G, dim=1), v.repeat_interleave(G, dim=1)
    s = q_bhtd @ kk.transpose(-1, -2) / (q_bhtd.shape[-1] ** 0.5)
    return torch.softmax(s, -1) @ vv


def test_math():
    print("(a) sdpa_grouped against enable_gqa=True and repeat_interleave (float32)")
    g = torch.Generator().manual_seed(1)
    D = 16
    #        H   KV  t   T    rows
    for H, KV, t, T, rows in [(32, 8, 7, 70, 3), (32, 8, 5, 41, 2), (32, 8, 2, 33, 1), (16, 8, 4, 50, 3),
                              (16, 8, 2, 17, 2), (8, 2, 3, 25, 4), (4, 4, 6, 12, 2), (32, 8, 1, 30, 2)]:
        tm, S, Tcap = t + 3, rows + 2, T + 5
        # as in the drafter: q is a slice [a:z, :t] of a [S, tm, H, D] buffer; K / V cache [S, Tcap, KV, D] sliced and
        # transposed to [rows, KV, T, D]; the output goes into a slice [a:z, :, :t] of a [S, H, tm, D] buffer
        qbuf = torch.randn(S, tm, H, D, generator=g)
        kc, vc = torch.randn(S, Tcap, KV, D, generator=g), torch.randn(S, Tcap, KV, D, generator=g)
        a, z = 1, 1 + rows
        q = qbuf[a:z, :t]
        k, v = kc[a:z, :T].transpose(1, 2), vc[a:z, :T].transpose(1, 2)
        old = F.scaled_dot_product_attention(q.transpose(1, 2), k, v, enable_gqa=True)
        ref = ref_repeat(q.transpose(1, 2), k, v)
        new = draftsrv.sdpa_grouped(q, k, v)
        tag = f"H {H} KV {KV} t {t} T {T} rows {rows}"
        check(new.shape == old.shape, f"{tag}: shape {tuple(new.shape)}")
        check(rel(new, old) < TOL, f"{tag}: grouped vs enable_gqa rel diff {rel(new, old):.1e}")
        check(rel(new, ref) < TOL, f"{tag}: grouped vs repeat_interleave rel diff {rel(new, ref):.1e}")
        obuf = torch.full((S, H, tm, D), 7.0)
        before = obuf.clone()
        kptr, vptr = k.data_ptr(), v.data_ptr()
        r = draftsrv.sdpa_grouped(q, k, v, out=obuf[a:z, :, :t])
        check(r.data_ptr() == obuf[a:z, :, :t].data_ptr(), f"{tag}: out= returns the destination slice")
        check(rel(obuf[a:z, :, :t], old) < TOL, f"{tag}: out= slice equals enable_gqa")
        mask = torch.ones_like(obuf, dtype=torch.bool)
        mask[a:z, :, :t] = False
        check(bool((obuf[mask] == before[mask]).all()), f"{tag}: out= leaves the rest of the buffer untouched")
        check(k.data_ptr() == kptr and v.data_ptr() == vptr, f"{tag}: K / V passed through (same storage)")


# ------------------------------------------------------------------------------------------------------------ (b, c)
TINY = {
    # DSpark head ratio 32 / 8, block 7; standalone Qwen3-0.6B head ratio 16 / 8
    "t-dspark": dict(kind="dspark", hidden=64, heads=32, kv_heads=8, head_dim=8, inter=96, layers=2, vocab=300,
                     block=7, markov_rank=8, target_feats=5, qk_norm=True),
    "t-qwen": dict(kind="standalone", hidden=64, heads=16, kv_heads=8, head_dim=8, inter=96, layers=3, vocab=300,
                   qk_norm=True, steps=3),
    "t-eagle3": dict(kind="eagle3", hidden=64, heads=8, kv_heads=2, head_dim=16, inter=96, layers=1, vocab=300,
                     draft_vocab=100, target_feats=3, qk_norm=False, steps=3),
    "t-dflash": dict(kind="dflash", hidden=64, heads=8, kv_heads=2, head_dim=16, inter=96, layers=2, vocab=300,
                     block=8, target_feats=5, qk_norm=True),
}


def mk_args(drafter, B, seg="step", arows=0, mlp=0, voc=0, layers=0, sub=False, rows=0, grouped=False):
    return argparse.Namespace(
        drafter=drafter, max_batch=B, ctx=20, accept=4, steps=0, seg=seg, fine_rows=rows, fine_ctx=0, fine_vocab=voc,
        fine_arows=arows, fine_mlp=mlp, fine_align=False, fine_layers=layers, fine_sub=sub, conf=False,
        lean_extend=False, kv_streams=0, rows=0, jacobi=-1, refresh=-1, eager=False, attn_grouped=grouped)


def build(drafter, B, grouped, **kw):
    torch.manual_seed(0)
    return draftsrv2.SegDrafter(drafter, mk_args(drafter, B, grouped=grouped, **kw), torch.device("cpu"))


def run_round(m, B):
    """One round as draftsrv2.build()'s do(key) runs it (all units / the full block width)."""
    with torch.inference_mode():
        if m.stepwise:
            for j in range(m.units):
                if m.fine:
                    for pc in (m.plist0(B) if j == 0 else []) + m.plist(B):
                        m.micro(B, j, *pc)
                else:
                    m.unit(B, j)
        else:
            w = m.steps
            if m.fine:
                for pc in m.plist(B, w):
                    m.micro(B, w, *pc)
            else:
                m.unit(B, 0, w)


class Spy:
    """Counts SDPA calls (with / without enable_gqa, query length) and sdpa_grouped calls during a round."""

    def __init__(self):
        self.calls, self.grouped = [], []

    def __enter__(self):
        self._sdpa, self._grp = F.scaled_dot_product_attention, draftsrv.sdpa_grouped
        spy = self

        def sdpa(q, k, v, *a, **kw):
            spy.calls.append((bool(kw.get("enable_gqa", False)), q.shape[-2], bool(kw.get("is_causal", False)),
                              kw.get("attn_mask") is not None or bool(a)))
            return spy._sdpa(q, k, v, *a, **kw)

        def grp(q, k, v, out=None):
            spy.grouped.append(q.shape[1])
            return spy._grp(q, k, v, out=out)
        F.scaled_dot_product_attention = sdpa
        draftsrv.sdpa_grouped = grp
        return self

    def __exit__(self, *exc):
        F.scaled_dot_product_attention = self._sdpa
        draftsrv.sdpa_grouped = self._grp


def state(m, B):
    st = dict(out=m.out[:B].clone(), kc=[x[:B].clone() for x in m.kc], vc=[x[:B].clone() for x in m.vc])
    for name in ("s_x", "s_ao2", "s_base"):
        if hasattr(m, name):
            st[name] = getattr(m, name)[:B].clone()
    return st


def test_rounds():
    print("(b) full rounds through draftsrv2.SegDrafter, switch on vs off (tiny shapes, float32, CPU)")
    B = 5
    configs = [
        ("t-dspark", "uncut (--seg step)", dict(seg="step")),
        ("t-dspark", "--fine-layers 1", dict(seg="fine", layers=1)),
        ("t-dspark", "--fine-sub --fine-rows 2", dict(seg="fine", sub=True, rows=2)),
        ("t-dspark", "--fine-arows 2 --fine-mlp 2 --fine-vocab 3", dict(seg="fine", arows=2, mlp=2, voc=3)),
        ("t-dspark", "--fine-arows 16 (one range)", dict(seg="fine", arows=16)),
        ("t-qwen", "uncut (--seg step)", dict(seg="step")),
        ("t-qwen", "--fine-layers 2", dict(seg="fine", layers=2)),
        ("t-qwen", "--fine-arows 2 --fine-mlp 2 --fine-vocab 3", dict(seg="fine", arows=2, mlp=2, voc=3)),
    ]
    for drafter, label, kw in configs:
        tag = f"{drafter} {label}"
        m_off = build(drafter, B, False, **kw)
        with Spy() as s_off:
            run_round(m_off, B)
        st_off = state(m_off, B)
        m_on = build(drafter, B, True, **kw)
        check(rel(m_on.embed, m_off.embed) == 0 and rel(m_on.layers[0].wqkv, m_off.layers[0].wqkv) == 0,
              f"{tag}: same random weights in both builds")
        with Spy() as s_on:
            run_round(m_on, B)
        st_on = state(m_on, B)
        check(bool((st_on["out"] == st_off["out"]).all()), f"{tag}: drafted tokens equal")
        worst = max([rel(a, b) for a, b in zip(st_on["kc"] + st_on["vc"], st_off["kc"] + st_off["vc"])] +
                    [rel(st_on[n], st_off[n]) for n in ("s_x", "s_ao2", "s_base") if n in st_on])
        check(worst < TOL, f"{tag}: K / V caches and carried state equal (worst rel diff {worst:.1e})")
        # (c) behaviour
        check(len(s_off.calls) > 0 and all(c[0] for c in s_off.calls) and not s_off.grouped,
              f"{tag}: switch off -> {len(s_off.calls)} SDPA calls, all enable_gqa=True, sdpa_grouped never called")
        check(not any(c[2] or c[3] for c in s_off.calls + s_on.calls), f"{tag}: no SDPA call uses a mask / is_causal")
        multi = [c for c in s_off.calls if c[1] > 1]
        plain_on = [c for c in s_on.calls if c[0]]
        check(len(s_on.grouped) == len(multi) and len(s_on.grouped) > 0 and all(t > 1 for t in s_on.grouped),
              f"{tag}: switch on -> all {len(multi)} calls with > 1 query token grouped ({len(s_on.grouped)})")
        check(all(c[1] == 1 for c in plain_on) and len(plain_on) == len(s_off.calls) - len(multi),
              f"{tag}: switch on -> {len(plain_on)} one-token calls keep enable_gqa=True")


def test_refuse():
    print("(c) refused for drafter kinds where it does nothing; argparse default off")
    for d in ("t-eagle3", "t-dflash"):
        for seg in ("step", "fine") if d == "t-eagle3" else ("step",):
            try:
                build(d, 2, True, seg=seg)
                check(False, f"{d} --seg {seg}: --attn-grouped refused")
            except SystemExit as e:
                check(str(e).startswith("ERROR --attn-grouped"), f"{d} --seg {seg}: refused with '{str(e)[:60]}...'")
        try:
            build(d, 2, False)
            check(True, f"{d}: builds normally with the switch off")
        except SystemExit as e:
            check(False, f"{d}: switch off must build ({e})")
    m = build("t-dspark", 2, False)
    check(m.attn_grouped is False and not any(L.attn_grouped for L in m.layers),
          "switch off: SegDrafter and its layers have attn_grouped False")
    check(draftsrv.Layer.attn_grouped is False, "draftsrv.Layer.attn_grouped class default False")
    m = build("t-dspark", 2, False)
    m2 = draftsrv2.SegDrafter("t-dspark", argparse.Namespace(**{k: v for k, v in vars(mk_args("t-dspark", 2)).items()
                                                                  if k != "attn_grouped"}), torch.device("cpu"))
    check(m2.attn_grouped is False, "args without attn_grouped (older Namespace callers): switch off")
    src = open(os.path.join(ROOT, "draftsrv2.py")).read()
    found = None
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument" and node.args and \
                isinstance(node.args[0], ast.Constant) and node.args[0].value == "--attn-grouped":
            found = {k.arg: getattr(k.value, "value", None) for k in node.keywords}
    check(found is not None and found.get("action") == "store_true" and "default" not in found,
          f"argparse --attn-grouped is store_true without a default (= False): {found and found.get('action')}")


if __name__ == "__main__":
    saved = dict(draftsrv.DRAFTERS)
    d0 = draftsrv.Drafter.__init__.__defaults__
    draftsrv.DRAFTERS.update(TINY)
    draftsrv.Drafter.__init__.__defaults__ = (torch.float32,)        # exact comparisons: float32 weights on CPU
    try:
        test_math()
        test_rounds()
        test_refuse()
    finally:
        draftsrv.Drafter.__init__.__defaults__ = d0
        draftsrv.DRAFTERS.clear()
        draftsrv.DRAFTERS.update(saved)
    print("FAILED %d check(s)" % len(FAIL) if FAIL else "all checks passed")
    sys.exit(1 if FAIL else 0)
