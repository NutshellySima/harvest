#!/usr/bin/env python3
"""Segmented, degrading drafter server (our scheme; draftsrv.py stays the plain all-or-nothing server).

  python draftsrv2.py --drafter eagle3|dspark|qwen06b --port 32000 --degrade none|trunc|adaptive

Idea: a draft that is shorter than planned is still useful (the target verifies whatever it gets), a draft
that is late is worthless. So the host can have absolute priority on the GPU and the drafter adapts its own
work to whatever time is left, instead of "full round or miss":

  * A round is cut into units. EAGLE-3 / standalone: one unit per draft step (one more token each), each unit
    is its own CUDA graph, so the server gets control back every step. DSpark: the block is one parallel pass,
    so the unit is the whole block and the knob is its width (7 / 5 / 3 / 2 positions), chosen when the batch starts.
  * Requests carry an absolute deadline. A round that cannot even deliver --kmin tokens in time is rejected
    as soon as the server sees it (the upstream can skip it or try another card) instead of queueing.
  * --degrade none      full round or nothing (baseline; isolates the cost of segmenting, cf. draftsrv.py edf)
    --degrade trunc     when the next step would overrun a round's deadline, that round is answered with the
                        tokens it already has; the rest of the batch keeps stepping
    --degrade adaptive  trunc + back-pressure: if rounds are waiting that would otherwise expire, the running
                        batch is cut short after the current step so they can start (shorter drafts for
                        everyone instead of full drafts for some and nothing for others)
  * Between units the server polls its sockets (fast rejection, fresh arrivals) and can yield (KIT_FLEX rung
    is re-read per unit when the flex ladder is active).
  * --tiers K1 (default off; stepwise drafters): several batches in flight, the first K1 tokens of every batch before
    any extra token, extra tokens breadth-first while they still fit (tiers.py, SegServer.serve_tiers).

Reply line: "<id> <ok> <queue_ms> <svc_ms> <batch> <tokens>"; ok=1 iff >= kmin tokens were produced before the
deadline as seen by the server. Step time model: t0[B] (first unit: fc/extend over the accepted tokens),
t1[B] (later units), measured per bucket at startup, scaled by f = EWMA(observed / solo) and a safety margin.
Weights are random: the number of tokens returned is real, how many of them a target would accept is not measured.
"""
import argparse
import math
import os
import selectors
import socket
import sys
import time

import torch
import torch.nn.functional as F

import draftsrv
from draftsrv import DRAFTERS, FINE_BUCKETS, BUCKETS, Drafter, rms

NPARTS = 4          # pieces per EAGLE-3 step with --seg fine
DSPARK_WIDTHS = [7, 5, 3, 2]
DFLASH_WIDTHS = [16, 8, 4]          # block positions incl. the anchor: 15 / 7 / 3 draft tokens


class SegDrafter(Drafter):
    """Drafter whose round can be executed unit by unit; state between units lives in persistent tensors."""

    def __init__(self, name, args, dev):
        super().__init__(name, args, dev)
        S, h = args.max_batch, self.c["hidden"]
        self.s_tok = torch.zeros(S, 1, dtype=torch.long, device=dev)
        self.s_hid = torch.zeros(S, 1, h, device=dev, dtype=self.dt)
        self.s_h1 = torch.zeros(S, 1, h, device=dev, dtype=self.dt)
        self.s_act = torch.zeros(S, 1, self.c["inter"], device=dev, dtype=self.dt)
        self.fine = getattr(args, "seg", "step") == "fine"
        self.fine_rows = getattr(args, "fine_rows", 0)
        # --conf: keep the drafter's confidence of every drafted token (softmax probability of the chosen token) and
        # return it with the draft, so that a target with a verify budget can choose which tokens to verify
        self.want_conf = getattr(args, "conf", False)
        self.tconf = torch.zeros(S, max(1, self.steps), device=dev)   # (self.conf is DSpark's confidence head)
        if self.fine and self.kind not in ("eagle3", "dspark", "standalone"):
            raise SystemExit("--seg fine is implemented for EAGLE-3, DSpark and standalone drafters only")
        # --fine-ctx N / --fine-vocab M (EAGLE-3: uninterruptible pieces of ~0.2 ms without losing
        # the batch): the two long operators of a step are cut along the dimension their cost is linear in.
        # Attention is memory-bound on the cached K / V of the context: N context chunks, two passes (scores per chunk,
        # one softmax, weighted values per chunk) - exact, and the projections are done once, not once per chunk as
        # with --fine-rows. lm_head is bound by reading its weight: M vocabulary chunks with a running argmax.
        self.fine_ctx = getattr(args, "fine_ctx", 0) if self.kind == "eagle3" else 0
        self.fine_vocab = getattr(args, "fine_vocab", 0) if self.kind == "eagle3" else 0
        if self.fine_ctx:
            L0 = self.layers[0]
            G = L0.H // L0.KV
            T = self.kc[0].shape[1]
            # the query as a block-diagonal matrix [S, KV*D, H] (head (k, g) only sees the D-slice of its own K/V
            # head k): one plain GEMM per stream against the contiguous K / V chunk [n, KV*D] instead of KV small
            # ones on a permuted copy (the first version did that and was 4x slower than the unsplit attention)
            self.s_qbd = torch.zeros(S, L0.KV * L0.D, L0.H, device=dev, dtype=self.dt)
            self.s_sc = torch.zeros(S, L0.H, T, device=dev, dtype=self.dt)      # softmax over the last dim
            self.s_fc = torch.zeros(S, self.acc, h, device=dev, dtype=self.dt) # step 0: fc of the accepted tokens' features
            self.s_o = torch.zeros(S, L0.H, L0.KV * L0.D, device=dev, dtype=self.dt)
            self.s_res = torch.zeros(S, 1, h, device=dev, dtype=self.dt)
        # --fine-align (default off): context chunks end on multiples of 8 positions and the
        # few positions after the last multiple of 8 (the accepted + drafted tokens) are handled inside the "aq" / "ao"
        # pieces. Reason (measured on an A100): the values GEMM of a chunk is 2x slower when the chunk length is odd
        # (cuBLAS half-precision path), and with (T * i) // N boundaries that happens on every second step.
        self.fine_align = bool(getattr(args, "fine_align", False)) and bool(self.fine_ctx)
        # --fine-arows R (default off; takes precedence over --fine-ctx): the attention of
        # a step as ONE-PASS fused attention per row range of at most R streams, with the projections (q / k / v of the
        # new token, cache write) done once for the whole batch before and the output projection once after. Unlike
        # --fine-rows nothing is recomputed per range, and unlike --fine-ctx the kernel's algorithm does not change
        # (Hummingbird's rule: cut along a dimension whose slices are independent). Measured on an A100: 16 rows =
        # 0.11 ms, 8 x 16 rows = 0.88 ms against 0.91 ms for all 128 rows at once.
        self.fine_arows = getattr(args, "fine_arows", 0) if self.kind == "eagle3" else 0
        if self.fine_arows:
            L0 = self.layers[0]
            self.s_q = torch.zeros(S, 1, L0.H, L0.D, device=dev, dtype=self.dt)
            self.s_ao = torch.zeros(S, L0.H, 1, L0.D, device=dev, dtype=self.dt)
            if not self.fine_ctx:
                self.s_fc = torch.zeros(S, self.acc, h, device=dev, dtype=self.dt)
                self.s_res = torch.zeros(S, 1, h, device=dev, dtype=self.dt)
        if self.fine_vocab:
            self.s_hn = torch.zeros(S, 1, h, device=dev, dtype=self.dt)
            self.s_best = torch.zeros(S, 1, device=dev, dtype=self.dt)
            self.s_lse = torch.zeros(S, 1, device=dev, dtype=torch.float32)
        self.fine_layers = max(1, getattr(args, "fine_layers", 0) or (4 if self.kind == "standalone" else 1))
        self.fine_sub = getattr(args, "fine_sub", False)
        if self.fine and self.kind in ("dspark", "standalone"):
            # state carried between the pieces of a block / step (layer by layer)
            self.s_x = torch.zeros(S, max(self.acc, self.steps), h, device=dev, dtype=self.dt)
            if self.kind == "dspark":
                self.s_base = torch.zeros(S, self.steps, self.c["vocab"], device=dev, dtype=self.dt)
        # DSpark / standalone with --fine-arows R (default off): the same cutting rule as for
        # EAGLE-3. Per layer: projections once for all rows ("dq"), fused attention per row range of R streams ("da":
        # bound by reading each stream's own K / V), output projection once ("do"), and the MLP in --fine-mlp N chunks of
        # its intermediate dimension ("dm" gate/up, "dd" down, accumulated): a weight-bound GEMM is cut along the rows of
        # its WEIGHT, never along the input rows, so every weight element is read once per step however fine the cut is.
        # The vocabulary projection the same way (--fine-vocab M), DSpark's serial head one position per piece.
        self.fine_arows2 = getattr(args, "fine_arows", 0) if (self.fine and self.kind in ("dspark", "standalone")) else 0
        self.fine_mlp = max(1, getattr(args, "fine_mlp", 0) or 1)
        self.fine_vocab2 = getattr(args, "fine_vocab", 0) if self.fine_arows2 else 0
        if self.fine_arows2:
            L0 = self.layers[0]
            tm = max(self.acc, self.steps)
            self.s_q2 = torch.zeros(S, tm, L0.H, L0.D, device=dev, dtype=self.dt)
            self.s_ao2 = torch.zeros(S, L0.H, tm, L0.D, device=dev, dtype=self.dt)
            self.s_hn2 = torch.zeros(S, tm, h, device=dev, dtype=self.dt)
            self.s_act2 = torch.zeros(S, tm, self.c["inter"], device=dev, dtype=self.dt)
            self.wdT = [L.wd.t().contiguous() for L in self.layers] if self.fine_mlp > 1 else None
            if self.kind == "dspark":
                self.s_prev = torch.zeros(S, dtype=torch.long, device=dev)
                self.s_lat = torch.zeros(S, self.steps, self.c["markov_rank"], device=dev, dtype=self.dt)
            else:
                self.s_best2 = torch.zeros(S, 1, device=dev, dtype=self.dt)
        if self.kind not in ("eagle3", "dspark", "standalone", "dflash"):
            raise SystemExit(f"draftsrv2 does not support drafter kind {self.kind} yet")
        # --attn-grouped (default off): grouped-query attention with several query tokens per stream in the
        # "grouped" form (draftsrv.sdpa_grouped: the H // KV query heads of a KV head folded into the query length, one
        # plain SDPA; exact, no mask is used anywhere). Measured on an A100: 0.12 instead of 0.39 ms per 16
        # DSpark streams. Used by the "da" piece (--fine-arows) and by draftsrv.Layer.forward (uncut, --fine-layers,
        # --fine-sub) whenever a call has > 1 query token per stream; one-token calls keep the old call (no gain).
        self.attn_grouped = bool(getattr(args, "attn_grouped", False))
        if self.attn_grouped:
            if self.kind not in ("dspark", "standalone"):
                raise SystemExit(f"ERROR --attn-grouped is implemented for DSpark and standalone drafters only (drafter "
                                 f"{name} is kind {self.kind}: it would measure the old attention)")
            for L in self.layers:
                L.attn_grouped = True
            L0 = self.layers[0]
            print(f"INFO attn-grouped: {self.kind} attention with > 1 query token per stream as {L0.KV} KV heads x "
                  f"{L0.H // L0.KV} folded query heads (plain SDPA, no enable_gqa)", flush=True)
        # --fine-inj (default off): DSpark with the --fine-arows cut only. The injection piece ("inj": fc of the
        # accepted tokens' target features, K / V of those features in every layer, block input) is the longest piece of
        # that cut (64 streams ~0.60 ms, 128 ~1.0 ms). Cut it into "injf" (fc into the scratch tensor s_f + block-input
        # embedding) and one "injk" per layer (that layer's K / V of the accepted tokens from s_f). Same math, same order
        # of operations per tensor (bit-identical; longest piece 0.60 -> 0.22 ms on an A100).
        self.fine_inj = bool(getattr(args, "fine_inj", False))
        if self.fine_inj:
            if self.kind != "dspark":
                raise SystemExit(f"ERROR --fine-inj is implemented for the DSpark drafter only (drafter {name} is kind "
                                 f"{self.kind}: it has no injection piece)")
            if not self.fine_arows2:
                raise SystemExit("ERROR --fine-inj needs the --seg fine --fine-arows cut (it splits the injection piece of "
                                 "that cut only; without it the round would run uncut and the switch would do nothing)")
            self.s_f = torch.zeros(S, self.acc, h, device=dev, dtype=self.dt)    # fc output, shared by injf / injk
            print(f"INFO fine-inj: DSpark injection piece as 'injf' (fc + block input) + {len(self.layers)} x 'injk' "
                  f"(K / V of the {self.acc} accepted tokens per layer)", flush=True)
        self.stepwise = self.kind in ("eagle3", "standalone")
        self.units = self.steps if self.stepwise else 1
        # block drafters: the degrade knob is the block width (positions drafted in the one parallel pass)
        self.widths = ([w for w in DSPARK_WIDTHS if w <= self.steps] if self.kind == "dspark" else
                       [w for w in DFLASH_WIDTHS if w <= self.steps] if self.kind == "dflash" else [1])

    def unit(self, b, j, width=None):
        """Unit j of the round for streams [0, b). Stepwise drafters: token j. DSpark: the whole block of `width`."""
        if self.kind == "eagle3":
            L = self.layers[0]
            if j == 0:
                hid, tok_in, pos = F.linear(self.feats[:b], self.fc), self.ids[:b], self.ctx
            else:
                hid, tok_in, pos = self.s_hid[:b], self.s_tok[:b], self.ctx + self.acc + j - 1
            e = self.embed[tok_in]
            t = e.shape[1]
            cos, sin = self.rope_at(pos, t)
            if self.lean and t > 1:
                h = L.forward_last(torch.cat([e, hid], dim=-1), hid[:, -1:], self.kc[0], self.vc[0], pos, cos, sin)
            else:
                h = L(torch.cat([e, hid], dim=-1), hid, self.kc[0], self.vc[0], pos, cos, sin)[:, -1:]
            lg = F.linear(rms(h, self.norm), self.lm)
            tok = lg.argmax(-1)
            if self.want_conf:
                self.tconf[:b, j] = torch.softmax(lg, -1).amax(-1)[:, 0]
            self.s_hid[:b] = h
        elif self.kind in ("dspark", "dflash"):
            return self._block_w(b, width or self.steps)
        else:
            tok_in, pos = (self.ids[:b], self.ctx) if j == 0 else (self.s_tok[:b], self.ctx + self.acc + j - 1)
            x = self.embed[tok_in]
            t = x.shape[1]
            cos, sin = self.rope_at(pos, t)
            for i, L in enumerate(self.layers):
                x = L(x, x, self.kc[i], self.vc[i], pos, cos, sin)
            lg = F.linear(rms(x[:, -1:], self.norm), self.lm)
            tok = lg.argmax(-1)
            if self.want_conf:
                self.tconf[:b, j] = torch.softmax(lg, -1).amax(-1)[:, 0]
        self.s_tok[:b] = tok
        self.out[:b, j] = tok[:, 0]

    def sync(self, b):
        """Context sync of a STANDBY copy (EAGLE-3): write the K/V of the accepted tokens of streams [0, b) and
        nothing else (no attention, no MLP, no lm_head). In a one-layer drafter this is all the state there is,
        so a card that only syncs can take over the stream's next round at any time."""
        L = self.layers[0]
        hid, e, pos = F.linear(self.feats[:b], self.fc), self.embed[self.ids[:b]], self.ctx
        t = e.shape[1]
        cos, sin = self.rope_at(pos, t)
        xn = rms(torch.cat([e, hid], dim=-1), L.n_in)
        kv = F.linear(xn, L.wqkv[L.H * L.D:]).view(b, t, 2 * L.KV, L.D)
        k, v = kv[:, :, :L.KV], kv[:, :, L.KV:]
        if L.qkn is not None:
            k = F.rms_norm(k, (L.D,), None, 1e-6) * L.qkn[L.H:]
        self.kc[0][:b, pos:pos + t] = draftsrv.rope(k, cos, sin)
        self.vc[0][:b, pos:pos + t] = v
        self.out[:b, -1] = self.ids[:b, -1]               # something to sync on

    def plist(self, b, G=None):
        """The pieces of one step for a batch of b streams: (piece, first row, end row). --fine-rows R cuts the two
        long pieces (attention over the cached context, lm_head over the vocabulary; both linear in the number of
        rows) into row ranges of at most R streams, so that a large batch that arrived at once does not make the
        host wait for one long uninterruptible piece. The batch is still ONE batch for everything else."""
        R = self.fine_rows
        if getattr(self, "fine_arows2", 0):              # DSpark / standalone, cut by the rule in __init__
            n = -(-b // self.fine_arows2)
            st = -(-b // n)
            rr = [(r, min(b, r + st)) for r in range(0, b, st)]
            N, nl = self.fine_mlp, len(self.layers)
            out = [("inj",)] if self.kind == "dspark" else [("emb",)]
            if getattr(self, "fine_inj", False):         # --fine-inj (DSpark only, checked in __init__)
                out = [("injf",)] + [("injk", i) for i in range(nl)]
            for i in range(nl):
                out += [("dq", i)] + [("da", i, a, z) for a, z in rr] + [("do", i)]
                out += [("dm", i, c, N) for c in range(N)] + [("dd", i, c, N) for c in range(N)]
            V, M = self.lm.shape[0], self.fine_vocab2
            if M > 1:
                sv = -(-V // M)
                out += [("lmn",)] + [("lmv", v, min(V, v + sv)) for v in range(0, V, sv)]
                out += [("lmf",)] if self.kind == "standalone" else []
            else:
                out.append(("lm", 0, b))
            if self.kind == "dspark":
                out += [("h0",)] + [("hd", g) for g in range(1, G or self.steps)] + [("hc",)]
            return out
        if self.kind in ("dspark", "standalone"):
            # layer by layer: a block drafter's parallel pass / a small LM's step is otherwise ONE long piece
            # (DSpark, 64 streams: ~20 ms) that a host request would have to wait for
            n, nl = self.fine_layers, len(self.layers)
            out = [("inj",)] if self.kind == "dspark" else []
            if self.kind == "dspark" and self.fine_sub:
                # finer: every layer as attention half + MLP half, each over row ranges of at most R streams
                # (a DSpark row is a whole block of positions, so 16 streams x 7 positions = 112 token rows)
                k = -(-b // R) if R and b > R else 1
                step = -(-b // k)
                ch = [(r, min(b, r + step)) for r in range(0, b, step)]
                for i in range(nl):
                    out += [("attn", i, a, z) for a, z in ch] + [("mlp", i, a, z) for a, z in ch]
            else:
                out += [("layers", i, min(nl, i + n)) for i in range(0, nl, n)]
            if R and b > R:
                k = -(-b // R)
                step = -(-b // k)
                out += [("lm", r, min(b, r + step)) for r in range(0, b, step)]
            else:
                out.append(("lm", 0, b))
            return out + ([("head",)] if self.kind == "dspark" else [])
        out = []
        for p in range(NPARTS):
            if p == 0 and (self.fine_ctx or getattr(self, "fine_arows", 0)):
                continue                                 # replaced below, per step (the context length grows)
            if p == 3 and self.fine_vocab:
                V, M = self.lm.shape[0], self.fine_vocab
                st = -(-V // M)
                out += [("ln",)] + [("lv", v, min(V, v + st)) for v in range(0, V, st)] + [("lf",)]
                continue
            if R and b > R and p in (0, 3):
                n = -(-b // R)                           # equal chunks
                step = -(-b // n)
                out += [(p, r, min(b, r + step)) for r in range(0, b, step)]
            else:
                out.append((p, 0, b))
        if getattr(self, "fine_arows", 0):               # ("rq",) ("ra", first row, end row) x n ("ro",)
            n = -(-b // self.fine_arows)
            st = -(-b // n)
            out = [("rq",)] + [("ra", r, min(b, r + st)) for r in range(0, b, st)] + [("ro",)] + out
        elif self.fine_ctx:                              # ("aq",) ("as", chunk i) x N ("am",) ("av", chunk i) x N ("ao",)
            N = self.fine_ctx
            out = [("aq",)] + [("as", i, N) for i in range(N)] + [("am",)] + [("av", i, N) for i in range(N)] + [("ao",)] + out
        return out

    def plist0(self, b):
        """Extra pieces before plist(b) on the FIRST step: with --fine-ctx the fc projection of the accepted tokens'
        target features (the largest single GEMM of a round) in row ranges of at most 32 streams."""
        if not (self.fine_ctx or getattr(self, "fine_arows", 0)):
            return []
        n = -(-b // 32)
        step = -(-b // n)
        return [("af", r, min(b, r + step)) for r in range(0, b, step)]

    def _ctx_len(self, j):
        return self.ctx + self.acc + j                   # context positions the query of step j attends to

    def _eagle_ctx_piece(self, b, j, p, i=0, N=1):
        """--fine-ctx: the attention of step j for streams [0, b) in context chunks (see __init__)."""
        L = self.layers[0]
        H, KV, D = L.H, L.KV, L.D
        T = self._ctx_len(j)
        lo, hi = (T * i) // N, (T * (i + 1)) // N
        base = T
        if self.fine_align and p != "af":                # aligned chunks over [0, base), tail [base, T) in aq / ao
            base = (self.ctx // 8) * 8
            lo, hi = ((base * i) // (8 * N)) * 8, (((base * (i + 1)) // (8 * N)) * 8 if i + 1 < N else base)
        if p == "af":                                    # (step 0) fc of rows [i, N)
            self.s_fc[i:N] = F.linear(self.feats[i:N], self.fc)
        elif p == "aq":                                  # projections of the new token(s), their K / V into the cache
            if j == 0:
                hid, tok_in, pos = self.s_fc[:b], self.ids[:b], self.ctx
            else:
                hid, tok_in, pos = self.s_hid[:b], self.s_tok[:b], self.ctx + self.acc + j - 1
            e = self.embed[tok_in]
            t = e.shape[1]
            cos, sin = self.rope_at(pos, t)
            xn = rms(torch.cat([e, hid], dim=-1), L.n_in)
            last = F.linear(xn[:, -1:], L.wqkv).view(b, 1, H + 2 * KV, D)
            q, k, v = last[:, :, :H], last[:, :, H:H + KV], last[:, :, H + KV:]
            if t > 1:
                kv = F.linear(xn[:, :-1], L.wqkv[H * D:]).view(b, t - 1, 2 * KV, D)
                k, v = torch.cat([kv[:, :, :KV], k], 1), torch.cat([kv[:, :, KV:], v], 1)
            if L.qkn is not None:
                q = F.rms_norm(q, (D,), None, 1e-6) * L.qkn[:H]
                k = F.rms_norm(k, (D,), None, 1e-6) * L.qkn[H:]
            q, k = draftsrv.rope(q, cos[-1:], sin[-1:]), draftsrv.rope(k, cos, sin)
            self.kc[0][:b, pos:pos + t] = k
            self.vc[0][:b, pos:pos + t] = v
            G = H // KV
            qs = (q.reshape(b, KV, G, D) * (D ** -0.5)).transpose(2, 3)        # [b, KV, D, G]
            qbd = self.s_qbd[:b].view(b, KV, D, KV, G)
            for kk in range(KV):
                qbd[:, kk, :, kk, :] = qs[:, kk]
            self.s_res[:b] = hid[:, -1:]
            if base < T:                                 # --fine-align: scores of the tail positions
                self.s_sc[:b, :, base:T] = torch.bmm(self.kc[0][:b, base:T].reshape(b, T - base, KV * D), self.s_qbd[:b]).transpose(1, 2)
        elif p == "as":                                  # scores against the K of context positions [lo, hi)
            self.s_sc[:b, :, lo:hi] = torch.bmm(self.kc[0][:b, lo:hi].reshape(b, hi - lo, KV * D), self.s_qbd[:b]).transpose(1, 2)
        elif p == "am":                                  # one softmax over the whole context
            self.s_sc[:b, :, :T] = torch.softmax(self.s_sc[:b, :, :T], -1)
            self.s_o[:b] = 0
        elif p == "av":                                  # weighted V of context positions [lo, hi)
            self.s_o[:b] += torch.bmm(self.s_sc[:b, :, lo:hi], self.vc[0][:b, lo:hi].reshape(b, hi - lo, KV * D))
        else:                                            # "ao": own-head blocks, output projection + residual
            G = H // KV
            if base < T:                                 # --fine-align: weighted V of the tail positions
                self.s_o[:b] += torch.bmm(self.s_sc[:b, :, base:T], self.vc[0][:b, base:T].reshape(b, T - base, KV * D))
            o = torch.diagonal(self.s_o[:b].view(b, KV, G, KV, D), dim1=1, dim2=3)   # [b, G, D, KV]
            o = o.permute(0, 3, 1, 2).reshape(b, 1, H * D)
            self.s_h1[:b] = self.s_res[:b] + F.linear(o, L.wo)

    def _eagle_row_piece(self, b, j, p, r0=0, r1=None):
        """--fine-arows: the attention of step j as in Layer.forward_last, in three kinds of pieces: "rq" projections
        of the new token(s) for all b streams + cache write, "ra" fused attention of rows [r0, r1) over the whole
        context, "ro" output projection + residual for all b streams."""
        L = self.layers[0]
        H, KV, D = L.H, L.KV, L.D
        T = self._ctx_len(j)
        if p == "rq":
            if j == 0:
                hid, tok_in, pos = self.s_fc[:b], self.ids[:b], self.ctx
            else:
                hid, tok_in, pos = self.s_hid[:b], self.s_tok[:b], self.ctx + self.acc + j - 1
            e = self.embed[tok_in]
            t = e.shape[1]
            cos, sin = self.rope_at(pos, t)
            xn = rms(torch.cat([e, hid], dim=-1), L.n_in)
            last = F.linear(xn[:, -1:], L.wqkv).view(b, 1, H + 2 * KV, D)
            q, k, v = last[:, :, :H], last[:, :, H:H + KV], last[:, :, H + KV:]
            if t > 1:
                kv = F.linear(xn[:, :-1], L.wqkv[H * D:]).view(b, t - 1, 2 * KV, D)
                k, v = torch.cat([kv[:, :, :KV], k], 1), torch.cat([kv[:, :, KV:], v], 1)
            if L.qkn is not None:
                q = F.rms_norm(q, (D,), None, 1e-6) * L.qkn[:H]
                k = F.rms_norm(k, (D,), None, 1e-6) * L.qkn[H:]
            q, k = draftsrv.rope(q, cos[-1:], sin[-1:]), draftsrv.rope(k, cos, sin)
            self.kc[0][:b, pos:pos + t] = k
            self.vc[0][:b, pos:pos + t] = v
            self.s_q[:b] = q
            self.s_res[:b] = hid[:, -1:]
        elif p == "ra":
            self.s_ao[r0:r1] = F.scaled_dot_product_attention(
                self.s_q[r0:r1].transpose(1, 2), self.kc[0][r0:r1, :T].transpose(1, 2),
                self.vc[0][r0:r1, :T].transpose(1, 2), enable_gqa=True)
        else:                                            # "ro"
            self.s_h1[:b] = self.s_res[:b] + F.linear(self.s_ao[:b].transpose(1, 2).reshape(b, 1, -1), L.wo)

    def _eagle_vocab_piece(self, b, j, p, v0=0, v1=0):
        """--fine-vocab: lm_head of step j in vocabulary chunks with a running argmax (and log-sum-exp for --conf)."""
        if p == "ln":
            self.s_hn[:b] = rms(self.s_hid[:b], self.norm)
            self.s_best[:b] = float("-inf")
            if self.want_conf:
                self.s_lse[:b] = float("-inf")
        elif p == "lv":
            lg = F.linear(self.s_hn[:b], self.lm[v0:v1])                       # [b, 1, n]
            val, idx = lg.max(-1)
            upd = val > self.s_best[:b]
            self.s_best[:b] = torch.where(upd, val, self.s_best[:b])
            self.s_tok[:b] = torch.where(upd, idx + v0, self.s_tok[:b])
            if self.want_conf:
                self.s_lse[:b] = torch.logaddexp(self.s_lse[:b], torch.logsumexp(lg.float(), -1))
        else:                                            # "lf"
            self.out[:b, j] = self.s_tok[:b, 0]
            if self.want_conf:
                self.tconf[:b, j] = torch.exp(self.s_best[:b, 0].float() - self.s_lse[:b, 0])

    def micro(self, b, j, p, r0=0, r1=None, r2=None):
        """--seg fine (EAGLE-3 only): step j in four short pieces, p = 0 attention (+ fc / K,V of the accepted
        tokens on the first step), 1 MLP gate/up, 2 MLP down, 3 lm_head + argmax. Always the lean first step.
        Rows [r0, r1) of the batch only (default: all b)."""
        if self.kind == "dspark":
            return self._dspark_piece(b, j, p, r0, r1, r2)
        if self.kind == "standalone":
            return self._standalone_piece(b, j, p, r0, r1, r2)
        if p in ("rq", "ra", "ro"):
            return self._eagle_row_piece(b, j, p, r0, r1)
        if p in ("af", "aq", "as", "am", "av", "ao"):
            return self._eagle_ctx_piece(b, j, p, r0, r1 or 1)
        if p in ("ln", "lv", "lf"):
            return self._eagle_vocab_piece(b, j, p, r0, r1 or 0)
        L = self.layers[0]
        sl = slice(r0, b if r1 is None else r1)
        if p == 0:
            if j == 0:
                hid, tok_in, pos = F.linear(self.feats[sl], self.fc), self.ids[sl], self.ctx
            else:
                hid, tok_in, pos = self.s_hid[sl], self.s_tok[sl], self.ctx + self.acc + j - 1
            e = self.embed[tok_in]
            t = e.shape[1]
            cos, sin = self.rope_at(pos, t)
            self.s_h1[sl] = L.forward_last(torch.cat([e, hid], dim=-1), hid[:, -1:], self.kc[0][sl], self.vc[0][sl], pos,
                                           cos, sin, attn_only=True)
        elif p == 1:                                     # MLP, first half: gate/up GEMM (the largest weight read)
            g, u = F.linear(rms(self.s_h1[sl], L.n_post), L.wgu).chunk(2, dim=-1)
            self.s_act[sl] = F.silu(g) * u
        elif p == 2:                                     # MLP, second half: down GEMM
            self.s_hid[sl] = self.s_h1[sl] + F.linear(self.s_act[sl], L.wd)
        else:
            lg = F.linear(rms(self.s_hid[sl], self.norm), self.lm)
            tok = lg.argmax(-1)
            if self.want_conf:
                self.tconf[sl, j] = torch.softmax(lg, -1).amax(-1)[:, 0]
            self.s_tok[sl] = tok
            self.out[sl, j] = tok[:, 0]

    def _layer_piece(self, b, t, pos, p, i, a=0, z=1):
        """One piece of backbone layer i for t new positions at `pos` of streams [0, b); the layer input / output lives
        in s_x[:b, :t] (same computation as Layer.forward with x_in = resid = x)."""
        L = self.layers[i]
        H, KV, D = L.H, L.KV, L.D
        if p == "dq":                                    # projections of all rows, K / V into the cache
            cos, sin = self.rope_at(pos, t)
            qkv = F.linear(rms(self.s_x[:b, :t], L.n_in), L.wqkv).view(b, t, H + 2 * KV, D)
            qk, v = qkv[:, :, :H + KV], qkv[:, :, H + KV:]
            if L.qkn is not None:
                qk = F.rms_norm(qk, (D,), None, 1e-6) * L.qkn
            qk = draftsrv.rope(qk, cos, sin)
            self.kc[i][:b, pos:pos + t] = qk[:, :, H:]
            self.vc[i][:b, pos:pos + t] = v
            self.s_q2[:b, :t] = qk[:, :, :H]
        elif p == "da" and self.attn_grouped and t > 1:  # --attn-grouped (default off): same math, grouped form
            draftsrv.sdpa_grouped(self.s_q2[a:z, :t], self.kc[i][a:z, :pos + t].transpose(1, 2),
                                  self.vc[i][a:z, :pos + t].transpose(1, 2), out=self.s_ao2[a:z, :, :t])
        elif p == "da":                                  # fused attention of streams [a, z)
            self.s_ao2[a:z, :, :t] = F.scaled_dot_product_attention(
                self.s_q2[a:z, :t].transpose(1, 2), self.kc[i][a:z, :pos + t].transpose(1, 2),
                self.vc[i][a:z, :pos + t].transpose(1, 2), enable_gqa=True)
        elif p == "do":                                  # output projection + residual, normed input of the MLP
            hh = self.s_x[:b, :t] + F.linear(self.s_ao2[:b, :, :t].transpose(1, 2).reshape(b, t, -1), L.wo)
            self.s_x[:b, :t] = hh
            self.s_hn2[:b, :t] = rms(hh, L.n_post)
        else:                                            # MLP chunk a of z along the intermediate dimension
            I = L.wd.shape[1]
            i0, i1 = (I * a) // z, (I * (a + 1)) // z
            # GEMMs on 2-D contiguous operands: a 3-D view that is a slice of a larger buffer is not "foldable" for
            # torch.matmul / F.linear, which then broadcast the weight over the batch (measured: a block of width 5
            # took twice as long as the full width 7)
            if p == "dm":
                xn = self.s_hn2[:b, :t].reshape(b * t, -1)
                g = F.linear(xn, L.wgu[i0:i1])
                u = F.linear(xn, L.wgu[I + i0:I + i1])
                self.s_act2[:b, :t, i0:i1] = (F.silu(g) * u).view(b, t, -1)
            elif z == 1:
                self.s_x[:b, :t] += F.linear(self.s_act2[:b, :t].reshape(b * t, -1), L.wd).view(b, t, -1)
            else:
                self.s_x[:b, :t] += torch.mm(self.s_act2[:b, :t, i0:i1].reshape(b * t, -1), self.wdT[i][i0:i1]).view(b, t, -1)

    def _dspark_piece(self, b, G, p, a=0, z=None, z2=None):
        """One piece of a DSpark block of width G for streams [0, b) (same computation as draftsrv._dspark)."""
        pos0 = self.ctx
        pos = pos0 + self.acc
        if p in ("dq", "da", "do", "dm", "dd"):
            return self._layer_piece(b, G, pos, p, a, z or 0, z2 or 1)
        if p == "lmn":                                   # --fine-arows + --fine-vocab: vocabulary projection in chunks
            self.s_hn2[:b, :G] = rms(self.s_x[:b, :G], self.norm)
            return
        if p == "lmv":
            self.s_base[:b, :G, a:z] = F.linear(self.s_hn2[:b, :G].reshape(b * G, -1), self.lm[a:z]).view(b, G, -1)
            return
        if p == "h0":                                    # serial markov head, one position per piece
            prev = self.s_base[:b, 0].argmax(-1)
            self.out[:b, 0] = prev
            self.s_prev[:b] = prev
            return
        if p == "hd":
            m = self.mw1[self.s_prev[:b]]
            self.s_lat[:b, a - 1] = m
            prev = (self.s_base[:b, a].float() + F.linear(m, self.mw2).float()).argmax(-1)
            self.out[:b, a] = prev
            self.s_prev[:b] = prev
            return
        if p == "hc":                                    # confidence head over the block
            hn = rms(self.s_x[:b, :G], self.norm)
            lat = torch.cat([self.s_lat[:b, :1], self.s_lat[:b, :G - 1]], 1)
            torch.sigmoid(F.linear(torch.cat([hn, lat], -1), self.conf))
            return
        if p == "injf":                                  # --fine-inj: fc of the accepted tokens' features, block input
            self.s_f[:b] = F.linear(self.feats[:b], self.fc)
            self.s_x[:b, :G] = self.embed[self.ids[:b, -G:]] if self.acc >= G else self.embed[self.ids[:b, :1]].expand(b, G, -1)
            return
        if p == "injk":                                  # --fine-inj: K / V of the accepted tokens in layer a
            L = self.layers[a]
            cos, sin = self.rope_at(pos0, self.acc)
            k, v = L.kv(rms(self.s_f[:b], L.n_in), cos, sin)
            self.kc[a][:b, pos0:pos0 + self.acc] = k
            self.vc[a][:b, pos0:pos0 + self.acc] = v
            return
        if p == "inj":                                   # K/V of the accepted tokens' features, block input
            f = F.linear(self.feats[:b], self.fc)
            cos, sin = self.rope_at(pos0, self.acc)
            for i, L in enumerate(self.layers):
                k, v = L.kv(rms(f, L.n_in), cos, sin)
                self.kc[i][:b, pos0:pos0 + self.acc] = k
                self.vc[i][:b, pos0:pos0 + self.acc] = v
            self.s_x[:b, :G] = self.embed[self.ids[:b, -G:]] if self.acc >= G else self.embed[self.ids[:b, :1]].expand(b, G, -1)
        elif p == "layers":                              # backbone layers [a, z)
            cos, sin = self.rope_at(pos, G)
            x = self.s_x[:b, :G]
            for i in range(a, z):
                x = self.layers[i](x, x, self.kc[i], self.vc[i], pos, cos, sin)
            self.s_x[:b, :G] = x
        elif p == "attn":                                # layer a, attention half, rows [z, z2)
            cos, sin = self.rope_at(pos, G)
            x = self.s_x[z:z2, :G]
            self.s_x[z:z2, :G] = self.layers[a](x, x, self.kc[a][z:z2], self.vc[a][z:z2], pos, cos, sin, attn_only=True)
        elif p == "mlp":                                 # layer a, MLP half, rows [z, z2)
            self.s_x[z:z2, :G] = self.layers[a].mlp(self.s_x[z:z2, :G])
        elif p == "lm":                                  # vocabulary projection of rows [a, z)
            self.s_base[a:z, :G] = F.linear(rms(self.s_x[a:z, :G], self.norm), self.lm)
        else:                                            # serial markov head + confidence head
            base, hn = self.s_base[:b, :G], rms(self.s_x[:b, :G], self.norm)
            prev = base[:, 0].argmax(-1)
            self.out[:b, 0] = prev
            lat = []
            for g in range(1, G):
                m = self.mw1[prev]
                lat.append(m)
                prev = (base[:, g].float() + F.linear(m, self.mw2).float()).argmax(-1)
                self.out[:b, g] = prev
            if lat:
                lat = torch.stack([lat[0]] + lat, 1)
                torch.sigmoid(F.linear(torch.cat([hn, lat], -1), self.conf))

    def _standalone_piece(self, b, j, p, a=0, z=None, z2=None):
        """One piece of step j of a standalone LM for streams [0, b): layers [a, z), or the lm_head."""
        t = self.ids.shape[1] if j == 0 else 1
        if p in ("emb", "dq", "da", "do", "dm", "dd", "lmn", "lmv", "lmf"):      # --fine-arows (see __init__)
            tok_in, pos = (self.ids[:b], self.ctx) if j == 0 else (self.s_tok[:b], self.ctx + self.acc + j - 1)
            if p == "emb":
                self.s_x[:b, :t] = self.embed[tok_in]
            elif p == "lmn":
                self.s_hn2[:b, :1] = rms(self.s_x[:b, t - 1:t], self.norm)
                self.s_best2[:b] = float("-inf")
            elif p == "lmv":
                val, idx = F.linear(self.s_hn2[:b, :1].reshape(b, -1), self.lm[a:z]).max(-1, keepdim=True)
                upd = val > self.s_best2[:b]
                self.s_best2[:b] = torch.where(upd, val, self.s_best2[:b])
                self.s_tok[:b] = torch.where(upd, idx + a, self.s_tok[:b])
            elif p == "lmf":
                self.out[:b, j] = self.s_tok[:b, 0]
            else:
                self._layer_piece(b, t, pos, p, a, z or 0, z2 or 1)
            return
        if p == "layers":
            tok_in, pos = (self.ids[:b], self.ctx) if j == 0 else (self.s_tok[:b], self.ctx + self.acc + j - 1)
            x = self.embed[tok_in] if a == 0 else self.s_x[:b, :t]
            cos, sin = self.rope_at(pos, t)
            for i in range(a, z):
                x = self.layers[i](x, x, self.kc[i], self.vc[i], pos, cos, sin)
            self.s_x[:b, :t] = x
        else:
            lg = F.linear(rms(self.s_x[:b, t - 1:t], self.norm), self.lm)
            tok = lg.argmax(-1)
            if self.want_conf:
                self.tconf[:b, j] = torch.softmax(lg, -1).amax(-1)[:, 0]
            self.s_tok[:b] = tok
            self.out[:b, j] = tok[:, 0]

    def _block_w(self, b, G):
        save, self.steps = self.steps, G
        try:                                             # same code as the full block, G positions
            self._dspark(b) if self.kind == "dspark" else self._dflash(b)
        finally:
            self.steps = save

    # --- --tiers K1 (two-tier rounds, SegServer.serve_tiers; default off: nothing below is called or allocated) ------
    # The round state lives in ONE set of static buffers (the CUDA graphs are captured on their addresses), so to
    # interleave batches the server copies the live rows of the state of a stepwise round into a per-batch shadow slot
    # and back (GPU -> GPU, eager copies into the same buffers: the graphs stay valid). What a stepwise round carries
    # from one unit (step) to the next, after j units, for its rows [0, n):
    #   * K / V cache tail: positions [ctx, ctx + acc + j - 1) of every layer (the accepted tokens written by unit 0, one
    #     drafted token per later unit; positions < ctx are the static context, never written);
    #   * s_tok (input token of the next unit), s_hid (EAGLE-3: hidden state of the next unit's input);
    #   * out[:, :j] (drafted tokens), tconf[:, :j] (--conf).
    # Everything else is written and read within one unit (s_h1, s_act, s_fc / af pieces of unit 0, s_qbd, s_sc, s_o,
    # s_res, s_q, s_ao, s_hn, s_best, s_lse, s_x, s_best2 ...) or static per round (ids, feats). Server-side caches in
    # launch() are per key (bucket, step), not per batch (tick / notice durations).
    def tier_alloc(self, nslots):
        """Shadow buffers for nslots batches (rows for max_batch streams, tail for the longest round)."""
        if not self.stepwise:
            raise SystemExit("--tiers is implemented for stepwise drafters only (EAGLE-3, standalone)")
        S, tail = self.out.shape[0], self.acc + self.steps
        kvs = (S, tail) + tuple(self.kc[0].shape[2:])
        self.tier_sh = []
        for _ in range(nslots):
            sh = dict(tok=torch.zeros_like(self.s_tok), out=torch.zeros_like(self.out),
                      k=[torch.zeros(kvs, device=self.dev, dtype=self.dt) for _ in self.kc],
                      v=[torch.zeros(kvs, device=self.dev, dtype=self.dt) for _ in self.vc])
            if self.kind == "eagle3":
                sh["hid"] = torch.zeros_like(self.s_hid)
            if self.want_conf:
                sh["conf"] = torch.zeros_like(self.tconf)
            self.tier_sh.append(sh)
        self.tier_ev = torch.cuda.Event()
        return sum(t.numel() * t.element_size() for sh in self.tier_sh for x in sh.values()
                   for t in (x if isinstance(x, list) else [x]))

    def _tier_pairs(self, slot, n, j):
        """(live view, shadow view) of every state buffer of rows [0, n) after j units."""
        sh, L, c = self.tier_sh[slot], (self.acc + j - 1) if j > 0 else 0, self.ctx
        out = [(self.s_tok[:n], sh["tok"][:n])]
        if "hid" in sh:
            out.append((self.s_hid[:n], sh["hid"][:n]))
        if j > 0:
            out.append((self.out[:n, :j], sh["out"][:n, :j]))
            if "conf" in sh:
                out.append((self.tconf[:n, :j], sh["conf"][:n, :j]))
        if L > 0:
            out += [(kc[:n, c:c + L], k[:n, :L]) for kc, k in zip(self.kc, sh["k"])]
            out += [(vc[:n, c:c + L], v[:n, :L]) for vc, v in zip(self.vc, sh["v"])]
        return out

    def snapshot(self, slot, n, j):
        """Copy the round state of rows [0, n) after j units into shadow slot `slot`. Returns bytes copied."""
        nb = 0
        for live, sh in self._tier_pairs(slot, n, j):
            sh.copy_(live)
            nb += live.numel() * live.element_size()
        return nb

    def restore(self, slot, n, j):
        """Copy shadow slot `slot` (rows [0, n), j units) back into the live buffers. Returns bytes copied."""
        nb = 0
        for live, sh in self._tier_pairs(slot, n, j):
            live.copy_(sh)
            nb += live.numel() * live.element_size()
        return nb


class Parts:
    """A unit captured as several short CUDA graphs (--seg fine): the server can yield between them."""

    def __init__(self, parts, alt=None):
        self.parts = parts
        # --adapt: {index of the first piece of a group: (index after its last piece, ONE graph that computes the
        # whole group, [its duration estimate])}: the server runs the coarse graph when it knows it fits
        self.alt = alt

    def replay(self):
        for g in self.parts:
            g.replay()


class EagerPart:
    """--eager: a piece that is run as plain PyTorch calls instead of a captured CUDA graph, so that every kernel is an
    ordinary launch (for interposition layers that schedule or split individual kernels, e.g. the LithOS reproduction;
    a graph launch is opaque to them)."""

    def __init__(self, fn):
        self.fn = fn

    def replay(self):
        self.fn()


# KIT_GATE_FB_SMCTRL=<M> (retreat by TPC mask with libsmctrl, checked on driver 580 with
# an A100; default off): the libsmctrl twin of KIT_GATE_FALLBACK_REST=<M>. The fall-back pieces are the same
# pieces confined to the TPCs that remain after the host's first M SMs (TPCs ceil(M/2)..53), on the drafter's OWN stream:
# no green context, no second stream, no read-back to wait for them. Measured rules this relies on:
#   * eager launches take the process-wide global mask that is set at the moment of the launch (0.36 us per set);
#   * a CUDA graph takes the global mask at its FIRST replay and keeps it for ever (capture time does not matter);
#   * the next-launch mask does not apply to graph replays and leaks to the next eager launch: not used.
# So graph pieces are "baked": every wide graph is first replayed with mask 0, every narrow twin with the retreat mask;
# --eager pieces set the retreat mask around their own launches. Without the variable none of this is loaded.
SMCTRL_LIB_DEFAULT = "third_party/libsmctrl/libsmctrl.so"
_SMCTRL = []          # the live SmctrlRetreat (restored on graceful exit and at exit)


def _graphs_in(gs):
    """Every CUDA graph object of a graph set (pieces, --adapt coarse groups, K/V-sync graphs, unsplit units)."""
    out = []
    for obj in gs.values():
        if isinstance(obj, torch.cuda.CUDAGraph):
            out.append(obj)
            continue
        out += [p for p in getattr(obj, "parts", ()) if isinstance(p, torch.cuda.CUDAGraph)]
        out += [v[1] for v in (getattr(obj, "alt", None) or {}).values() if isinstance(v[1], torch.cuda.CUDAGraph)]
    return out


class SmctrlRetreat:
    """libsmctrl global mask (ctypes; header: `extern void libsmctrl_set_global_mask(uint64_t mask);`, a SET bit
    DISABLES that TPC). Never a mask that disables every TPC."""

    def __init__(self, M):
        import atexit
        import ctypes
        path = os.environ.get("KIT_SMCTRL_LIB", SMCTRL_LIB_DEFAULT)
        try:
            lib = ctypes.CDLL(path)
            f = lib.libsmctrl_set_global_mask
        except (OSError, AttributeError) as e:
            sys.exit(f"ERROR KIT_GATE_FB_SMCTRL: cannot use libsmctrl at {path} ({type(e).__name__}: {e}); "
                     f"refusing to run without the retreat")
        f.argtypes, f.restype = [ctypes.c_uint64], None
        self.lib, self._f, self.path = lib, f, path
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        self.n_tpc = int(os.environ.get("KIT_SMCTRL_TPCS", "0") or 0) or sms // 2
        if not 4 <= self.n_tpc <= 64:
            sys.exit(f"ERROR KIT_GATE_FB_SMCTRL: {self.n_tpc} TPCs cannot be addressed by a 64-bit global mask")
        give = -(-M // 2)                                  # TPCs the host keeps: its first M SMs
        self.give = min(max(give, 1), self.n_tpc - 2)      # at least 2 TPCs stay with the drafter
        if self.give != give:
            print(f"WARN KIT_GATE_FB_SMCTRL={M}: clamped to give up {self.give} TPCs (at least 2 of {self.n_tpc} remain)",
                  flush=True)
        self.n_on = self.n_tpc - self.give
        self.full = (1 << self.n_tpc) - 1
        self.mask = (1 << self.give) - 1                   # TPCs 0..give-1 disabled -> drafter on give..n_tpc-1
        assert 0 < self.mask < self.full and bin(self.full & ~self.mask).count("1") == self.n_on >= 2
        self.registered = False
        _SMCTRL.append(self)
        atexit.register(self.restore)
        print(f"INFO smctrl retreat: {path}, device {sms} SMs = {self.n_tpc} TPCs; host keeps TPCs 0-{self.give - 1} "
              f"(first {M} SMs), drafter falls back to TPCs {self.give}-{self.n_tpc - 1} ({2 * self.n_on} SMs), "
              f"mask 0x{self.mask:x}", flush=True)

    def set(self, mask):
        if mask & ~self.full or mask & self.full == self.full:
            raise ValueError(f"refusing TPC mask 0x{mask:x}")
        self._f(mask)                                      # the first call registers libsmctrl's launch callback
        self.registered = True

    def restore(self):
        if self.registered:
            try:
                self._f(0)
            except Exception:
                pass

    def bake(self, gs, mask):
        """FIRST replay of every graph in gs under `mask`, then back to 0. Returns the number of graphs."""
        gl = _graphs_in(gs)
        torch.cuda.synchronize()
        self.set(mask)
        try:
            for g in gl:
                g.replay()
            torch.cuda.synchronize()
        finally:
            self.set(0)
        return len(gl)

    def wrap_eager(self, gs):
        """--eager pieces of the narrow set: launched with the retreat mask set (read at launch time, so no wait)."""
        n = 0
        for obj in gs.values():
            ps = getattr(obj, "parts", None)
            if isinstance(ps, list):
                for i, p in enumerate(ps):
                    if isinstance(p, EagerPart):
                        ps[i] = MaskedEagerPart(p.fn, self)
                        n += 1
        return n


class MaskedEagerPart(EagerPart):
    """An --eager piece that runs on the TPCs of the retreat mask (KIT_GATE_FB_SMCTRL)."""

    def __init__(self, fn, smk):
        super().__init__(fn)
        self.smk = smk

    def replay(self):
        self.smk._f(self.smk.mask)
        try:
            self.fn()
        finally:
            self.smk._f(0)


# --- partial release of the level-3 fall-back (KIT_GATE_FB_FRAC / KIT_GATE_FB_BUDGET; both default off) -------------
# Level 2 never retreats (host ~1.00-1.03x, drafter limited by time); level 3 retreats every piece while the host is busy
# (host 1.06-1.11x). What the host pays at level 3 is what runs CONCURRENTLY with it on the disjoint SMs, and it depends on
# the kind of piece (measured on an A100): attention ~5 % < MLP ~7 % < vocabulary projection ~9 % (which
# also drives the card into its power cap). So release only a fraction f of the piece time that WOULD retreat (the
# "eligible" pieces: fall-back partition present, kind not in KIT_GATE_FB_DENY, host busy past patience or saturated),
# cheapest kinds first; the rest waits for the flag exactly as at level 2. Not to be confused with KIT_GATE_FEEDBACK,
# which controlled how long the drafter pauses: that does not move the host's p99; this controls how much runs
# next to the host.
# Cost classes of the piece kinds (Parts.names = str(piece[0]) of SegDrafter.plist0 / plist). Every kind the three
# drafters with --seg fine can produce is listed; anything else (an unsplit unit, the K/V-sync graph, a future kind) is
# FB_CLASS_UNKNOWN = treated as MORE expensive than the vocabulary projection: released last.
FB_COST_CLASS = {
    # 0 attention (the attention block incl. its QKV / output projections, whose weights are small next to the MLP's)
    "0": 0, "rq": 0, "ra": 0, "ro": 0, "aq": 0, "as": 0, "am": 0, "av": 0, "ao": 0,         # EAGLE-3
    "dq": 0, "da": 0, "do": 0, "attn": 0, "emb": 0,                                        # DSpark / standalone
    "injk": 0,                         # DSpark --fine-inj: K / V projections of one layer (the K/V part of "dq")
    # 1 MLP and the other weight-bound GEMMs (fc of the target features; whole layers = attention + MLP)
    "1": 1, "2": 1, "af": 1,                                                               # EAGLE-3
    "dm": 1, "dd": 1, "mlp": 1, "layers": 1, "inj": 1,                                     # DSpark / standalone
    "injf": 1,                         # DSpark --fine-inj: fc of the target features (as EAGLE-3's "af") + block input
    # 2 vocabulary projection, its norm / final write, and the DSpark heads that read vocabulary-sized rows
    "3": 2, "ln": 2, "lv": 2, "lf": 2,                                                     # EAGLE-3
    "lm": 2, "lmn": 2, "lmv": 2, "lmf": 2, "h0": 2, "hd": 2, "hc": 2, "head": 2,           # DSpark / standalone
}
FB_CLASS_UNKNOWN = 3
FB_NCLASS = 4
FB_W_DEFAULT = 1e-4          # s; weight of a piece without a profiled duration (counted in FracRelease.n_default)


class FracRelease:
    """Which eligible pieces go onto the fall-back partition so that, measured in profiled piece time, a fraction f of
    the eligible time is released, cheapest classes first. Deterministic (no random numbers), no CUDA.

    Two layers.
    PLAN (strict order): per round of the current bucket (unit(): SegServer passes the pieces and profiled durations of
    a whole round, all steps of a stepwise drafter / the block of a block drafter; denied kinds left out), the marginal
    class m is the class where the cumulative time, cheapest class first, crosses fe x the round's total, and phi = the
    part of class m's time needed to reach it. Classes cheaper than m are always released, more expensive ones never,
    class m at rate phi through an error-diffusion bucket of its own (owed += phi x w; release when the owed time reaches
    half the piece, then pay one piece). So at every single decision the class order holds strictly. Planning per round
    and not per step matters: EAGLE-3's first step carries the fc pieces (MLP class); per step the marginal class would be
    MLP in step 0 and attention in the others, and MLP pieces would go while attention pieces wait.
    CLOSED LOOP (fe): the plan alone gives share f only if the eligible pieces had the round's mix. They do not: a held
    piece waits for the host to go idle, so it ends the run of eligible pieces of that host batch, and the pieces after
    it run on the whole card (not eligible). In a time-based simulation (tests/test_fbfrac.py) the plan alone gave 0.76
    instead of 0.6. So the plan uses an effective fraction fe = clamp(fb + debt / scale), recomputed after every
    decision (O(classes): the round's class totals are cached), where debt = f x eligible time - released time, decayed
    over `horizon` seconds of ELIGIBLE time (not wall time), and fb integrates debt / scale with time constant `tau`
    (eligible seconds): a PI controller whose integral part learns that structural offset. The gains trade accuracy
    against class-order leaks over time (a stiff loop swings fe across classes: m moves, the order holds at each decision
    but not in the aggregate). Defaults scale 4 ms, tau 20 ms, horizon 50 ms (tests/test_fbfrac.py, time-based model):
    within 1 point of f after 200 rounds (BERT-like host: 1000), mean aggregate leak 0.8 % (largest: 10 % of the MLP
    class released while attention was at 94 %); after only 20 rounds the median error is 3.5 points (max 30 points on a
    BERT-like host with 0.3 ms of eligible time), because 20 rounds hold only 0.3-20 ms of eligible piece time.
    f >= 1 and f <= 0 short-cut to "always" / "never" (exactly today's level 3 / level 2 decision for the piece); set_f()
    (budget controller) restarts the loop at the new f without a catch-up burst.
    Variants tried in tests/test_fbfrac.py and dropped: the marginal class from a decayed estimate of the eligible mix,
    or moved by a global debt with hysteresis (both broke the class order near a class boundary: the eligible mix swings
    within a round, attention / MLP / vocabulary pieces come in blocks); class m driven by a clamped global debt (less
    accurate; letting it spill into class m+1 leaked 5-13 % of the vocabulary projection while MLP was not fully out)."""

    def __init__(self, f, deny=(), horizon=0.05, scale=0.004, tau=0.02):
        self.f = min(1.0, max(0.0, float(f)))
        self.fe = self.fb = self.f            # effective fraction of the plan (closed loop) and its integral part
        self.tau = float(tau)
        self.deny = frozenset(deny)
        self.h, self.scale = float(horizon), float(scale)
        self.m, self.phi = 0, 0.0             # plan of the current round: marginal class and its release rate
        self.tots = {}                        # plan key -> class totals of a round (s)
        self.tot = [1.0] + [0.0] * (FB_NCLASS - 1)   # totals of the current round (before the first unit(): attention)
        self.owed = [0.0] * FB_NCLASS         # error-diffusion bucket per class (s of piece time owed to the partition)
        self.debt = 0.0                       # decayed f x eligible - released (s)
        self.elig = [0.0] * FB_NCLASS         # cumulative eligible piece time per class (s, profiled durations)
        self.rel = [0.0] * FB_NCLASS          # cumulative released piece time per class
        self.n_dec = self.n_default = 0
        self.unknown = set()

    @staticmethod
    def cls(kind):
        return FB_COST_CLASS.get(kind, FB_CLASS_UNKNOWN)

    def set_f(self, f):
        self.f = self.fe = self.fb = min(1.0, max(0.0, float(f)))
        self.debt = 0.0
        self.owed = [0.0] * FB_NCLASS

    def totals(self, pieces):
        tot = [0.0] * FB_NCLASS
        for kind, w in pieces:
            if kind not in self.deny:
                tot[self.cls(kind)] += max(0.0, w)
        return tot

    @staticmethod
    def plan(tot, f):
        """(marginal class, its release rate) for a round with class totals `tot` at fraction f."""
        want, cum = f * sum(tot), 0.0
        for c in range(FB_NCLASS):
            if tot[c] > 0.0 and cum + tot[c] >= want:
                return c, min(1.0, max(0.0, (want - cum) / tot[c]))
            cum += tot[c]
        return FB_NCLASS - 1, 1.0

    def unit(self, key, pieces):
        """Start of a unit: closed-loop fe, then the plan for the round. pieces: callable -> [(kind, s), ...] of the
        scope the plan is for (SegServer: the whole round of the bucket); its class totals are cached per key."""
        tot = self.tots.get(key)
        if tot is None:
            tot = self.tots[key] = self.totals(pieces())
        self.tot = tot
        self.replan()

    def replan(self, w=0.0):
        if 0.0 < self.f < 1.0:
            if self.tau > 0.0 and w > 0.0:    # integral part: learns the structural offset (held pieces end runs)
                self.fb = min(1.0, max(0.0, self.fb + (self.debt / self.scale) * (w / self.tau)))
            self.fe = min(1.0, max(0.0, self.fb + self.debt / self.scale))
        self.m, self.phi = self.plan(self.tot, self.fe)

    def decide(self, kind, w):
        """One eligible piece of kind `kind` (str or None) and profiled duration w (s): True = run it on the partition."""
        if kind in self.deny:                 # denied kinds never go and are not eligible (the caller filters them too)
            return False
        c = self.cls(kind)
        if c == FB_CLASS_UNKNOWN and kind not in self.unknown:
            self.unknown.add(kind)
        w = max(0.0, float(w))
        self.n_dec += 1
        self.elig[c] += w
        if self.f >= 1.0:
            go = True
        elif self.f <= 0.0:
            go = False
        else:
            if c != self.m:
                go = c < self.m               # cheaper than the marginal class: always; more expensive: never
            else:                             # the marginal class: error diffusion at rate phi
                self.owed[c] += self.phi * w
                go = self.owed[c] >= 0.5 * w
                if go:
                    self.owed[c] -= w
            if self.h > 0.0:
                self.debt *= math.exp(-w / self.h)
            self.debt += self.f * w - (w if go else 0.0)
            self.replan(w)                    # O(classes): the round's class totals are cached
        if go:
            self.rel[c] += w
        return go

    def note(self, kind, w):
        """Extra piece time that rode along with a released piece (--fb-coarse: a whole group as one graph)."""
        c = self.cls(kind)
        self.elig[c] += w
        self.rel[c] += w

    def share(self):
        e = sum(self.elig)
        return sum(self.rel) / e if e > 0.0 else 0.0


class FracBudget:
    """KIT_GATE_FB_BUDGET: adjust f so that the host's recent p99 stays <= ratio x its p99 alone (AIMD, no CUDA).

    Source of the host's p99: gate.Gate.slack() -> (slack, p99 ms), the same channel KIT_GATE_FEEDBACK reads. The host
    (hostsvc.py, gate.after_batch) publishes it only when it has KIT_SLO_MS: the p99 of its LAST 512 requests, server
    side (arrival at the server to batch end), recomputed every 64 requests. So:
      * one publication = 64 new host requests; the window is made only of requests that saw the current f after 8
        publications (512 requests). `minpub` (default 8) publications must have been seen since the last move before
        the next one: at 1000 req/s that is 0.5 s (the 2 s period dominates), at 30 req/s (BERT) ~17 s -- the
        controller simply holds f in between (counted in n_hold). p99 of 512 requests = the 6th largest: still noisy
        at the 1 % level, hence the margin band below.
      * a publication is detected as a CHANGE of the (slack, p99) pair; two publications with identical values are
        counted as one (and none is counted while this drafter is not launching units): undercounting only makes the
        controller hold longer.
    Controller, every `period` s: no p99 yet or too few publications -> hold. r = p99 / solo. r > ratio -> f x 0.5 (0
    below `floor`); r < ratio - margin -> f + 0.1 (at most fmax); otherwise hold."""

    def __init__(self, ratio, solo_ms, f0=0.0, fmax=1.0, period=2.0, minpub=8, margin=0.01, dec=0.5, inc=0.1,
                 floor=0.05):
        self.ratio, self.solo = float(ratio), float(solo_ms)
        self.fmax = min(1.0, max(0.0, float(fmax)))
        self.f = min(self.fmax, max(0.0, float(f0)))
        self.period, self.minpub, self.margin = float(period), int(minpub), float(margin)
        self.dec, self.inc, self.floor = float(dec), float(inc), float(floor)
        self.last_pub, self.n_pub = None, 0
        self.t_eval = self.t_prev = self.t_first = None
        self.f_int = 0.0                       # integral of f over time (for the mean)
        self.n_down = self.n_up = self.n_hold = 0
        self.r = 0.0                           # last p99 / solo seen at an evaluation

    def observe(self, pub):
        """pub = gate.slack(): count publications (changes of the pair; (0, 0) = nothing published yet)."""
        if pub[1] > 0.0 and pub != self.last_pub:
            self.last_pub = pub
            self.n_pub += 1

    def update(self, now, pub):
        """Call often (once per unit). Returns the new f when it moved, else None."""
        self.observe(pub)
        if self.t_first is None:
            self.t_first = self.t_prev = self.t_eval = now
            return None
        self.f_int += self.f * (now - self.t_prev)
        self.t_prev = now
        if now - self.t_eval < self.period:
            return None
        self.t_eval = now
        if self.last_pub is None or self.n_pub < self.minpub:
            self.n_hold += 1
            return None
        self.r = r = self.last_pub[1] / self.solo
        f0 = self.f
        if r > self.ratio:
            f = self.f * self.dec
            self.f = 0.0 if f < self.floor else f
        elif r < self.ratio - self.margin:
            self.f = min(self.fmax, self.f + self.inc)
        if self.f == f0:
            self.n_hold += 1
            return None
        if self.f < f0:
            self.n_down += 1
        else:
            self.n_up += 1
        self.n_pub = 0                         # the next move waits for a window that saw the new f
        return self.f

    def mean_f(self):
        dt = (self.t_prev - self.t_first) if self.t_first is not None else 0.0
        return self.f_int / dt if dt > 0.0 else self.f


def _piece_weights(g0, keys, stepwise, out):
    """KIT_GATE_FB_FRAC / _BUDGET: GPU time of every piece (CUDA events, median of 3, wide graph set, card otherwise idle
    at startup), in seconds: {key: [s, ...]}. Stepwise drafters: steps >= 2 have the same pieces as step 1 (only the
    context is one position longer), so only steps 0 and 1 are timed; SegServer looks steps >= 2 up under step 1."""
    W = {}
    for key in keys:
        if key[1] == -1 or (stepwise and key[1] >= 2):
            continue
        obj = g0[key]
        ws = []
        for p in getattr(obj, "parts", (obj,)):
            ts = []
            for _ in range(3):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                e0.record(); p.replay(); e1.record()
                torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1) / 1e3)
            ws.append(sorted(ts)[1])
        W[key] = ws
    out[:1, 0].cpu()
    return W


class SegServer:
    def __init__(self, m, graphs, buckets, t0, t1, args, rung=None, fb=None):
        self.m, self.graphs, self.buckets, self.args, self.rung = m, graphs, buckets, args, rung
        self.t0, self.t1 = t0, t1                       # stepwise: per bucket; dspark: t0[(B, width)]
        self.f, self.margin, self.kmin = 1.0, args.margin, args.kmin
        self.units = min(m.units, args.kmax) if getattr(args, "kmax", 0) and m.stepwise else m.units
        self.stats = {"batches": 0, "units": 0, "cut_pressure": 0, "rejected": 0}
        import gate
        self.gate = gate.from_env() if args.gate else None
        self.gate_wait, self.busy_since, self.fb_parts = 0.0, None, 0
        # advance notice of the host's next batch (KIT_GATE_NOTICE=off|fit|block, guard in ms)
        self.notice_mode = os.environ.get("KIT_GATE_NOTICE", "off")
        self.notice_guard = float(os.environ.get("KIT_GATE_NOTICE_GUARD_MS", "0.1")) / 1e3
        self.after = float(os.environ.get("KIT_GATE_AFTER_MS", "0")) / 1e3     # --adapt, host without a window
        self.host_window = 0.0                                                 # read from the host's gate file
        self.coarse_n = self.group_n = 0
        self.fb_coarse = getattr(args, "fb_coarse", False)       # on the fallback partition: unsplit operators
        # --seg-sync (default "cpu" = read one element back, as before): "event" waits for the piece by
        # spinning on a CUDA event (no copy, no blocking driver call: ~9 us less per piece),
        # "sync" calls torch.cuda.synchronize(). Pieces on a fallback partition / flex rung always use the read-back
        # (their graphs run on another stream / context).
        self.seg_sync = getattr(args, "seg_sync", "cpu")
        self.sync_ev = torch.cuda.Event() if self.seg_sync in ("event", "tick") else None
        # fall-back pieces on the drafter's own stream (KIT_GATE_FB_SMCTRL: TPC-masked twins, not a green context): they
        # are waited for like ordinary pieces (event / sync per --seg-sync; never timed submission), not by a read-back
        self.fb_same_stream = bool(getattr(args, "fb_same_stream", False))
        # --seg-sync tick (Hummingbird's kernel-tick, arXiv 2601.04071): do not wait for a piece at all. The
        # next piece is submitted when the profiled duration of the current one, minus a lead for the launch latency,
        # has elapsed on the CPU clock; the host flag is still checked before every submission. So at most one piece is
        # queued behind the running one. Durations are learned per (bucket, step, piece) from the first passes (waited
        # for with an event, host idle, smallest value). A real wait re-anchors the clock at the end of every unit and
        # after every KIT_TICK_ANCHOR timed pieces (the paper does not say how it handles drift; this is ours).
        # --plan-wait (default off): the time model so far is GPU time only
        # (f = observed compute / solo); the time spent WAITING for the host between pieces is left out on purpose, so
        # that a host burst does not poison f. But next to a busy host a unit takes compute / (1 - host share) of wall
        # time (a low-priority job behind a non-preemptive high-priority one), and the server then starts steps that
        # end after the deadline: whole rounds late instead of shorter rounds on time. With --plan-wait every
        # prediction is stretched by s_wait = EWMA(wall time of a unit / its compute time), measured here, nothing
        # needed from the host: the number of tokens a batch can afford is decided up front with the yielding included.
        # KIT_GATE_FB_DENY=<piece kind>,... (default empty): these pieces never run on the
        # fall-back partition, they wait for the host like at level 2. Reason (measured on an A100): next to a host on
        # disjoint SMs the vocabulary projection costs the host ~9 % (it also drives the card into its power limit, the
        # clock drops for both sides), attention ~5 %.
        self.fb_deny = set(x for x in os.environ.get("KIT_GATE_FB_DENY", "").split(",") if x)
        # KIT_GATE_FEEDBACK=<lo>:<hi>[:<period s>] (default off): slow feedback on the
        # host's latency slack (1 - its recent p99 / the latency it defends; published by the host when it is given
        # KIT_SLO_MS, as for the older control loops). Every period: slack below <lo> -> tighten one notch, above <hi>
        # -> relax one notch. The actuator is a pause after every piece, <theta> x the piece's own duration (theta from
        # the ladder below): it lowers the share of time a drafter piece is on the GPU, which is what the probability
        # that a host batch has to wait is proportional to. Insurance, not the mechanism: with fine pieces it should
        # never tighten.
        fb_ = os.environ.get("KIT_GATE_FEEDBACK", "")
        self.fbk = tuple(float(x) for x in fb_.split(":")) if fb_ else None
        self.fbk_ladder, self.fbk_i, self.fbk_t, self.fbk_moves = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0], 0, 0.0, 0
        self.plan_wait = bool(getattr(args, "plan_wait", False))
        self.s_wait = 1.0
        self.tiers = int(getattr(args, "tiers", 0) or 0)      # --tiers K1: serve_tiers() instead of serve(); 0 = off
        self.tick_t = {}
        self.tick_lead = float(os.environ.get("KIT_TICK_LEAD_US", "15")) / 1e6
        self.tick_anchor = int(os.environ.get("KIT_TICK_ANCHOR", "8"))
        self.tick_learn = int(os.environ.get("KIT_TICK_LEARN", "6"))
        self.st = dict(run=0.0, both=0.0, fb=0.0, fbboth=0.0)     # seconds: computing / while the host executes / on the partition
        self.st_t = 0.0
        self.hw_t = 0.0
        self.part_t, self.notice_n = {}, 0
        self.busy_ewma, self.sat = 0.0, args.gate_saturated
        self.patience = args.gate_patience_ms / 1e3
        self.kv_sync = getattr(args, "kv_sync", False) and m.kind == "eagle3"
        self.busy_tau = float(os.environ.get("KIT_GATE_BUSY_TAU", "0.2"))
        self.busy_tauf = float(os.environ.get("KIT_GATE_BUSY_TAUF", "0.05"))
        self.ingress = gate.Ingress(os.environ["KIT_INGRESS_KEY"]) if os.environ.get("KIT_INGRESS_KEY") and args.gate else None
        c = os.environ.get("KIT_GATE_SLACK", "")          # "<shrink below>:<grow above>:<cool-down s>", e.g. 0.05:0.10:5
        self.ctrl = tuple(float(x) for x in c.split(":")) if c else None
        self.t_ctrl = self.next_up = self.off_until = self.neg_since = 0.0
        self.forced = 0
        self.table, self.tlevel, self.rate, self.t_rate, self.cnt0, self.next_fix, self.n_fix = None, 1, 0.0, 0.0, 0, 0.0, 0
        if os.environ.get("KIT_GATE_TABLE") and self.ingress is not None:
            import hosttable
            self.table = hosttable.Table(os.environ["KIT_GATE_TABLE"])
            self.slo_ms = float(os.environ.get("KIT_SLO_MS", "0") or 0)
            self.tmargin = float(os.environ.get("KIT_GATE_TABLE_MARGIN", "0.1"))
            print(f"INFO table control: {os.environ['KIT_GATE_TABLE']}, defended {self.slo_ms} ms, margin {self.tmargin}", flush=True)
        self.n_trip, self.slack_sum, self.slack_n = 0, 0.0, 0
        h = os.environ.get("KIT_GATE_FB_HOLD", "")
        self.fb_hold = tuple(float(x) for x in h.split(":")) if h else (1.0, 0.0)
        self.hold_until = 0.0
        # fallback partitions: a ladder of graph sets (smallest first), one interference factor per level, seeded
        # with the ratio measured at startup. self.fb / self.f_fb always refer to the current level.
        self.fbs = fb if isinstance(fb, list) else ([fb] if fb is not None else [])
        self.f_fbs = list(getattr(args, "fb_ratios", None) or [4.0] * len(self.fbs))
        self.fb_sms = list(getattr(args, "fb_sms", None) or [0] * len(self.fbs))
        self.lvl, self.fb_map = 0, getattr(args, "fb_map", None)
        self.lvl_units = [0] * max(1, len(self.fbs))
        self.sig_sum, self.sig_n, self.t_info = [0.0] * 6, 0, time.perf_counter()
        # share of wall time the host's flag was set, as seen at our own segment starts (~0.2 s horizon): a load
        # signal that needs nothing from the host beyond the flag itself
        self.busy_slow, self.busy_fast, self.t_busy = 0.0, 0.0, time.perf_counter()
        # prediction log: one line per finished batch: bucket, units run, tokens/width, predicted ms from the
        # solo profile alone, interference factor f at batch start, actual ms, rounds in the batch
        self.plog = open(args.predlog, "w") if args.predlog else None
        # KIT_GATE_FB_FRAC=<f in [0, 1]> / KIT_GATE_FB_BUDGET=<ratio> (both default off; gate options fbfrac= / fbbudget=):
        # release only a fraction f of the eligible piece time onto the fall-back partition, cheapest kinds first
        # (FracRelease); with the budget, f follows the host's recent p99 (FracBudget; f starts at 0, or at
        # KIT_GATE_FB_FRAC, which is then also the upper bound). f = 0: exactly level 2 (the partition is kept, unused).
        self.fbf = self.fbb = None
        fr_, bu_ = os.environ.get("KIT_GATE_FB_FRAC", ""), os.environ.get("KIT_GATE_FB_BUDGET", "")
        if fr_ or bu_:
            if not self.fbs or self.gate is None:
                sys.exit("ERROR KIT_GATE_FB_FRAC / KIT_GATE_FB_BUDGET need --gate and a fall-back partition "
                         "(KIT_GATE_FALLBACK_REST / KIT_GATE_FALLBACK_SMS or KIT_GATE_FB_SMCTRL)")
            f0 = float(fr_) if fr_ else None
            if f0 is not None and not 0.0 <= f0 <= 1.0:
                sys.exit(f"ERROR KIT_GATE_FB_FRAC={fr_}: must be in [0, 1]")
            f_init = f0
            if bu_:
                solo = float(os.environ.get("KIT_GATE_FB_SOLO_MS", "0") or 0)
                if solo <= 0.0 or float(bu_) <= 0.0:
                    sys.exit("ERROR KIT_GATE_FB_BUDGET needs KIT_GATE_FB_SOLO_MS = the host's p99 alone (server side, ms; "
                             "mech/gate/mode.sh sets it) and the host started with KIT_SLO_MS (it publishes its p99 then)")
                self.fbb = FracBudget(float(bu_), solo, f0=0.0 if f0 is None else f0, fmax=1.0 if f0 is None else f0,
                                      period=float(os.environ.get("KIT_GATE_FB_BUDGET_PERIOD", "2") or 2),
                                      minpub=int(os.environ.get("KIT_GATE_FB_BUDGET_MINPUB", "8") or 8),
                                      margin=float(os.environ.get("KIT_GATE_FB_BUDGET_MARGIN", "0.01") or 0.01))
                f_init = self.fbb.f
            # KIT_GATE_FB_FRAC_LOOP=<scale ms>:<tau ms>[:<horizon ms>] (default 4:20:50) tunes FracRelease's closed loop;
            # "off" = the plan alone (strict class order in aggregate too, but the share overshoots f, see FracRelease)
            lp = os.environ.get("KIT_GATE_FB_FRAC_LOOP", "")
            if lp == "off":
                self.fbf = FracRelease(f_init, self.fb_deny, scale=float("inf"), tau=0.0)
            elif lp:
                v = [float(x) / 1e3 for x in lp.split(":")]
                self.fbf = FracRelease(f_init, self.fb_deny, scale=v[0], tau=v[1], horizon=v[2] if len(v) > 2 else 0.05)
            else:
                self.fbf = FracRelease(f_init, self.fb_deny)
            self.fbf_w = getattr(args, "fb_piece_w", None) or {}
            self.fbf_t = time.perf_counter()
            print(f"INFO fbfrac: f {self.fbf.f:.3f}" + (
                f", budget {self.fbb.ratio} x solo {self.fbb.solo:.3f} ms (period {self.fbb.period} s, >= "
                f"{self.fbb.minpub} p99 publications = {64 * self.fbb.minpub} host requests between moves, margin "
                f"{self.fbb.margin}, f <= {self.fbb.fmax})" if self.fbb else "")
                  + f"; {len(self.fbf_w)} profiled piece lists; deny {sorted(self.fb_deny) or '-'}", flush=True)

    def fbf_stat(self):
        """Fields appended to the STAT line with KIT_GATE_FB_FRAC / _BUDGET (key=float, like the others): current f,
        cumulative eligible / released piece time (s, profiled), released share, the closed loop's effective fraction;
        budget: time-mean f, moves down / up, holds."""
        s = " fbf=%.4f fbel=%.4f fbrel=%.4f fbshare=%.4f fbfe=%.4f" % (
            self.fbf.f, sum(self.fbf.elig), sum(self.fbf.rel), self.fbf.share(), self.fbf.fe)
        if self.fbb is not None:
            s += " fbfmean=%.4f fbdec=%d fbinc=%d fbhold=%d" % (self.fbb.mean_f(), self.fbb.n_down, self.fbb.n_up,
                                                                self.fbb.n_hold)
        return s

    def fbf_round(self, g, B):
        """[(kind, profiled s), ...] of a whole round of a stepwise drafter at bucket B (steps 0 .. units-1)."""
        out = []
        for j in range(self.units):
            obj = g.get((B, j))
            if obj is None:
                continue
            n = len(getattr(obj, "parts", (obj,)))
            names = getattr(obj, "names", None)
            wl = self.fbf_w.get((B, j)) or (self.fbf_w.get((B, 1)) if j >= 2 else None)
            if wl is not None and len(wl) != n:
                wl = None
            out += [((names[k] if names is not None and k < len(names) else None),
                     (wl[k] if wl is not None else FB_W_DEFAULT)) for k in range(n)]
        return out

    def fbf_piece(self, names, wl, i):
        """(kind, profiled seconds) of piece i of the current unit, for FracRelease."""
        kind = names[i] if names is not None and i < len(names) else None
        if wl is not None and i < len(wl):
            return kind, wl[i]
        self.fbf.n_default += 1
        return kind, FB_W_DEFAULT

    def bucket(self, b):
        return next(x for x in self.buckets if x >= b)

    @property
    def fb(self):
        return self.fbs[self.lvl] if self.fbs else None

    @property
    def f_fb(self):
        return self.f_fbs[self.lvl]

    @f_fb.setter
    def f_fb(self, v):
        self.f_fbs[self.lvl] = v

    def pick_level(self, choose=False):
        """Choose the fallback partition from the host's published load (KIT_GATE_FB_MAP=<signal>:<thr>=<SMs>,...:
        the first entry whose threshold the signal reaches). The lighter the host, the more SMs we keep."""
        if self.gate is None or not self.fbs:
            return
        now = time.perf_counter()
        dt, b = now - self.t_busy, 1.0 if self.gate.busy() else 0.0
        self.busy_slow += (1.0 - math.exp(-dt / self.busy_tau)) * (b - self.busy_slow)
        self.busy_fast += (1.0 - math.exp(-dt / self.busy_tauf)) * (b - self.busy_fast)
        self.t_busy = now
        # busymax: reacts within ~0.1 s when the host gets busier (start of a burst), relaxes over ~0.5 s
        sig = self.gate.load() + (self.busy_slow, max(self.busy_slow, self.busy_fast))
        for i in range(6):
            self.sig_sum[i] += sig[i]
        self.sig_n += 1
        fz = self.gate.force() if choose else 0
        if fz:                              # externally forced operating point (profiling the host table)
            self.forced = fz
            if fz >= 1:
                self.lvl = min(len(self.fbs) - 1, fz - 1)
        elif choose:
            self.forced = 0
        if self.table and choose and not fz and now >= self.t_ctrl:
            # TABLE-DRIVEN control: the front end's request rate -> the measured table of this
            # host (hosttable.py, not published) -> jump straight to the best operating point that leaves the safety margin.
            # Feedback is only insurance: a small correction of the table where it was wrong, a trip on anomalies.
            self.t_ctrl = now + 0.1
            cnt = self.ingress.count()
            if self.t_rate:
                inst = (cnt - self.cnt0) / max(1e-6, now - self.t_rate)
                self.rate += (1.0 - math.exp(-(now - self.t_rate) / 0.3)) * (inst - self.rate)
            self.cnt0, self.t_rate = cnt, now
            level, K, pr = self.table.best(self.rate, self.slo_ms, self.tmargin)
            slack, p99 = self.ingress.slack()
            if p99 > 0 and slack < 0 and pr and now >= self.next_fix:
                self.table.correct(self.rate, level, p99, pr["host_p99"])
                self.next_fix, self.n_fix = now + 0.5, self.n_fix + 1
                level, K, pr = self.table.best(self.rate, self.slo_ms, self.tmargin)
            if p99 > 0 and slack < -0.25 and now >= self.off_until:        # far over: something the table does not know
                self.off_until, self.n_trip = now + 5.0, self.n_trip + 1
            self.tlevel = level
            if level >= 1:
                self.lvl = min(len(self.fbs) - 1, level - 1)
            if self.m.stepwise:
                self.units = min(self.m.units, K)
            self.slack_sum, self.slack_n = self.slack_sum + slack, self.slack_n + 1
        if self.ctrl and choose and not fz and now >= self.t_ctrl:
            # CONTROL LOOP on the host's latency slack (Heracles ISCA'15; trip-wire + cool-down as in SmartHarvest
            # EuroSys'21): slack = 1 - host p99 / the latency the host defends. Negative: give everything back and
            # stay off for a cool-down. Small: shrink our partition. Comfortable: grow it, one level per second.
            self.t_ctrl = now + 0.25
            slack, p99 = (self.ingress or self.gate).slack()      # the front end's view if there is one
            lo, hi, cool = self.ctrl
            if p99 > 0 and slack < 0:
                # over the defended latency: first fall to the smallest partition; only if the host is STILL over it
                # one second later give everything back for the cool-down (two-step trip-wire)
                if self.lvl > 0:
                    self.lvl, self.neg_since = 0, now
                elif now - self.neg_since >= 1.0 and now >= self.off_until:
                    self.off_until, self.n_trip = now + cool, self.n_trip + 1
            elif slack < lo:
                self.lvl = max(0, self.lvl - 1)
            elif slack >= hi and now >= self.next_up and now >= self.off_until:
                self.lvl, self.next_up = min(len(self.fbs) - 1, self.lvl + 1), now + 1.0
            self.slack_sum, self.slack_n = self.slack_sum + slack, self.slack_n + 1
        if self.fb_map and choose:      # only when a new batch starts: within a round the partition (and with it
            which, table = self.fb_map  # the time prediction the round was admitted with) stays the same
            x = sig[which]
            self.lvl = next((lv for thr, lv in table if x >= thr), table[-1][1])
            # A host that has just been saturated may be bursty: the next burst would find us on a large partition
            # for the first few hundred ms, and that alone costs the host ~3 % of p99. So after a saturated
            # episode stay on the smallest partition for a while (KIT_GATE_FB_HOLD=<busy share>:<seconds>).
            if self.fb_hold[1] > 0:
                if self.busy_fast >= self.fb_hold[0]:
                    self.hold_until = now + self.fb_hold[1]
                if now < self.hold_until:
                    self.lvl = 0
        if now - self.t_info > 10.0:
            n = max(1, self.sig_n)
            print("INFO fb levels (SMs %s) units %s | host duty %.3f batch %.2f viol %.4f queue %.2f busy %.3f busymax %.3f | "
                  "f %.2f f_fb %s" % (self.fb_sms, self.lvl_units, *[x / n for x in self.sig_sum], self.f,
                                      ["%.2f" % x for x in self.f_fbs])
                  + (" | slack %.3f level %d trips %d" % (self.slack_sum / max(1, self.slack_n), self.lvl, self.n_trip)
                     if (self.ctrl or self.table) else "")
                  + (" | table: rate %.0f/s -> level %d K %d, corrections %d %s" % (
                      self.rate, self.tlevel, self.units, self.n_fix, {k: round(v, 2) for k, v in self.table.bias.items()})
                     if self.table else ""), flush=True)
            self.slack_sum, self.slack_n = 0.0, 0
            self.t_info, self.sig_sum, self.sig_n = now, [0.0] * 6, 0
            self.lvl_units = [0] * len(self.lvl_units)

    # --- time model -------------------------------------------------------------------------------------------
    def in_fb(self):
        """Will the next unit run on a fallback partition (host saturated, or busy for longer than our patience)?"""
        return self.fb is not None and (self.fbf is None or self.fbf.f > 0.0) and (self.busy_ewma > self.sat or (
            self.busy_since is not None and self.gate.busy()
            and time.perf_counter() - self.busy_since >= self.patience))

    def cur_f(self):
        """Interference factor for the partition the next unit will run on."""
        return (self.f_fb if self.in_fb() else self.f) * (self.s_wait if self.plan_wait else 1.0)

    def next_f(self):
        """Factor for a batch that has NOT started yet: with several fallback partitions the next batch may have
        to run on a smaller one than the current batch, so plan for the smallest while the host is busy."""
        if self.in_fb() and len(self.fbs) > 1:
            return max(self.f_fb, self.f_fbs[0])
        return self.cur_f()

    def t_first(self, B, k, later=False):
        """Predicted time until a batch of bucket B has k tokens (k >= 1). later: for the batch after this one."""
        f = self.next_f() if later else self.cur_f()
        if self.m.stepwise:
            return (self.t0[B] + (k - 1) * self.t1[B]) * f * self.margin
        w = min((w for w in self.m.widths if w >= k), default=self.m.widths[0])
        return self.t0[(B, w)] * f * self.margin

    def t_next(self, B):
        return self.t1[B] * self.cur_f() * self.margin

    # --- batch formation: most rounds that can still get their minimum on time ---------------------------------
    def hold(self, pending, now):
        """--lazy: start as late as the deadline allows, so that one large batch replaces many small ones.

        A draft that arrives early is worth nothing extra, but a drafter that serves whatever is waiting runs
        ~150 tiny batches per second at 32 streams and keeps the GPU busy ~80 % of the time; one batch per verify
        period does the same work in ~10 % (batching is nearly free). Measured: a GPU-bound host is slowed MORE by
        many small drafter batches than by few large ones. Hold while the oldest waiting round can still afford a
        FULL round at twice the current batch size (the batch keeps growing while we wait), plus a guard."""
        n = len(pending)
        if n >= self.buckets[-1]:
            return False
        B = self.bucket(min(self.buckets[-1], max(2 * n, 8)))
        t_full = self.t_first(B, self.units if self.m.stepwise else self.m.widths[0])
        return now + t_full + self.args.lazy_guard_ms / 1e3 < pending[0][3]

    def select(self, pending, now):
        if self.args.lazy and self.hold(pending, now):
            return [], pending, []
        need = self.units if self.args.degrade == "none" and self.m.stepwise else self.kmin
        if self.args.degrade == "none" and not self.m.stepwise:
            need = self.m.widths[0]
        n, best, i = len(pending), (0, 0, 0), 0
        for B in self.buckets:
            fin = now + self.t_first(B, need)
            while i < n and pending[i][3] < fin:
                i += 1
            served = min(B, n - i)
            if served > best[0]:
                best = (served, B, i)
            if n - i <= B:
                break
        served, B, i = best
        if served == 0:
            return [], [], pending
        if i > 0:
            Bh = self.bucket(min(i, self.buckets[-1]))
            th = self.t_first(Bh, need)
            if i <= self.buckets[-1] and now + th <= pending[0][3] and \
                    now + th + self.t_first(self.bucket(served), need) <= pending[i][3]:
                return pending[:i], pending[i:], []
        return pending[i:i + served], pending[i + served:], pending[:i]

    def launch(self, B, j, width=None):
        g = self.graphs[self.rung()] if self.rung else self.graphs
        key = (B, j) if self.m.stepwise else (B, width)
        obj = g[key]
        col = min(j, self.m.out.shape[1] - 1)
        parts = getattr(obj, "parts", (obj,))
        self.pick_level()
        fbobj = self.fb[key] if self.fb is not None else None
        fb = getattr(fbobj, "parts", (fbobj,)) if fbobj is not None else None
        if time.time() - self.st_t >= 1.0:            # cumulative counters once a second (ablate_report.py)
            self.st_t = time.time()
            print("STAT %.3f run=%.4f both=%.4f fb=%.4f fbboth=%.4f wait=%.4f" % (
                self.st_t, self.st["run"], self.st["both"], self.st["fb"], self.st["fbboth"], self.gate_wait)
                  + (self.fbf_stat() if self.fbf is not None else "")
                  # KIT_GATE_GRACE_US / KIT_GATE_PRE: time held by the grace / a pre-raise alone (gate.Gate.ext_stat)
                  + (self.gate.ext_stat() if self.gate is not None and self.gate._ext else "")
                  + (self.tier_stat() if self.tiers else ""), flush=True)      # --tiers only
            if self.gate is not None and self.gate._ext:
                self.gx_n = getattr(self, "gx_n", 0) + 1
                if self.gx_n in (5, 60):              # once the host is up, and once more a minute in
                    s, warn = self.gate.ext_info()
                    print("INFO gate ext: " + s, flush=True)
                    for w in warn:
                        print("WARN gate ext: " + w, flush=True)
        if self.fbb is not None:                      # KIT_GATE_FB_BUDGET: f follows the host's recent p99
            nf = self.fbb.update(time.perf_counter(), tuple(self.gate.slack()))
            if nf is not None:
                self.fbf.set_f(nf)
                print("INFO fbbudget: host p99 %.3f ms = %.3f x solo (budget %.3f) -> f %.3f (down %d, up %d, hold %d)" % (
                    self.fbb.last_pub[1], self.fbb.r, self.fbb.ratio, nf, self.fbb.n_down, self.fbb.n_up,
                    self.fbb.n_hold), flush=True)
        if self.fbf is not None and time.perf_counter() - self.fbf_t > 10.0:
            self.fbf_t = time.perf_counter()
            print("INFO fbfrac: f %.3f, released %.3f of %.1f ms eligible; by class (attn, mlp, vocab, other) eligible ms %s "
                  "released share %s; %d decisions, %d without a profiled duration%s" % (
                      self.fbf.f, self.fbf.share(), 1e3 * sum(self.fbf.elig), ["%.1f" % (1e3 * x) for x in self.fbf.elig],
                      ["%.2f" % (r / e if e > 0 else 0.0) for r, e in zip(self.fbf.rel, self.fbf.elig)],
                      self.fbf.n_dec, self.fbf.n_default,
                      ", unknown kinds %s" % sorted(map(str, self.fbf.unknown)) if self.fbf.unknown else ""), flush=True)
        if fb is not None and len(fb) != len(parts):
            fb = None
        if fb is not None and (((self.ctrl or self.table) and time.perf_counter() < self.off_until) or self.forced == -1
                               or (self.table and not self.forced and self.tlevel == -1)):
            fb = None                    # tripped / forced off / the table says "wait only": no fallback partition
        if fb is not None and self.fbf is not None and self.fbf.f <= 0.0:
            fb = None                    # KIT_GATE_FB_FRAC / _BUDGET at f = 0: exactly level 2 (partition kept, unused)
        fnames = fwl = None
        if self.fbf is not None and fb is not None:   # piece kinds and profiled durations of this unit
            fnames = getattr(obj, "names", None)
            fwl = self.fbf_w.get(key)
            if fwl is None and self.m.stepwise and key[1] >= 2:
                fwl = self.fbf_w.get((key[0], 1))
            if fwl is not None and len(fwl) != len(parts):
                fwl = None
            # marginal class planned over the whole round of this bucket (all steps / the block), see FracRelease
            if self.m.stepwise and key[1] >= 0:
                self.fbf.unit((key[0], "round", self.units), lambda: self.fbf_round(g, key[0]))
            else:
                self.fbf.unit(key, lambda: [((fnames[k] if fnames is not None and k < len(fnames) else None),
                                             (fwl[k] if fwl is not None else FB_W_DEFAULT)) for k in range(len(parts))])
        # ignore the host entirely (plain sharing on the whole GPU): forced, or the table's choice
        nogate = self.forced == -2 or bool(self.table and not self.forced and self.tlevel == -2 and time.perf_counter() >= self.off_until)
        fbp0 = self.fb_parts
        ptk = self.part_t.setdefault(key, [0.0005] * len(parts)) if self.notice_mode != "off" else None
        alt = getattr(obj, "alt", None) if (fb is None and self.gate is not None and not nogate) else None
        if alt and time.perf_counter() - self.hw_t > 1.0:      # the host's batching window (it may start after us)
            self.hw_t, self.host_window = time.perf_counter(), self.gate.window()
        i, nparts = 0, len(parts)
        pnames = getattr(obj, "names", None) if self.fb_deny else None
        tick = self.seg_sync == "tick" and self.rung is None
        if tick:
            tk = self.tick_t.get(key)
            if tk is None or len(tk[0]) != nparts:
                tk = self.tick_t[key] = [[0.0] * nparts, 0]
            tlearn, tsince = tk[1] < self.tick_learn, 0
        while i < nparts:
            part, nxt, est, cgrp = parts[i], i + 1, (ptk[i] if ptk is not None else 0.0), None
            if alt and i in alt:
                # ADAPTIVE PIECE SIZE: this group of fine pieces (the attention, or lm_head) also exists as one
                # graph. Use it when the host cannot start a batch before it ends: an announced batch starts at a
                # known time; with nothing announced a host that batches cannot start sooner than one batching
                # window from now; a host without a window gives no such guarantee (optionally: only right after
                # it went idle, KIT_GATE_AFTER_MS).
                end, cg, ct = alt[i]
                if not self.gate.busy():
                    nt = self.gate.notice()
                    now_m = time.monotonic()
                    if nt is not None:
                        lead = nt[0] - now_m
                    elif self.host_window > 0:
                        lead = self.host_window
                    elif self.after > 0 and now_m - self.gate.idle_since() < self.after:
                        lead = 1e9
                    else:
                        lead = 0.0
                    if ct[0] > 0 and ct[0] + self.notice_guard <= lead:
                        part, nxt, est, cgrp = cg, end, ct[0], ct
                        self.coarse_n += 1
                    elif ct[0] == 0.0:                    # not timed yet: time it once when the host is idle
                        part, nxt, est, cgrp = cg, end, 0.0, ct
                self.group_n += 1
            if ptk is not None and self.gate is not None and not nogate and not self.gate.busy():
                # ADVANCE NOTICE: the host has announced when its next batch starts. Do not start a piece that
                # would still be running then ("fit"), or no piece at all once a batch is announced ("block");
                # wait for the host to start (its busy flag), at most until shortly after the announced time.
                nt = self.gate.notice()
                if nt is not None:
                    now_m = time.monotonic()
                    if now_m < nt[0] + 0.002 and (self.notice_mode == "block" or now_m + est + self.notice_guard > nt[0]):
                        t = time.perf_counter()
                        while not self.gate.busy() and self.gate.notice() is not None and time.monotonic() < nt[0] + 0.002:
                            pass
                        self.gate_wait += time.perf_counter() - t
                        self.notice_n += 1
            if self.gate is not None and not nogate:
                busy = self.gate.busy()
                # how busy has the host been lately (share of our recent segment starts that found it busy)
                self.busy_ewma = 0.95 * self.busy_ewma + (0.05 if busy else 0.0)
                deny = pnames is not None and i < len(pnames) and pnames[i] in self.fb_deny
                if self.fbf is not None and fb is not None and not deny and self.busy_ewma > self.sat:
                    # KIT_GATE_FB_FRAC: an eligible piece (saturated host); not released = it is handled exactly like a
                    # denied piece below: wait while the flag is set (level 2), then run on the whole card
                    deny = not self.fbf.decide(*self.fbf_piece(fnames, fwl, i))
                if fb is not None and not deny and self.busy_ewma > self.sat:
                    # Saturated host (flag set most of the time, clear only for an instant between batches):
                    # waiting would starve us and jumping in at full width whenever the flag blinks would hit
                    # the host's next batch. Stay on the small fallback partition and do not wait.
                    part = fb[i]
                    self.fb_parts += 1
                elif busy:                                  # host has work: do not start another segment
                    t = time.perf_counter()
                    if self.busy_since is None:
                        self.busy_since = t
                    while self.gate.busy() and (fb is None or deny or time.perf_counter() - self.busy_since < self.patience):
                        pass
                    if self.fbf is not None and fb is not None and not deny and self.gate.busy() and \
                            not self.fbf.decide(*self.fbf_piece(fnames, fwl, i)):
                        deny = True              # KIT_GATE_FB_FRAC: eligible (busy past patience) but not released:
                        while self.gate.busy():  # wait for the flag as at level 2
                            pass
                    self.gate_wait += time.perf_counter() - t
                    if fb is not None and not deny and self.gate.busy():      # (fb is None while tripped: we only got here idle)
                        part = fb[i]
                        self.fb_parts += 1
                    else:
                        self.busy_since = None
                else:
                    self.busy_since = None
            onfb = fb is not None and i < len(fb) and part is fb[i]
            if onfb and self.fb_coarse and fbobj is not None and getattr(fbobj, "alt", None) and i in fbobj.alt:
                nxt, part = fbobj.alt[i][0], fbobj.alt[i][1]          # the whole group as one graph, on the partition
                if self.fbf is not None:                 # the rest of the group rides along: eligible and released
                    for i2 in range(i + 1, nxt):
                        self.fbf.note(*self.fbf_piece(fnames, fwl, i2))
            x0 = self.gate is not None and self.gate.executing()
            tp = time.perf_counter()
            part.replay()
            if tick and not onfb and cgrp is None:
                if not tlearn and tk[0][i] > 0.0 and nxt < nparts and tsince < self.tick_anchor:
                    t_end = tp + tk[0][i] - self.tick_lead     # timed: the piece is (about to be) finished by then
                    while time.perf_counter() < t_end:
                        pass
                    tsince += 1
                else:
                    self.sync_ev.record()
                    while not self.sync_ev.query():
                        pass
                    tsince = 0
                    if tlearn and not x0 and not (self.gate is not None and self.gate.executing()):
                        d = time.perf_counter() - tp
                        tk[0][i] = d if tk[0][i] == 0.0 else min(tk[0][i], d)
            elif self.seg_sync == "cpu" or (onfb and not self.fb_same_stream) or self.rung is not None or self.sync_ev is None and self.seg_sync != "sync":
                self.m.out[:1, col].cpu()                 # wait for this segment (sync)
            elif self.sync_ev is not None:
                self.sync_ev.record()
                while not self.sync_ev.query():
                    pass
            else:
                torch.cuda.synchronize()
            dd = time.perf_counter() - tp
            if self.fbk is not None and self.gate is not None:
                if tp - self.fbk_t >= (self.fbk[2] if len(self.fbk) > 2 else 2.0):
                    self.fbk_t = tp
                    slack, p99 = self.gate.slack()
                    if p99 > 0:
                        i0 = self.fbk_i
                        if slack < self.fbk[0]:
                            self.fbk_i = min(len(self.fbk_ladder) - 1, self.fbk_i + 1)
                        elif slack > self.fbk[1]:
                            self.fbk_i = max(0, self.fbk_i - 1)
                        if self.fbk_i != i0:
                            self.fbk_moves += 1
                            print("INFO feedback: host p99 %.3f ms, slack %.3f -> pause %.2f x piece (move %d)" % (
                                p99, slack, self.fbk_ladder[self.fbk_i], self.fbk_moves), flush=True)
                th = self.fbk_ladder[self.fbk_i]
                if th > 0.0:
                    te = time.perf_counter() + th * dd
                    while time.perf_counter() < te:
                        pass
                    self.gate_wait += th * dd
            ov = 0.5 * dd * (int(x0) + int(self.gate is not None and self.gate.executing()))
            self.st["run"] += dd
            self.st["both"] += ov
            if onfb:
                self.st["fb"] += dd
                self.st["fbboth"] += ov
            if cgrp is not None:                          # a coarse graph ran: remember its (smallest recent) duration
                d = time.perf_counter() - tp
                cgrp[0] = d if cgrp[0] == 0.0 else min(cgrp[0] * 1.02, max(d, 0.5 * cgrp[0]))
            elif ptk is not None:                         # how long this piece takes (for the notice test above)
                ptk[i] += 0.2 * ((time.perf_counter() - tp) - ptk[i])
            i = nxt
        if self.fb_parts > fbp0:
            self.lvl_units[self.lvl] += 1
        if tick and tlearn:
            tk[1] += 1

    # --- main loop --------------------------------------------------------------------------------------------
    def serve(self, port):
        sel = selectors.DefaultSelector()
        lsock = socket.socket()
        lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        lsock.bind(("127.0.0.1", port))
        lsock.listen(1024)
        sel.register(lsock, selectors.EVENT_READ)
        bufs, pending, out = {}, [], {}
        active, j, t_start, width, bsz = [], 0, 0.0, None, 0
        degrade = self.args.degrade
        print(f"READY port={port}", flush=True)

        syncq = []

        # --fair: when the card cannot serve everybody at full length, shorten EVERY round (one token less at a time)
        # instead of serving the batches that arrive first in full and leaving the later ones empty. The cap goes
        # down as soon as more than 1 % of the rounds of the last 0.25 s came back empty, and up again after 2 s
        # without a single empty round.
        fair = getattr(self.args, "fair", False) and self.m.stepwise
        kcap, fw, fair_t, clean = [self.m.units], [0, 0], [time.time()], [0]

        def reply(req, ok, tokens, svc_ms, b, extra=b""):
            sock, rid, t0 = req[0], req[1], req[2]
            fw[0] += 1
            fw[1] += 0 if ok else 1
            out[sock] = out.get(sock, b"") + b"%s %d %.3f %.3f %d %d%s\n" % (
                rid, ok, (t_start - t0) * 1e3 if ok or tokens else 0.0, svc_ms, b, tokens, extra)

        def flush():
            for sock, msg in out.items():
                try:
                    sock.sendall(msg)
                except OSError:
                    pass
            out.clear()

        while True:
            if STOP["now"]:                            # KIT_GRACEFUL: nothing is in flight here (every piece is waited for)
                flush()
                for sock in list(bufs) + [lsock]:
                    try:
                        sock.close()
                    except OSError:
                        pass
                return
            if FAULT["kind"]:
                inject_fault()
            for key, _ in sel.select(timeout=0 if (pending or active or syncq or self.args.spin) else (0.2 if GRACEFUL else None)):
                sock = key.fileobj
                if sock is lsock:
                    conn, _ = lsock.accept()
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    sel.register(conn, selectors.EVENT_READ)
                    bufs[conn] = b""
                    continue
                try:
                    data = sock.recv(65536)
                except OSError:
                    data = b""
                if not data:
                    sel.unregister(sock)
                    sock.close()
                    bufs.pop(sock, None)
                    pending = [p for p in pending if p[0] is not sock]
                    active = [p for p in active if p[0] is not sock]
                    continue
                now = time.time()
                *lines, bufs[sock] = (bufs[sock] + data).split(b"\n")
                for rid in lines:
                    f = rid.split()
                    if not f:
                        continue
                    if f[0] == b"PING":
                        out[sock] = out.get(sock, b"") + b"PONG\n"
                    else:
                        # "<id> [<absolute deadline> [<max units>]]": max units = 1 is a context-sync round (keep a
                        # standby copy of the stream warm on this card without drafting a full block)
                        mu = int(f[2]) if len(f) > 2 else 1 << 30
                        if mu == 0 and self.kv_sync:       # max units 0 = K/V-only context sync (--kv-sync)
                            syncq.append((sock, f[0], now))
                        else:
                            pending.append((sock, f[0], now, float(f[1]) if len(f) > 1 else now + 3600.0,
                                            max(1, min(mu, kcap[0]) if fair else mu)))
            now = time.time()
            if fair and now - fair_t[0] >= 0.25:
                if fw[0] and fw[1] > 0.01 * fw[0]:
                    kcap[0], clean[0] = max(1, kcap[0] - 1), 0
                elif fw[0]:
                    clean[0] = clean[0] + 1 if fw[1] == 0 else 0
                    if clean[0] >= 8 and kcap[0] < self.m.units:
                        kcap[0], clean[0] = kcap[0] + 1, 0
                self.stats["kcap"] = kcap[0]
                fw[0] = fw[1] = 0
                fair_t[0] = now
            # between batches: bring the standby contexts up to date, one sync batch at a time. Not urgent while
            # our own host is busy (nobody redirects rounds to a card whose host is busy): then they wait until the
            # host is idle again (at most --sync-defer-ms) and are caught up on the whole GPU.
            if syncq and not active and (self.gate is None or not self.gate.busy()
                                         or now - syncq[0][2] > self.args.sync_defer_ms / 1e3):
                n = min(len(syncq), self.buckets[-1])
                with torch.inference_mode():
                    self.launch(self.bucket(n), -1)
                self.stats["syncs"] = self.stats.get("syncs", 0) + n
                for sock, rid, _ in syncq[:n]:
                    out[sock] = out.get(sock, b"") + b"%s 1 0.000 0.000 %d 0\n" % (rid, n)
                del syncq[:n]
                now = time.time()
            if not active:
                if not pending:
                    flush()
                    continue
                self.pick_level(True)
                active, pending, dropped = self.select(pending, now)
                t_start = now
                for r in dropped:                           # cannot deliver kmin tokens in time: reject right away
                    reply(r, 0, 0, 0.0, 0)
                self.stats["rejected"] += len(dropped)
                flush()
                if not active:
                    continue
                j, bsz = 0, len(active)
                self.stats["batches"] += 1
                f_start, solo_sum, B0 = self.f, 0.0, self.bucket(bsz)
                if not self.m.stepwise:                    # DSpark: pick the widest block that still meets the
                    B = self.bucket(bsz)                    # earliest deadline of the batch
                    ws = self.m.widths if degrade != "none" else self.m.widths[:1]
                    width = next((w for w in ws if now + self.t0[(B, w)] * self.f * (self.s_wait if self.plan_wait else 1.0) * self.margin <= active[0][3]), ws[-1])
            B = self.bucket(len(active))
            tu, gw, fbp = time.perf_counter(), self.gate_wait, self.fb_parts
            with torch.inference_mode():
                self.launch(B, j, width)
            # compute time only: waiting at the gate is not "the GPU is slow" and must not inflate f (it did, and
            # after a 2 s host burst the server predicted every round to be hopeless and rejected everything)
            du_wall = time.perf_counter() - tu
            du = du_wall - (self.gate_wait - gw)
            if self.plan_wait and self.fb_parts == fbp:
                self.s_wait = 0.8 * self.s_wait + 0.2 * min(10.0, du_wall / max(du, 1e-6))
            self.stats["units"] += 1
            solo = (self.t0[B] if j == 0 else self.t1[B]) if self.m.stepwise else self.t0[(B, width)]
            if self.fb_parts - fbp >= 2:                   # (mostly) ran on the fallback partition
                self.f_fb = 0.7 * self.f_fb + 0.3 * du / solo
            elif self.fb_parts == fbp:
                self.f = 0.8 * self.f + 0.2 * du / solo
            solo_sum += solo
            j += 1
            now = time.time()
            svc_ms = (now - t_start) * 1e3
            tokens = j if self.m.stepwise else (width - 1 if self.m.kind == "dflash" else width)
            if not self.m.stepwise or j >= self.units:
                done, active = active, []
            elif degrade == "none":
                done = []
            else:
                tn = self.t_next(B)
                # back-pressure: somebody waiting would miss its minimum if we keep stepping
                cut = (degrade == "adaptive" and j >= self.kmin and pending
                       and pending[0][3] < now + tn + self.t_first(self.bucket(min(len(pending), self.buckets[-1])),
                                                                   self.kmin, later=True))
                if cut:
                    self.stats["cut_pressure"] += 1
                    done, active = active, []
                else:
                    done = [r for r in active if r[3] < now + tn]
                    if done:
                        active = [r for r in active if r[3] >= now + tn]
            if active and self.m.stepwise:                 # rounds that asked for fewer units are finished
                capped = [r for r in active if j >= r[4]]
                if capped:
                    done = list(done) + capped
                    active = [r for r in active if j < r[4]]
            cf = None
            if done and self.m.want_conf and tokens and self.m.stepwise:
                # one confidence per returned token and request (7th field of the reply: c1,c2,...)
                cf = self.m.tconf[:len(done), :tokens].cpu().tolist()
            for i, r in enumerate(done):
                reply(r, 1 if (tokens >= self.kmin and now <= r[3]) else 0, tokens, svc_ms, bsz,
                      (" " + ",".join("%.3f" % c for c in cf[i])).encode() if cf else b"")
            if done:
                flush()
            if self.plog and not active:
                self.plog.write(f"{B0} {j} {tokens} {solo_sum * 1e3:.4f} {f_start:.4f} {svc_ms:.4f} {bsz}\n")

    # --- --tiers K1: two-tier rounds (default off, serve() is untouched) ---------------------
    def tier_stat(self):
        """Fields appended to the STAT line with --tiers (key=number, cumulative): tier-1 / tier-2 units run; answer
        groups with fewer than / exactly / more than K1 tokens; requests with >= max(kmin, K1) tokens answered late;
        switches, snapshots, restores, their total wall time (s, incl. waiting for the copies and for the host flag),
        the part of it spent waiting for the host flag, MB copied; rows (requests) summed over units (trows / units =
        rows per unit); batches admitted and their rows (tadmrows / tadm = rows per admitted batch)."""
        s = self.tsch.st
        return (" tier1u=%d tier2u=%d tans_lt=%d tans_eq=%d tans_gt=%d tlate=%d tsw=%d tsnap=%d trest=%d tswt=%.4f "
                "tswg=%.4f tswmb=%.1f trows=%d tadm=%d tadmrows=%d" % (
                    s["t1u"], s["t2u"], s["alt"], s["aeq"], s["agt"], s["late"], s["sw"], s["snap"], s["rest"], self.tsw_t,
                    self.tsw_g, self.tsw_b / 2**20, s["rows"], s["adm"], s["admrows"]))

    def serve_tiers(self, port):
        """serve() for --tiers K1: several batches in flight, every one gets its first K1 units (earliest deadline
        first) before any gets more; the remaining time goes into more units (--tier-order bfs: breadth-first; edf:
        earliest deadline first, batch after batch); bursts of one-line requests are admitted whole; a request is answered when
        its batch cannot fit another unit before the request's deadline (tiers.TierSched). Units still run through
        launch() (gate, fine cut, timed submission exactly as in serve()); between units of different batches the
        round state is copied to / from per-batch shadow slots (SegDrafter.snapshot / restore). Same wire format."""
        import tiers
        K1, need = self.tiers, max(self.kmin, self.tiers)
        nslots = max(1, int(getattr(self.args, "tier_slots", 8) or 8))
        mb = self.m.tier_alloc(nslots) / 2**20
        print(f"INFO tiers: K1 {K1}, ok needs {need} tokens, units <= {self.units}, {nslots} shadow slots ({mb:.1f} MB); "
              f"--degrade {self.args.degrade} is replaced by the tier rules"
              + ("; --predlog is not written with --tiers" if self.plog else ""), flush=True)

        # Wall-time stretch: tier mode fills every batch up to its deadline, and a reply that is late loses ALL its
        # tokens, so predictions always include the time spent yielding to the host (s_wait, as with --plan-wait;
        # measured on the first GPU run: tier=2 alone answered 5482 requests late in 30 s, with plan=1 768). With
        # --plan-wait cur_f() already contains s_wait, so it is not applied twice.
        def stretch():
            return 1.0 if self.plan_wait else self.s_wait

        def t_unit(n, j):
            B = self.bucket(min(n, self.buckets[-1]))
            return (self.t_first(B, 1) if j == 0 else self.t_next(B)) * stretch()

        def t_first_w(B, k):
            return self.t_first(B, k) * stretch()
        order = getattr(self.args, "tier_order", "bfs") or "bfs"
        guard = float(getattr(self.args, "tier_guard_ms", 0.0) or 0.0) / 1e3
        quiet = float(getattr(self.args, "tier_quiet_ms", 0.0) or 0.0) / 1e3
        hold = float(getattr(self.args, "tier_hold_ms", 0.0) or 0.0) / 1e3
        print(f"INFO tiers: tier-2 order {order}, deadline guard {guard * 1e3:.2f} ms, burst coalescing: admit at "
              f"{self.buckets[-1]} rows, or {quiet * 1e3:.2f} ms without arrivals, or {hold * 1e3:.2f} ms after the oldest; "
              f"predictions include the wall-time stretch", flush=True)
        sch = self.tsch = tiers.TierSched(K1, self.units, need, t_unit, nslots, order=order, guard=guard)
        self.tsw_t = self.tsw_g = 0.0
        self.tsw_b = 0
        m = self.m
        sel = selectors.DefaultSelector()
        lsock = socket.socket()
        lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        lsock.bind(("127.0.0.1", port))
        lsock.listen(1024)
        sel.register(lsock, selectors.EVENT_READ)
        bufs, pending, out, syncq = {}, [], {}, []
        print(f"READY port={port}", flush=True)

        def reply(req, ok, tokens, svc_ms, b, t_start, extra=b""):
            sock, rid, t0 = req[0], req[1], req[2]
            out[sock] = out.get(sock, b"") + b"%s %d %.3f %.3f %d %d%s\n" % (
                rid, ok, (t_start - t0) * 1e3 if ok or tokens else 0.0, svc_ms, b, tokens, extra)

        def flush():
            for sock, msg in out.items():
                try:
                    sock.sendall(msg)
                except OSError:
                    pass
            out.clear()

        while True:
            if STOP["now"]:                            # KIT_GRACEFUL: nothing is in flight on the GPU between units
                flush()
                for sock in list(bufs) + [lsock]:
                    try:
                        sock.close()
                    except OSError:
                        pass
                return
            if FAULT["kind"]:
                inject_fault()
            for key, _ in sel.select(timeout=0 if (pending or sch.inflight or syncq or self.args.spin) else (0.2 if GRACEFUL else None)):
                sock = key.fileobj
                if sock is lsock:
                    conn, _ = lsock.accept()
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    sel.register(conn, selectors.EVENT_READ)
                    bufs[conn] = b""
                    continue
                try:
                    data = sock.recv(65536)
                except OSError:
                    data = b""
                if not data:
                    sel.unregister(sock)
                    sock.close()
                    bufs.pop(sock, None)
                    pending = [p for p in pending if p[0] is not sock]
                    sch.drop_sock(sock)
                    continue
                now = time.time()
                *lines, bufs[sock] = (bufs[sock] + data).split(b"\n")
                for rid in lines:
                    f = rid.split()
                    if not f:
                        continue
                    if f[0] == b"PING":
                        out[sock] = out.get(sock, b"") + b"PONG\n"
                    else:
                        mu = int(f[2]) if len(f) > 2 else 1 << 30
                        if mu == 0 and self.kv_sync:
                            syncq.append((sock, f[0], now))
                        else:
                            pending.append((sock, f[0], now, float(f[1]) if len(f) > 1 else now + 3600.0, max(1, mu)))
            now = time.time()
            # K/V-only context syncs: as in serve(), only while no batch is in flight (they overwrite the live state)
            if syncq and not sch.inflight and (self.gate is None or not self.gate.busy()
                                               or now - syncq[0][2] > self.args.sync_defer_ms / 1e3):
                n = min(len(syncq), self.buckets[-1])
                with torch.inference_mode():
                    self.launch(self.bucket(n), -1)
                sch.live = None
                self.stats["syncs"] = self.stats.get("syncs", 0) + n
                for sock, rid, _ in syncq[:n]:
                    out[sock] = out.get(sock, b"") + b"%s 1 0.000 0.000 %d 0\n" % (rid, n)
                del syncq[:n]
                now = time.time()
            # admission (between units): new batches must get `need` tokens after the tier-1 work still owed; a burst
            # of one-line requests is admitted as a whole (tiers.ready)
            if pending and sch.has_free() and tiers.ready(pending, now, self.buckets[-1], quiet, hold):
                self.pick_level(True)
                first = True                           # the rest after a full batch: again only once it is whole
                while pending and sch.has_free() and (first or tiers.ready(pending, now, self.buckets[-1], quiet, hold)):
                    first = False
                    act, pending, dropped = tiers.select(pending, now + sch.backlog() + guard, need, self.buckets,
                                                         t_first_w)
                    for r in dropped:                  # cannot get K1 tokens in time: reject right away
                        reply(r, 0, 0, 0.0, 0, now)
                    self.stats["rejected"] += len(dropped)
                    if not act:
                        break
                    sch.admit(act, now)
                    self.stats["batches"] += 1
                flush()
            if not sch.inflight:
                flush()
                continue
            ans, Y = sch.step(now)
            for X, rs, tokens, was_live in ans:
                cf = None
                if m.want_conf and tokens:
                    src = m.tconf if was_live else m.tier_sh[X.slot]["conf"]
                    cf = src[:len(rs), :tokens].cpu().tolist()
                svc_ms = (now - X.t_start) * 1e3
                for i, r in enumerate(rs):
                    reply(r, 1 if (tokens >= min(need, r[4]) and now <= r[3]) else 0, tokens, svc_ms, X.bsz, X.t_start,
                          (" " + ",".join("%.3f" % c for c in cf[i])).encode() if cf else b"")
            if ans:
                flush()
            if Y is None:
                continue
            snap, rest = sch.switch(Y)
            if snap is not None or rest:
                t = time.perf_counter()
                if self.gate is not None:              # the copies are tiny pieces of drafter work: not while the host has work
                    while self.gate.busy():
                        pass
                    self.tsw_g += time.perf_counter() - t
                    self.gate_wait += time.perf_counter() - t
                with torch.inference_mode():
                    if snap is not None:
                        snap.saved = self.bucket(len(snap.reqs))
                        self.tsw_b += m.snapshot(snap.slot, snap.saved, snap.j)
                    if rest:
                        self.tsw_b += m.restore(Y.slot, Y.saved, Y.j)
                    m.tier_ev.record()
                while not m.tier_ev.query():
                    pass
                dt = time.perf_counter() - t
                self.tsw_t += dt
                sch.sw = dt if sch.sw == 0.0 else 0.8 * sch.sw + 0.2 * dt     # predicted switch cost (tiers.TierSched)
            B, j = self.bucket(len(Y.reqs)), Y.j
            tu, gw, fbp = time.perf_counter(), self.gate_wait, self.fb_parts
            with torch.inference_mode():
                self.launch(B, j)
            du_wall = time.perf_counter() - tu         # as in serve(): f from compute time only, s_wait from the ratio
            du = du_wall - (self.gate_wait - gw)
            if self.fb_parts == fbp:                   # always in tier mode (see stretch() above)
                self.s_wait = 0.8 * self.s_wait + 0.2 * min(10.0, du_wall / max(du, 1e-6))
            self.stats["units"] += 1
            solo = self.t0[B] if j == 0 else self.t1[B]
            if self.fb_parts == fbp:
                self.f = 0.8 * self.f + 0.2 * du / solo
            sch.ran(Y)


def build(args, dev):
    m = SegDrafter(args.drafter, args, dev)
    base = BUCKETS if args.buckets == "coarse" else FINE_BUCKETS if args.buckets == "fine" else \
        sorted(int(x) for x in args.buckets.split(","))
    buckets = [x for x in base if x <= args.max_batch]
    if buckets[-1] != args.max_batch:
        buckets.append(args.max_batch)
    keys = [(B, j) for B in reversed(buckets) for j in range(m.units)] if m.stepwise else \
        [(B, w) for B in reversed(buckets) for w in m.widths]

    kv_sync = getattr(args, "kv_sync", False) and m.kind == "eagle3"
    if kv_sync:
        keys = keys + [(B, -1) for B in reversed(buckets)]      # (B, -1) = K/V-only context sync

    def do(key):
        B, x = key
        if x == -1:
            m.sync(B)
        elif m.fine:
            for piece in (m.plist0(B) if x == 0 and hasattr(m, "plist0") else []) + (m.plist(B) if m.stepwise else m.plist(B, x)):
                m.micro(B, x, *piece)
        elif m.stepwise:
            m.unit(B, x)
        else:
            m.unit(B, 0, x)

    import flex
    fl = flex.guest_ladder()
    smk = None                                       # KIT_GATE_FB_SMCTRL (see SmctrlRetreat); None = switch off
    fb_smk = int(os.environ.get("KIT_GATE_FB_SMCTRL", "0") or 0)
    if fb_smk:
        if os.environ.get("KIT_GATE_FALLBACK_SMS", "").strip() or int(os.environ.get("KIT_GATE_FALLBACK_REST", "0") or 0):
            sys.exit("ERROR KIT_GATE_FB_SMCTRL cannot be combined with KIT_GATE_FALLBACK_SMS / KIT_GATE_FALLBACK_REST "
                     "(one fall-back mechanism at a time)")
        if fl:
            sys.exit("ERROR KIT_GATE_FB_SMCTRL cannot be combined with the flex ladder (KIT_FLEX)")
        if not args.gate:
            sys.exit("ERROR KIT_GATE_FB_SMCTRL needs --gate (the fall-back is used only while the host's flag is set)")
        smk = SmctrlRetreat(fb_smk)

    def capture(stream, pool):
        gs = {}
        for key in keys:
            if key[1] == -1:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool, stream=stream):
                    m.sync(key[0])
                pool = g.pool()
                gs[key] = Parts([g]) if m.fine else g
                continue
            if m.fine:
                parts = []
                plist = (m.plist0(key[0]) if key[1] == 0 and hasattr(m, "plist0") else []) + (
                    m.plist(key[0]) if m.stepwise else m.plist(key[0], key[1]))
                for piece in plist:
                    if getattr(args, "eager", False):
                        parts.append(EagerPart(lambda k=key, pc=piece: m.micro(k[0], k[1], *pc)))
                        continue
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, pool=pool, stream=stream):
                        m.micro(key[0], key[1], *piece)
                    pool = g.pool()
                    parts.append(g)
                alt = None
                if getattr(args, "adapt", False) and m.kind == "eagle3" and (m.fine_ctx or m.fine_vocab) and not getattr(m, "fine_arows", 0):
                    alt = {}
                    names = [pc[0] for pc in plist]
                    for first, last, coarse in (("af" if "af" in names else "aq", "ao", 0), ("ln", "lf", 3)):
                        if first in names:
                            g = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(g, pool=pool, stream=stream):
                                m.micro(key[0], key[1], coarse, 0, key[0])
                            pool = g.pool()
                            alt[names.index(first)] = (names.index(last) + 1, g, [0.0])
                gs[key] = Parts(parts, alt)
                gs[key].names = [str(pc[0]) for pc in plist]      # piece kinds (KIT_GATE_FB_DENY)
                continue
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool, stream=stream):
                do(key)
            pool = g.pool()
            gs[key] = g
        return gs, pool

    with torch.inference_mode():
        for key in [k for k in keys if k[1] != -1][:m.units * 2] + keys[-m.units * 2:]:
            do(key)
        torch.cuda.synchronize()
        if fl:
            streams, sm_counts, rung = fl
            graphs, pool = [], None
            for st in streams:
                with torch.cuda.stream(st):
                    do(keys[-1])
                gs, pool = capture(st, pool)
                graphs.append(gs)
        else:
            cur = torch.cuda.current_stream()
            graphs, _ = capture(cur if cur.cuda_stream else None, None)
            rung = None
        torch.cuda.synchronize()
        if smk is not None:
            # BAKE the wide set: nothing has replayed these graphs yet (they were captured just above; the timing below
            # and everything later replays them), so this IS their first replay, and it happens with the global mask 0:
            # they stay on the whole card for ever. This call also registers libsmctrl's launch callback, so the solo
            # step times below already include its cost (seen: +5 % on a pure-ALU kernel, nothing on GEMMs).
            smk.n_wide = smk.bake(graphs, 0)
        # step-time tables (solo, on the widest partition)
        g0 = graphs[0] if fl else graphs
        t0, t1 = {}, {}

        def timed(key, n=5):
            ts = []
            for _ in range(n):
                t = time.perf_counter()
                g0[key].replay()
                m.out[:1, 0].cpu()
                ts.append(time.perf_counter() - t)
            return sorted(ts)[n // 2]
        prof = None
        if args.profile:                             # solo profile measured ahead of time (profile_drafter.py)
            import json
            prof = json.load(open(args.profile))["table"]
        for B in buckets:
            if m.stepwise:
                if prof and str(B) in prof:
                    t0[B], t1[B] = prof[str(B)]["first_ms"] / 1e3, prof[str(B)]["next_ms"] / 1e3
                else:
                    t0[B] = timed((B, 0))
                    t1[B] = timed((B, 1)) if m.units > 1 else t0[B]
            else:
                for w in m.widths:
                    t0[(B, w)] = prof[str(B)]["width_ms"][str(w)] / 1e3 if prof and str(B) in prof else timed((B, w))
                t1[B] = 0.0
    fb = None
    # KIT_GATE_FALLBACK_SMS=<n>[,<n>...]: one graph set per fallback partition size (ascending). With several
    # sizes, KIT_GATE_FB_MAP=<duty|batch|viol|queue|busy>:<thr>=<SMs>,... picks the size from the host's load
    # (duty / batch / viol / queue are published by the host, busy is measured here from the flag alone).
    fb_list = sorted(int(x) for x in os.environ.get("KIT_GATE_FALLBACK_SMS", "").replace("+", ",").split(",") if x.strip())
    fb_list = [x for x in fb_list if x > 0]
    # KIT_GATE_FALLBACK_REST=<M>: ONE fallback partition = the SMs that remain after the first M (the
    # host needs M and, with KIT_GREEN=first:M on its side, never uses the others)
    fb_rest = int(os.environ.get("KIT_GATE_FALLBACK_REST", "0") or 0)
    if fb_rest:
        fb_list = [fb_rest]
    fb_sms = fb_list[0] if fb_list else 0
    if args.gate and fb_list and not fl:
        fb, got_all, pool = [], [], None
        with torch.inference_mode():                         # extra graph sets on small green-context partitions
            for n_sm in fb_list:
                st, got = flex._green_stream("rest" if fb_rest else "first", n_sm)
                with torch.cuda.stream(st):
                    do(keys[-1])
                gs, pool = capture(st, pool)
                fb.append(gs)
                got_all.append(got)
            torch.cuda.synchronize()
        with torch.inference_mode():
            def tt(gs, key, n=5):
                ts = []
                for _ in range(n):
                    t = time.perf_counter(); gs[key].replay(); m.out[:1, 0].cpu(); ts.append(time.perf_counter() - t)
                return sorted(ts)[n // 2]
            Bk = min(buckets, key=lambda b: abs(b - 32))
            kk = (Bk, 0) if m.stepwise else (Bk, m.widths[0])          # block drafters: graphs are keyed by width
            base = tt(graphs, kk)
            args.fb_ratios = [tt(gs, kk) / base for gs in fb]
            args.fb_sms = got_all
        spec = os.environ.get("KIT_GATE_FB_MAP", "")
        args.fb_map = None
        if spec and len(fb) > 1:
            sig, rest = spec.split(":", 1)
            table = []
            for ent in rest.replace("+", ",").split(","):
                thr, sms = ent.split("=")
                table.append((float(thr), fb_list.index(int(sms))))
            args.fb_map = ({"duty": 0, "batch": 1, "viol": 2, "queue": 3, "busy": 4, "busymax": 5}[sig], sorted(table, reverse=True))
        print("INFO gate fallback partitions: %s SMs, a unit is %s x slower on them; map %s" % (
            got_all, ["%.2f" % x for x in args.fb_ratios], spec or "-"), flush=True)
    if smk is not None:
        # KIT_GATE_FB_SMCTRL: the narrow twins, captured on the drafter's own stream (capture time does not matter for the
        # mask), then baked: first replay of every narrow graph under the retreat mask, mask back to 0 at once.
        with torch.inference_mode():
            cur = torch.cuda.current_stream()
            nar, _ = capture(cur if cur.cuda_stream else None, None)
            torch.cuda.synchronize()
            n_eager = smk.wrap_eager(nar)
            n_nar = smk.bake(nar, smk.mask)

            def tt(gs, key, n=5):                    # as for the green-context partitions: the seed of f_fb
                ts = []
                for _ in range(n):
                    t = time.perf_counter(); gs[key].replay(); m.out[:1, 0].cpu(); ts.append(time.perf_counter() - t)
                return sorted(ts)[n // 2]

            def tev(p, n=5):                         # one piece, GPU time by CUDA events
                ts = []
                for _ in range(n):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    torch.cuda.synchronize()
                    e0.record(); p.replay(); e1.record()
                    torch.cuda.synchronize()
                    ts.append(e0.elapsed_time(e1))
                return sorted(ts)[n // 2]
            Bk = min(buckets, key=lambda b: abs(b - 32))
            kk = (Bk, 0) if m.stepwise else (Bk, m.widths[0])
            ratio = tt(nar, kk) / tt(graphs, kk)
            wo, no = graphs[kk], nar[kk]
            wp, nps = getattr(wo, "parts", (wo,)), getattr(no, "parts", (no,))
            names = list(getattr(wo, "names", None) or ["unit"] * len(wp))
            rows = [(names[i], tev(wp[i]), tev(nps[i])) for i in range(len(wp))]
        exp = smk.n_tpc / smk.n_on
        rs = sorted(n_ / w_ for _, w_, n_ in rows if w_ > 0) or [float("nan")]

        def pick(pref):                              # first piece of a preferred kind, else None
            for k in pref:
                for r in rows:
                    if r[0] == k:
                        return r
            return None
        comp = pick(("1", "dm", "mlp", "layers", "af", "lm")) or max(rows, key=lambda r: r[1])
        attn = pick(("as", "av", "ra", "0", "da", "attn"))
        desc = "; ".join("%s piece '%s' %.3f -> %.3f ms (x%.2f)" % (lab, r[0], r[1], r[2], r[2] / max(r[1], 1e-9))
                         for lab, r in (("compute", comp), ("attention", attn)) if r is not None)
        print(f"INFO smctrl bake: {smk.n_wide} wide graphs first-replayed with mask 0, {n_nar} narrow graphs with mask "
              f"0x{smk.mask:x}, {n_eager} eager pieces masked at launch | unit {kk} x{ratio:.2f} on {smk.n_on} of "
              f"{smk.n_tpc} TPCs (expected <= {exp:.2f}) | {desc} | all {len(rs)} pieces x{rs[0]:.2f}..x{rs[-1]:.2f} "
              f"(median x{rs[len(rs) // 2]:.2f})", flush=True)
        if exp >= 1.3 and ratio < 1.05 and rs[-1] < 1.1:
            print(f"WARN smctrl: the narrow pieces are NOT slower than the wide ones (unit x{ratio:.2f}, slowest piece "
                  f"x{rs[-1]:.2f}, expected up to x{exp:.2f}): THE MASK DID NOT TAKE, the fall-back runs on the whole "
                  f"card", flush=True)
        fb = [nar]
        fb_sms = 2 * smk.n_on
        args.fb_ratios, args.fb_sms, args.fb_map = [ratio], [fb_sms], None
        args.fb_same_stream = True
    if (os.environ.get("KIT_GATE_FB_FRAC", "") or os.environ.get("KIT_GATE_FB_BUDGET", "")) and fb is not None and not fl:
        # partial release (FracRelease): the profiled duration of every piece weighs its share (switch off: not run)
        tw = time.perf_counter()
        with torch.inference_mode():
            args.fb_piece_w = _piece_weights(graphs, keys, m.stepwise, m.out)
        print("INFO fbfrac: %d piece lists timed in %.1f s" % (len(args.fb_piece_w), time.perf_counter() - tw), flush=True)
    info = {"drafter": args.drafter, "units": m.units, "widths": m.widths if not m.stepwise else None,
            "degrade": args.degrade, "kmin": args.kmin, "accept": args.accept, "ctx": args.ctx, "buckets": buckets,
            "graphs": len(keys) * (len(graphs) if fl else 1), "flex_guest_sms": fl[1] if fl else None}
    info["gate_fallback_sms"] = fb_sms if fb is not None else None
    if smk is not None:
        info["gate_fallback_smctrl"] = f"0x{smk.mask:x}"
    return m, graphs, buckets, t0, t1, rung, info, fb


FAULT = {"kind": None}
# KIT_GRACEFUL=1 (run_colocate.sh sets it by default; unset = die on SIGTERM as before): on SIGTERM / SIGINT stop submitting,
# let the piece in flight finish, release graphs and memory, exit normally (the CUDA context is torn down by the
# driver's own exit path instead of by a kill in the middle of a launch). A second signal exits at once.
STOP = {"now": False}


def inject_fault():
    """Fault injection (tests): SIGUSR1 = run out of GPU memory (allocate until it fails, sit on it for 10 s, free),
    SIGUSR2 = a device-side CUDA error (out-of-range index). What matters is what the HOST sees."""
    kind, FAULT["kind"] = FAULT["kind"], None
    print(f"FAULT {kind} at {time.time():.3f}", flush=True)
    if kind == "oom":
        hog, n = [], 0
        try:
            while True:
                hog.append(torch.empty(1 << 30, dtype=torch.uint8, device="cuda"))
                n += 1
        except RuntimeError as e:
            print(f"FAULT oom: held {n} GiB, then {type(e).__name__}", flush=True)
        time.sleep(10.0)
        del hog
        torch.cuda.empty_cache()
        print("FAULT oom: released", flush=True)
    elif kind == "cudaerr":
        x = torch.zeros(4, device="cuda")
        print(x[torch.tensor([1 << 20], device="cuda")].sum().item(), flush=True)   # device-side assert


GRACEFUL = os.environ.get("KIT_GRACEFUL") == "1"


def tier_check(args):
    """--tiers: refuse the combinations serve_tiers() does not implement (before the expensive build)."""
    bad = []
    if args.tiers < 0:
        bad.append("K1 must be >= 1")
    if DRAFTERS[args.drafter]["kind"] not in ("eagle3", "standalone"):
        bad.append(f"drafter {args.drafter} is not stepwise (EAGLE-3 / standalone only; a block drafter has one unit)")
    if args.degrade == "none":
        bad.append("--degrade none (full round or nothing) contradicts dropping the late tokens")
    if args.lazy:
        bad.append("--lazy (holding batches back) is not implemented with --tiers")
    if args.fair:
        bad.append("--fair (the shared token cap) is not implemented with --tiers")
    if args.tier_slots < 1:
        bad.append("--tier-slots must be >= 1")
    if min(args.tier_guard_ms, args.tier_quiet_ms, args.tier_hold_ms) < 0:
        bad.append("--tier-guard-ms / --tier-quiet-ms / --tier-hold-ms must be >= 0")
    for v in ("KIT_GATE_FALLBACK_SMS", "KIT_GATE_FALLBACK_REST", "KIT_GATE_FB_SMCTRL", "KIT_GATE_FB_FRAC",
              "KIT_GATE_FB_BUDGET"):
        if os.environ.get(v, "").strip() not in ("", "0"):
            bad.append(f"{v} (fall-back partition / partial release: per-batch partition choice not implemented)")
    if bad:
        sys.exit("ERROR --tiers %d: %s" % (args.tiers, "; ".join(bad)))


def main():
    import signal
    if GRACEFUL:
        def _stop(sig, _frame):
            if STOP["now"]:
                raise SystemExit(1)
            STOP["now"] = True
            print(f"EXIT signal {sig} at {time.time():.3f}: stop submitting", flush=True)
        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGUSR1, lambda *_: FAULT.update(kind="oom"))
    signal.signal(signal.SIGUSR2, lambda *_: FAULT.update(kind="cudaerr"))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drafter", choices=sorted(DRAFTERS), required=True)
    ap.add_argument("--port", type=int, default=32000)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--accept", type=int, default=4)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--buckets", default="fine")
    ap.add_argument("--degrade", choices=["none", "trunc", "adaptive"], default="adaptive")
    ap.add_argument("--kmin", type=int, default=1, help="fewest tokens that still count as a delivered draft")
    ap.add_argument("--margin", type=float, default=1.15)
    ap.add_argument("--seg", choices=["step", "fine"], default="step",
                    help="fine: every EAGLE-3 step is four short graphs (attention / MLP up / MLP down / lm_head)")
    ap.add_argument("--fine-rows", type=int, default=0,
                    help="--seg fine: cut the attention and lm_head pieces of a step into row ranges of at most this "
                         "many streams (0 = off): bounds the longest uninterruptible piece of a large batch")
    ap.add_argument("--fine-ctx", type=int, default=0,
                    help="--seg fine, EAGLE-3: cut the attention of a step into this many context chunks (two passes: "
                         "scores, then values; exact). 0 = one piece")
    ap.add_argument("--fine-vocab", type=int, default=0,
                    help="--seg fine, EAGLE-3: cut lm_head into this many vocabulary chunks (running argmax). 0 = one piece")
    ap.add_argument("--fine-arows", type=int, default=0,
                    help="--seg fine, EAGLE-3: one-pass attention per row range of at most this many streams, with the "
                         "projections done once per step (0 = off; overrides --fine-ctx; not combined with --adapt). "
                         "DSpark / standalone: per layer, with --fine-mlp and --fine-vocab for the weight-bound parts")
    ap.add_argument("--eager", action="store_true",
                    help="--seg fine: run the pieces as plain PyTorch calls, not as CUDA graphs (for baselines that "
                         "intercept individual kernel launches). Default off")
    ap.add_argument("--plan-wait", action="store_true",
                    help="include the time spent yielding to the host in every time prediction (admission, how many "
                         "tokens a batch can afford, back-pressure): stretch = EWMA(unit wall time / unit compute time)")
    ap.add_argument("--fine-mlp", type=int, default=0,
                    help="--seg fine with --fine-arows, DSpark / standalone: MLP in this many chunks of its intermediate "
                         "dimension (0 / 1 = one piece per half)")
    ap.add_argument("--fine-align", action="store_true",
                    help="with --fine-ctx: context chunks end on multiples of 8 positions, the tail goes into the "
                         "projection / output pieces (avoids the slow odd-length values GEMM). Default off")
    ap.add_argument("--seg-sync", choices=["cpu", "sync", "event", "tick"], default="cpu",
                    help="how the server waits for a piece: cpu = read one element back (default, as before), "
                         "event = spin on a CUDA event, sync = torch.cuda.synchronize(), tick = timed submission "
                         "by profiled piece durations without waiting (Hummingbird's kernel-tick)")
    ap.add_argument("--adapt", action="store_true",
                    help="with --fine-ctx / --fine-vocab: also capture the unsplit attention and lm_head, and run them "
                         "instead of the fine pieces whenever the host cannot start a batch before they end "
                         "(announced start, or the host's batching window)")
    ap.add_argument("--fb-coarse", action="store_true",
                    help="with --adapt and a fallback partition: on the partition run the unsplit attention / lm_head")
    ap.add_argument("--check-fine", action="store_true",
                    help="compare the drafted tokens of the pieces selected by --fine-ctx / --fine-vocab / --fine-rows "
                         "with the plain four-piece step on the same state, print the agreement and exit")
    ap.add_argument("--fine-layers", type=int, default=0,
                    help="--seg fine, DSpark / standalone: backbone layers per piece (default 1 for DSpark, 4 for standalone)")
    ap.add_argument("--fine-sub", action="store_true",
                    help="--seg fine, DSpark: split every layer into its attention and MLP halves, each over row "
                         "ranges of --fine-rows streams")
    ap.add_argument("--attn-grouped", action="store_true",
                    help="DSpark / standalone: attention with several query tokens per stream in the grouped form (the "
                         "query heads of a KV head folded into the query length, plain SDPA instead of enable_gqa; same "
                         "math). Refused for other drafters. Default off")
    ap.add_argument("--fine-inj", action="store_true",
                    help="DSpark with --seg fine --fine-arows: cut the injection piece into the fc + block input and one "
                         "piece per layer (K / V of the accepted tokens); same math. Refused otherwise. Default off")
    ap.add_argument("--piece-profile", default="", help="time every piece of a round per batch size, write JSON here and exit")
    ap.add_argument("--fair", action="store_true",
                    help="under overload shorten every round by the same amount instead of leaving late batches empty")
    ap.add_argument("--conf", action="store_true",
                    help="stepwise drafters: compute and return the confidence (softmax probability) of every drafted token")
    ap.add_argument("--gate", action="store_true",
                    help="wait before each segment while the host's busy flag (KIT_GATE_KEY) is set")
    ap.add_argument("--gate-patience-ms", type=float, default=3.0,
                    help="with KIT_GATE_FALLBACK_SMS: after the host has been busy this long, run on the fallback partition")
    ap.add_argument("--gate-saturated", type=float, default=0.4,
                    help="share of recent segment starts that found the host busy above which the host counts as "
                         "saturated (drafter stays on the fallback partition)")
    ap.add_argument("--kmax", type=int, default=0,
                    help="stepwise drafters: never draft more than this many tokens per round (0 = the drafter's "
                         "full chain). With a weak head the later tokens are rarely accepted: a short "
                         "chain serves more streams")
    ap.add_argument("--kv-sync", action="store_true",
                    help="EAGLE-3: also capture a K/V-only context-sync graph per bucket; requests with max units 0 "
                         "use it (standby copy of a stream that another card is serving)")
    ap.add_argument("--sync-defer-ms", type=float, default=3000.0,
                    help="--kv-sync: while this card's host is busy, context syncs may wait this long")
    ap.add_argument("--lazy", action="store_true", help="start batches as late as the deadline allows (fewer, larger)")
    ap.add_argument("--lazy-guard-ms", type=float, default=3.0)
    ap.add_argument("--profile", default="", help="JSON from profile_drafter.py: use it instead of timing at startup")
    ap.add_argument("--predlog", default="", help="write predicted-vs-actual batch times here (pred_err.py)")
    ap.add_argument("--kv-streams", type=int, default=0)
    ap.add_argument("--lean-extend", action="store_true")
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--jacobi", type=int, default=-1)
    ap.add_argument("--refresh", type=int, default=-1)
    ap.add_argument("--policy", default="edf", help="ignored (always deadline-aware); accepted for CLI compatibility")
    ap.add_argument("--no-spin", dest="spin", action="store_false")
    ap.add_argument("--tiers", type=int, default=0,
                    help="two-tier rounds (stepwise drafters): every batch in flight gets its first K1 tokens (earliest "
                         "deadline first) before any gets more; leftover time goes breadth-first into more tokens, "
                         "what does not fit is dropped (not a miss); ok = >= max(kmin, K1) tokens on time. 0 = off")
    ap.add_argument("--tier-slots", type=int, default=8,
                    help="--tiers: most batches in flight at once (one shadow copy of the round state each)")
    ap.add_argument("--tier-order", choices=["bfs", "edf"], default="bfs",
                    help="--tiers: order of the tier-2 units: bfs = one unit per batch in turn, fewest tokens first; edf = "
                         "the earliest-deadline batch keeps going until it is answered (switches only on arrivals)")
    ap.add_argument("--tier-guard-ms", type=float, default=1.0,
                    help="--tiers: a request counts as due this long before its deadline (the reply must still reach "
                         "the client in time); ok is judged against the real deadline")
    ap.add_argument("--tier-quiet-ms", type=float, default=1.0,
                    help="--tiers: burst coalescing: admit pending requests once nothing arrived for this long (or "
                         "they fill the largest bucket, or --tier-hold-ms passed)")
    ap.add_argument("--tier-hold-ms", type=float, default=8.0,
                    help="--tiers: burst coalescing: longest extra admission delay after the oldest pending request")
    args = ap.parse_args()
    if args.tiers:
        tier_check(args)
    elif "--tier-order" in sys.argv or "--tier-guard-ms" in sys.argv or "--tier-quiet-ms" in sys.argv \
            or "--tier-hold-ms" in sys.argv or "--tier-slots" in sys.argv:
        sys.exit("ERROR --tier-* options need --tiers K1")
    torch.manual_seed(0)
    dev = torch.device("cuda")
    t = time.time()
    import gctx
    gctx.enter()
    draftsrv.memcap(dev)
    m, graphs, buckets, t0, t1, rung, info, fb = build(args, dev)
    info.update(kv_slots=m.kv_slots, kv_mb_per_stream=round(m.kv_bytes_per_stream / 2**20, 2),
                profile=args.profile or "measured at startup")
    if args.check_fine:
        with torch.inference_mode():
            B = buckets[-1]
            def run_round(fc, fv, fr):
                m.fine_ctx, m.fine_vocab, m.fine_rows = fc, fv, fr
                m.kc[0].copy_(kc0); m.vc[0].copy_(vc0)
                for j in range(m.units):
                    for piece in (m.plist0(B) if j == 0 else []) + m.plist(B):
                        m.micro(B, j, *piece)
                return m.out[:B, :m.units].clone(), m.s_h1[:B].float().clone()
            kc0, vc0 = m.kc[0].clone(), m.vc[0].clone()
            want = (m.fine_ctx, m.fine_vocab, m.fine_rows)
            ref_tok, ref_h = run_round(0, 0, 0)
            tok, hh = run_round(*want)
            for name, cfg in (("rows 32 only", (0, 0, 32)), ("vocab chunks only", (0, want[1] or 4, 0)), ("context: 1 chunk", (1, 0, 0)),
                              ("context: 8 chunks", (8, 0, 0))):
                if not hasattr(m, "s_qbd") or not hasattr(m, "s_hn"):
                    break
                t2, h2 = run_round(*cfg)
                print(f"  {name}: tokens equal {(t2 == ref_tok).float().mean().item():.4f}, hidden diff {((h2 - ref_h).abs().max() / ref_h.abs().max()).item():.2e}", flush=True)
                if name == "context: 1 chunk":
                    t1c, h1c = t2, h2
                if name == "context: 8 chunks":
                    print(f"  8 chunks vs 1 chunk: tokens equal {(t2 == t1c).float().mean().item():.4f}, hidden diff {((h2 - h1c).abs().max() / h1c.abs().max()).item():.2e}", flush=True)
            agree = (tok == ref_tok).float().mean().item()
            first = (tok[:, 0] == ref_tok[:, 0]).float().mean().item()
            rel = ((hh - ref_h).abs().max() / ref_h.abs().max()).item()
            print(f"CHECK batch {B} units {m.units}: tokens equal {agree:.4f} (first token {first:.4f}), "
                  f"last hidden max abs diff / max abs {rel:.2e}", flush=True)
        return
    if args.piece_profile:
        # how long is every uninterruptible piece of a round, alone on the card? (the two numbers
        # that describe a drafter configuration are its GPU time per batch and its longest piece)
        import json
        g0 = graphs[0] if isinstance(graphs, list) else graphs
        res = {}
        with torch.inference_mode():
            for key, obj in g0.items():
                if key[1] == -1:
                    continue
                ts = []
                for p in getattr(obj, "parts", (obj,)):
                    xs = []
                    for _ in range(15):
                        t_ = time.perf_counter()
                        p.replay()
                        m.out[:1, 0].cpu()
                        xs.append(time.perf_counter() - t_)
                    ts.append(sorted(xs)[len(xs) // 2] * 1e3)
                res.setdefault(key[0], {})[key[1]] = ts
        by = {}
        for B, d in sorted(res.items()):
            units = [d[j] for j in sorted(d)] if m.stepwise else [d[max(d)]]
            flat = [x for u in units for x in u]
            by[B] = dict(round_ms=round(sum(flat), 3), max_piece_ms=round(max(flat), 3), mean_piece_ms=round(sum(flat) / len(flat), 3),
                         n_pieces=len(flat), units=len(units) if m.stepwise else max(d), pieces_ms=[round(x, 3) for x in flat],
                         first_unit_ms=round(sum(units[0]), 3), by_width=None if m.stepwise else {w: round(sum(v), 3) for w, v in d.items()})
        json.dump(dict(drafter=args.drafter, seg=args.seg, fine_rows=args.fine_rows, fine_ctx=m.fine_ctx, fine_vocab=m.fine_vocab, fine_layers=m.fine_layers, fine_sub=m.fine_sub,
                       max_batch=args.max_batch, conf=args.conf, by_batch=by,
                       **({"fine_inj": True} if m.fine_inj else {})), open(args.piece_profile, "w"), indent=1)
        print("PIECES", {B: (v["round_ms"], v["max_piece_ms"], v["n_pieces"]) for B, v in by.items()}, flush=True)
        return
    show = [B for B in (1, 16, 64, 128, 256) if B in buckets]
    if m.stepwise:
        tab = {B: (round(t0[B] * 1e3, 2), round(t1[B] * 1e3, 2)) for B in show}
        full = {B: round((t0[B] + (m.units - 1) * t1[B]) * 1e3, 2) for B in show}
        print(f"INFO cfg={info} build_s={time.time() - t:.1f} unit_ms(first,next)={tab} full_round_ms={full} "
              f"mem_alloc_gb={torch.cuda.memory_allocated() / 2**30:.2f}", flush=True)
    else:
        tab = {B: {w: round(t0[(B, w)] * 1e3, 2) for w in m.widths} for B in show}
        print(f"INFO cfg={info} build_s={time.time() - t:.1f} block_ms_by_width={tab} "
              f"mem_alloc_gb={torch.cuda.memory_allocated() / 2**30:.2f}", flush=True)
    srv = SegServer(m, graphs, buckets, t0, t1, args, rung, fb)
    if args.tiers:
        if rung is not None or fb is not None:
            sys.exit("ERROR --tiers cannot be combined with the flex ladder or a fall-back partition")
        if args.tiers > srv.units:
            sys.exit(f"ERROR --tiers {args.tiers} > units per round {srv.units} (steps / --kmax)")
        srv.serve_tiers(args.port)
    else:
        srv.serve(args.port)
    if STOP["now"]:                                    # KIT_GRACEFUL: serve() returned with nothing in flight
        import gc
        torch.cuda.synchronize()
        for s in _SMCTRL:                              # KIT_GATE_FB_SMCTRL: whole card again (also done at exit)
            s.restore()
        del srv, graphs, fb, m
        gc.collect()
        torch.cuda.empty_cache()
        print(f"EXIT graceful at {time.time():.3f}: nothing in flight, graphs and memory released", flush=True)


if __name__ == "__main__":
    main()
