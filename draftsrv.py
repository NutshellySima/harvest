#!/usr/bin/env python3
"""Standalone drafter server: one draft round per request, dynamic batching, CUDA graphs.

  python draftsrv.py --drafter eagle3|dspark|qwen06b|eagle3-32b|eagle3-235b|dflash|dflash-32b|jetspecpp --port 32000

Same TCP protocol and batching loop as hostsvc.py (it reuses hostsvc.Server): a request is one draft
round for one stream; rounds waiting when the GPU worker frees up are batched (up to --max-batch).

What one round computes (shapes from the real configs, see DRAFTERS; weights are random bf16 because
latency does not depend on values, so nothing beyond config.json is needed):

  eagle3  (AngelSlim/Qwen3-8B_eagle3: 1 Llama layer, hidden 4096, attn input 2*4096, draft vocab 32000)
          fc(3 target layers' hidden -> 4096) over the --accept tokens of the last verify, then
          --steps chain steps (topk=1): step 1 processes the accepted tokens (extend), steps 2.. one
          token each; every step = midlayer + norm + lm_head(32000) + argmax.
  dspark  (deepseek-ai/dspark_qwen3_8b_block7: 5 Qwen3 layers, hidden 4096, block 7, markov rank 256)
          KV injection of the accepted tokens (fc over 5 target layers' hidden, then k/v of all 5 layers),
          one parallel backbone forward over the 7-token block, target lm_head (151936) on all 7
          positions, then the serial markov head: 7 steps of argmax(base + W2 W1[prev token]),
          plus the confidence head.
  qwen06b (Qwen/Qwen3-0.6B as a standalone drafter: 28 layers, hidden 1024, tied 151936 vocab)
          extend over the accepted tokens, then --steps decode steps (K = --steps draft tokens).

Context: every stream has --ctx tokens of drafter KV cache already present (EAGLE-3 / 0.6B: its own
layers; DSpark: the injected target-feature KV). A batch of b rounds uses KV slots [0, b): contents are
synthetic, memory traffic is the same as with a real paged cache of that length.

CUDA graphs (default on, like SGLang's draft runners): the whole round is captured per batch bucket and
a batch is padded up to the next bucket. --no-cuda-graph runs eagerly (needed by kernel-level
interposers that cannot see graph launches).
"""
import argparse
import math
import time

import torch
import torch.nn.functional as F

from hostsvc import Server

DRAFTERS = {
    "eagle3": dict(kind="eagle3", hidden=4096, heads=32, kv_heads=8, head_dim=128, inter=12288, layers=1, vocab=151936,
                   draft_vocab=32000, target_feats=3, qk_norm=False, steps=6),
    "dspark": dict(kind="dspark", hidden=4096, heads=32, kv_heads=8, head_dim=128, inter=12288, layers=5, vocab=151936,
                   block=7, markov_rank=256, target_feats=5, qk_norm=True),
    "qwen06b": dict(kind="standalone", hidden=1024, heads=16, kv_heads=8, head_dim=128, inter=3072, layers=28,
                    vocab=151936, qk_norm=True, steps=6),
    # --- drafters for larger targets / other families (shapes from their published configs) ---------------
    # EAGLE-3 heads for Qwen3-32B (AngelSlim/Qwen3-32B_eagle3: head_dim 80) and Qwen3-235B-A22B
    # (lmsys/SGLang-EAGLE3-Qwen3-235B-A22B-Instruct-2507-SpecForge-Meituan: MLP 24576). Same round as eagle3.
    "eagle3-32b": dict(kind="eagle3", hidden=5120, heads=64, kv_heads=8, head_dim=80, inter=25600, layers=1,
                       vocab=151936, draft_vocab=32000, target_feats=3, qk_norm=False, steps=6),
    "eagle3-235b": dict(kind="eagle3", hidden=4096, heads=64, kv_heads=4, head_dim=128, inter=24576, layers=1,
                        vocab=151936, draft_vocab=32000, target_feats=3, qk_norm=False, steps=6),
    # DFlash: purely parallel block drafter (z-lab/Qwen3-8B-DFlash-b16; AICP-Labs/qwen3-32b-dflash-en-zh)
    "dflash": dict(kind="dflash", hidden=4096, heads=32, kv_heads=8, head_dim=128, inter=12288, layers=5,
                   vocab=151936, block=16, target_feats=5, qk_norm=True),
    "dflash-32b": dict(kind="dflash", hidden=5120, heads=64, kv_heads=8, head_dim=128, inter=25600, layers=5,
                       vocab=151936, block=16, target_feats=5, qk_norm=True),
    # JetSpec++ for Qwen3-8B (JetSpec/jetspec-plus-plus-qwen3-8b): DFlash-shaped causal drafter + 12-block
    # hidden-to-hidden adapter + the target's last 2 layers as decoder. rows = outcomes pre-drafted per round,
    # J = Jacobi passes after J0, R = context refreshes (release default on A100: J1-R0, 4 rows).
    "jetspecpp": dict(kind="jetspecpp", hidden=4096, heads=32, kv_heads=8, head_dim=128, inter=12288, layers=5,
                      vocab=151936, block=16, target_feats=5, qk_norm=True, adapter_layers=12, decoder_layers=2,
                      rows=4, J=1, R=0),
}
BUCKETS = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256]
# A batch is padded up to the next bucket and pays that bucket's full time, so coarse steps (128 -> 192 -> 256)
# cost up to 50 % extra exactly where the drafter is near capacity. Fine buckets step by <= 12.5 % above 64.
FINE_BUCKETS = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 144, 160,
                176, 192, 208, 224, 240, 256, 288, 320, 352, 384, 416, 448, 480, 512]


def rms(x, w, eps=1e-6):
    return F.rms_norm(x, (x.shape[-1],), w, eps)


def rope(x, cos, sin):  # x [b, t, h, d]; cos/sin [t, 1, d]
    d = x.shape[-1] // 2
    return x * cos + torch.cat([-x[..., d:], x[..., :d]], dim=-1) * sin


def sdpa_grouped(q, k, v, out=None):
    """Grouped-query attention WITHOUT a mask, in the "grouped" form (draftsrv2.py --attn-grouped; nothing in this file
    calls it unless a Layer's attn_grouped is set). Same math as
        F.scaled_dot_product_attention(q.transpose(1, 2), k, v, enable_gqa=True)
    q [b, t, H, D] (token-major, as the projections produce it; any strides), k / v [b, KV, T, D] (passed through as
    they are, never copied). enable_gqa lets query head h use KV head h // G (G = H // KV, repeat_interleave order), so
    the G query heads of KV head k (h = k*G .. k*G+G-1) are folded into the query length of that head: [b, KV, G*t, D],
    one plain SDPA, unfolded again. Without a mask every query row is independent, so the order inside the folded length
    does not matter as long as the unfold mirrors the fold. Measured (A100, DSpark shapes): 0.12 ms
    instead of 0.39 ms per 16 streams. The fold copies q (small: b*t*H*D elements) unless t == 1.
    out: optional [b, H, t, D] destination (may be a strided slice of a larger buffer); written in place and returned.
    Without out, returns [b, H, t, D] (a reshape that may copy, the size of q)."""
    b, t, H, D = q.shape
    KV = k.shape[1]
    G = H // KV
    qg = q.view(b, t, KV, G, D).permute(0, 2, 3, 1, 4).reshape(b, KV, G * t, D)
    o = F.scaled_dot_product_attention(qg, k, v).view(b, KV, G, t, D)       # splitting a dim: always a view
    if out is None:
        return o.reshape(b, H, t, D)
    out.view(b, KV, G, t, D).copy_(o)
    return out


class Layer(torch.nn.Module):
    """Pre-norm decoder layer with fused qkv and gate_up GEMMs (as in SGLang's Qwen3 / Llama layers)."""
    attn_grouped = False     # draftsrv2.py --attn-grouped sets it on DSpark / standalone layers: forward() uses sdpa_grouped

    def __init__(self, c, attn_in, dev, dt):
        super().__init__()
        H, KV, D, h, I = c["heads"], c["kv_heads"], c["head_dim"], c["hidden"], c["inter"]
        mk = lambda o, i: torch.nn.Parameter(torch.randn(o, i, device=dev, dtype=dt) * (1 / math.sqrt(i)))
        self.wqkv, self.wo = mk((H + 2 * KV) * D, attn_in), mk(h, H * D)
        self.wgu, self.wd = mk(2 * I, h), mk(h, I)
        self.n_in = torch.nn.Parameter(torch.ones(attn_in, device=dev, dtype=dt))
        self.n_post = torch.nn.Parameter(torch.ones(h, device=dev, dtype=dt))
        # q-norm and k-norm weights stacked per head so both are applied by one rms_norm + one mul
        self.qkn = (torch.nn.Parameter(torch.ones(H + KV, D, device=dev, dtype=dt)) if c["qk_norm"] else None)
        self.H, self.KV, self.D = H, KV, D

    def kv(self, xn, cos, sin):
        """k, v for already-normed tokens xn [b, t, attn_in] -> [b, t, KV, D] each (DSpark KV injection)."""
        b, t, _ = xn.shape
        H, KV, D = self.H, self.KV, self.D
        kv = F.linear(xn, self.wqkv[H * D:]).view(b, t, 2 * KV, D)
        k, v = kv[:, :, :KV], kv[:, :, KV:]
        if self.qkn is not None:
            k = F.rms_norm(k, (D,), None, 1e-6) * self.qkn[H:]
        return rope(k, cos, sin), v

    def forward_last(self, x_in, resid_last, kc, vc, pos, cos, sin, attn_only=False):
        """Same as forward(), but only the LAST of the t input tokens gets an output.

        In a one-layer drafter (EAGLE-3) the cache entry of a token depends only on that token's layer input, and
        after a verify only the last accepted token's output is used (to predict the next token). So the earlier
        accepted tokens need just their K/V projection: no query, no attention, no o_proj, no MLP. Exact, not an
        approximation. Returns [b, 1, hidden]."""
        b, t, _ = x_in.shape
        H, KV, D = self.H, self.KV, self.D
        xn = rms(x_in, self.n_in)
        last = F.linear(xn[:, -1:], self.wqkv).view(b, 1, H + 2 * KV, D)
        q, k, v = last[:, :, :H], last[:, :, H:H + KV], last[:, :, H + KV:]
        if t > 1:
            kv = F.linear(xn[:, :-1], self.wqkv[H * D:]).view(b, t - 1, 2 * KV, D)
            k, v = torch.cat([kv[:, :, :KV], k], 1), torch.cat([kv[:, :, KV:], v], 1)
        if self.qkn is not None:
            q = F.rms_norm(q, (D,), None, 1e-6) * self.qkn[:H]
            k = F.rms_norm(k, (D,), None, 1e-6) * self.qkn[H:]
        q, k = rope(q, cos[-1:], sin[-1:]), rope(k, cos, sin)
        kc[:b, pos:pos + t] = k
        vc[:b, pos:pos + t] = v
        o = F.scaled_dot_product_attention(q.transpose(1, 2), kc[:b, :pos + t].transpose(1, 2),
                                           vc[:b, :pos + t].transpose(1, 2), enable_gqa=True)
        h = resid_last + F.linear(o.transpose(1, 2).reshape(b, 1, -1), self.wo)
        return h if attn_only else self.mlp(h)

    def mlp(self, h):
        g, u = F.linear(rms(h, self.n_post), self.wgu).chunk(2, dim=-1)
        return h + F.linear(F.silu(g) * u, self.wd)

    def forward(self, x_in, resid, kc, vc, pos, cos, sin, attn_only=False):
        """x_in: [b, t, attn_in] layer input; resid: [b, t, hidden]. Writes t new KV at [pos, pos+t).
        KV cache layout [slots, len, KV, D]. attn_only: stop after the attention half (the caller runs mlp())."""
        b, t, _ = x_in.shape
        H, KV, D = self.H, self.KV, self.D
        qkv = F.linear(rms(x_in, self.n_in), self.wqkv).view(b, t, H + 2 * KV, D)
        qk, v = qkv[:, :, :H + KV], qkv[:, :, H + KV:]
        if self.qkn is not None:
            qk = F.rms_norm(qk, (D,), None, 1e-6) * self.qkn
        qk = rope(qk, cos, sin)
        kc[:b, pos:pos + t] = qk[:, :, H:]
        vc[:b, pos:pos + t] = v
        if self.attn_grouped and t > 1:                   # draftsrv2.py --attn-grouped (default off): same math
            o = sdpa_grouped(qk[:, :, :H], kc[:b, :pos + t].transpose(1, 2), vc[:b, :pos + t].transpose(1, 2))
        else:
            o = F.scaled_dot_product_attention(qk[:, :, :H].transpose(1, 2), kc[:b, :pos + t].transpose(1, 2),
                                               vc[:b, :pos + t].transpose(1, 2), enable_gqa=True)
        h = resid + F.linear(o.transpose(1, 2).reshape(b, t, -1), self.wo)
        if attn_only:
            return h
        g, u = F.linear(rms(h, self.n_post), self.wgu).chunk(2, dim=-1)
        return h + F.linear(F.silu(g) * u, self.wd)


class Drafter(torch.nn.Module):
    def __init__(self, name, args, dev, dt=torch.bfloat16):
        super().__init__()
        c = dict(DRAFTERS[name])
        self.name, self.c, self.dev, self.dt = name, c, dev, dt
        self.acc, self.ctx = args.accept, args.ctx
        self.lean = bool(getattr(args, "lean_extend", False))
        self.steps = args.steps or c.get("steps") or c.get("block")
        h, V = c["hidden"], c["vocab"]
        mk = lambda *s: torch.randn(*s, device=dev, dtype=dt) * 0.02
        self.embed = mk(V, h)                                  # target embedding (shared, needed by all three)
        kind = self.kind = c["kind"]
        attn_in = 2 * h if kind == "eagle3" else h
        self.layers = torch.nn.ModuleList([Layer(c, attn_in, dev, dt) for _ in range(c["layers"])])
        self.norm = torch.ones(h, device=dev, dtype=dt)
        self.adapter = self.decoder = ()
        if kind == "eagle3":
            self.fc = mk(h, c["target_feats"] * h)
            self.lm = mk(c["draft_vocab"], h)
        elif kind == "dspark":
            self.fc = mk(h, c["target_feats"] * h)
            self.lm = mk(V, h)                                 # target lm_head
            self.mw1, self.mw2 = mk(V, c["markov_rank"]), mk(V, c["markov_rank"])
            self.conf = mk(1, h + c["markov_rank"])
        elif kind in ("dflash", "jetspecpp"):
            self.fc = mk(h, c["target_feats"] * h)
            self.lm = mk(V, h)                                 # target lm_head
            if kind == "jetspecpp":
                self.rows = getattr(args, "rows", 0) or c["rows"]
                self.J = c["J"] if getattr(args, "jacobi", -1) < 0 else args.jacobi
                self.R = c["R"] if getattr(args, "refresh", -1) < 0 else args.refresh
                self.adapter = torch.nn.ModuleList([Layer(c, h, dev, dt) for _ in range(c["adapter_layers"])])
                self.decoder = torch.nn.ModuleList([Layer(c, h, dev, dt) for _ in range(c["decoder_layers"])])
        else:
            self.lm = self.embed                               # tied
        # KV cache: one per layer, [slots, ctx + new tokens, KV, D]
        blk = self.steps * (self.rows if kind == "jetspecpp" else 1)
        self.max_new = self.acc + blk + 8
        S = args.max_batch
        # KV is per stream: --kv-streams N keeps N streams' context resident (a batch still uses slots [0, b):
        # same memory traffic, real memory footprint). Default: only max_batch slots.
        self.kv_slots = max(S, getattr(args, "kv_streams", 0) or 0)
        shape = (self.kv_slots, self.ctx + self.max_new, c["kv_heads"], c["head_dim"])
        self.kv_bytes_per_stream = 2 * (len(self.layers) + len(self.adapter) + len(self.decoder)) * \
            (self.ctx + self.max_new) * c["kv_heads"] * c["head_dim"] * 2
        self.kc = [torch.zeros(shape, device=dev, dtype=dt) for _ in self.layers]
        self.vc = [torch.zeros(shape, device=dev, dtype=dt) for _ in self.layers]
        self.akc = [torch.zeros(shape, device=dev, dtype=dt) for _ in self.adapter]
        self.avc = [torch.zeros(shape, device=dev, dtype=dt) for _ in self.adapter]
        self.dkc = [torch.zeros(shape, device=dev, dtype=dt) for _ in self.decoder]
        self.dvc = [torch.zeros(shape, device=dev, dtype=dt) for _ in self.decoder]
        if kind in ("dflash", "jetspecpp"):                    # [bonus / anchor token, mask or noise tokens ...]
            self.block_ids = torch.randint(0, V, (S, blk), device=dev)
        D = c["head_dim"]
        inv = 1.0 / (1e6 ** (torch.arange(0, D, 2, device=dev).float() / D))
        ang = torch.outer(torch.arange(self.ctx + self.max_new, device=dev).float(), inv)
        ang = torch.cat([ang, ang], -1)
        self.cos, self.sin = ang.cos().to(dt)[:, None], ang.sin().to(dt)[:, None]   # [len, 1, D]
        # static inputs of a round: accepted token ids + the target's hidden features for them
        self.ids = torch.randint(0, V, (S, self.acc), device=dev)
        nf = c.get("target_feats", 0)
        # DFlash in SGLang projects all block positions of the verified block and keeps the accepted prefix
        self.inj = self.steps if kind == "dflash" else self.acc
        self.feats = mk(S, self.inj, nf * h) if nf else None
        self.out = torch.zeros(S, self.steps, dtype=torch.long, device=dev)

    def rope_at(self, pos, t):
        return self.cos[pos:pos + t], self.sin[pos:pos + t]

    def round(self, b):
        """One draft round for b streams; writes the draft tokens into self.out[:b]."""
        return {"eagle3": self._eagle3, "dspark": self._dspark, "dflash": self._dflash,
                "jetspecpp": self._jetspecpp, "standalone": self._standalone}[self.kind](b)

    def _dflash(self, b):
        pos, G, acc = self.ctx, self.steps, self.acc
        # 1) context KV: fc(5h -> h) + one norm over all G verified positions, keep the accepted prefix
        f = rms(F.linear(self.feats[:b], self.fc), self.norm)
        cos, sin = self.rope_at(pos, self.inj)
        for i, L in enumerate(self.layers):
            k, v = L.kv(f, cos, sin)
            self.kc[i][:b, pos:pos + acc] = k[:, :acc]
            self.vc[i][:b, pos:pos + acc] = v[:, :acc]
        pos += acc
        # 2) one parallel forward over [bonus token, MASK * (G-1)]
        x = self.embed[self.block_ids[:b, :G]]
        cos, sin = self.rope_at(pos, G)
        for i, L in enumerate(self.layers):
            x = L(x, x, self.kc[i], self.vc[i], pos, cos, sin)
        # 3) target lm_head on the G-1 draft positions
        self.out[:b, :G - 1] = F.linear(rms(x[:, 1:], self.norm), self.lm).argmax(-1)

    def _jetspecpp(self, b):
        """JetSpec++ round for b streams (the released engine is batch 1; batching here is our extension).
        Block-internal attention of the S rows is approximated by putting the S*G block tokens of a stream in
        one sequence (a few more keys than the real per-row causal mask; the 2048-token context dominates)."""
        pos, G, acc, S, h = self.ctx, self.steps, self.acc, self.rows, self.c["hidden"]
        # 0) intake: append the committed tokens to the drafter / adapter / decoder context
        feats = self.feats[:b]
        f = rms(F.linear(feats, self.fc), self.norm)
        tap = feats[..., :h]
        cos, sin = self.rope_at(pos, acc)
        for Ls, kcs, vcs, src in ((self.layers, self.kc, self.vc, f), (self.adapter, self.akc, self.avc, tap),
                                  (self.decoder, self.dkc, self.dvc, tap)):
            for i, L in enumerate(Ls):
                k, v = L.kv(src if Ls is self.layers else rms(src, L.n_in), cos, sin)
                kcs[i][:b, pos:pos + acc] = k
                vcs[i][:b, pos:pos + acc] = v
        pos += acc

        def predict(x, t):                         # adapter (tap states of the block) + decoder + lm_head
            cos, sin = self.rope_at(pos, t)
            for i, L in enumerate(self.adapter):
                x = L(x, x, self.akc[i], self.avc[i], pos, cos, sin)
            for i, L in enumerate(self.decoder):
                x = L(x, x, self.dkc[i], self.dvc[i], pos, cos, sin)
            return F.linear(rms(x, self.norm), self.lm)

        # 1) foresight on the block being verified: P(k, a), top-32 anchors per accepted length
        predict(self.embed[self.block_ids[:b, :G]], G).topk(32, dim=-1)
        # 2) J0 and the Jacobi passes over S rows x G positions; refreshes re-run adapter + decoder on the draft
        tok = self.block_ids[:b]
        cos, sin = self.rope_at(pos, S * G)
        for p in range(1 + max(self.J, self.R)):
            if 1 <= p <= self.R:
                tok = torch.where(predict(self.embed[tok], S * G).argmax(-1) == tok, tok, tok)
            if p <= self.J:
                x = self.embed[tok]
                for i, L in enumerate(self.layers):
                    x = L(x, x, self.kc[i], self.vc[i], pos, cos, sin)
                tok = F.linear(rms(x, self.norm), self.lm).argmax(-1)
        self.out[:b, :G] = tok[:, :G]

    def _eagle3(self, b):
        L, pos = self.layers[0], self.ctx
        hid = F.linear(self.feats[:b], self.fc)               # [b, acc, h]
        tok_in = self.ids[:b]
        for s in range(self.steps):
            e = self.embed[tok_in]
            t = e.shape[1]
            cos, sin = self.rope_at(pos, t)
            hcat = torch.cat([e, hid], dim=-1)
            if self.lean:                                      # --lean-extend: see Layer.forward_last
                h = L.forward_last(hcat, hid[:, -1:], self.kc[0], self.vc[0], pos, cos, sin)
            else:
                h = L(hcat, hid, self.kc[0], self.vc[0], pos, cos, sin)[:, -1:]
            logits = F.linear(rms(h, self.norm), self.lm)
            tok_in = logits.argmax(-1)                         # [b, 1] (d2t remap is an index add: skipped)
            self.out[:b, s] = tok_in[:, 0]
            hid, pos = h, pos + t

    def _dspark(self, b):
        c, pos, G = self.c, self.ctx, self.steps
        # 1) inject the accepted tokens' target features as context KV of every draft layer
        f = F.linear(self.feats[:b], self.fc)                  # [b, acc, h]
        cos, sin = self.rope_at(pos, self.acc)
        for i, L in enumerate(self.layers):
            k, v = L.kv(rms(f, L.n_in), cos, sin)
            self.kc[i][:b, pos:pos + self.acc] = k
            self.vc[i][:b, pos:pos + self.acc] = v
        pos += self.acc
        # 2) parallel backbone over the block: [last accepted token, mask * (G-1)]
        x = self.embed[self.ids[:b, -G:]] if self.acc >= G else self.embed[self.ids[:b, :1]].expand(b, G, -1)
        cos, sin = self.rope_at(pos, G)
        for i, L in enumerate(self.layers):
            x = L(x, x, self.kc[i], self.vc[i], pos, cos, sin)
        hn = rms(x, self.norm)
        base = F.linear(hn, self.lm)                           # [b, G, V]
        # 3) serial markov head
        prev = base[:, 0].argmax(-1)
        self.out[:b, 0] = prev
        lat = []
        for g in range(1, G):
            m = self.mw1[prev]                                 # [b, r]
            lat.append(m)
            prev = (base[:, g].float() + F.linear(m, self.mw2).float()).argmax(-1)
            self.out[:b, g] = prev
        # 4) confidence head over the block
        lat = torch.stack([lat[0]] + lat, 1)
        torch.sigmoid(F.linear(torch.cat([hn, lat], -1), self.conf))

    def _standalone(self, b):
        pos, tok = self.ctx, self.ids[:b]
        for s in range(self.steps):
            x = self.embed[tok]
            t = x.shape[1]
            cos, sin = self.rope_at(pos, t)
            for i, L in enumerate(self.layers):
                x = L(x, x, self.kc[i], self.vc[i], pos, cos, sin)
            tok = F.linear(rms(x[:, -1:], self.norm), self.lm).argmax(-1)
            self.out[:b, s] = tok[:, 0]
            pos += t


class DeadlineServer(Server):
    """Deadline-aware batching for draft rounds (requests carry an absolute deadline).

    FIFO-with-max-batch collapses once the backlog reaches a batch whose own run time exceeds the deadline
    (DSpark solo: 192 streams -> batches of 256 -> every round late), and after a transient overload the late
    backlog keeps every later round late too. Policy here, each time the GPU worker is free:
      * choose the batch that gets the most rounds done on time *now*: for every bucket B, the rounds whose
        deadline is later than now + T(B) can ride in it; take the B that serves the most (ties: smaller B).
        Rounds too old for that batch are dropped (answered as failed: the target has moved on, a late draft
        is worthless) -- unless they can be served first in a small batch of their own without making the rest
        late, in which case that small batch runs first.
      (An earlier version shrank the batch until the oldest round fit; near overload that degenerates into
       tiny batches and throughput collapses -- measured: EAGLE-3 solo capacity 192 instead of 512 streams.)
    T(B) = solo time of bucket B measured at startup x f x margin, f = EWMA of observed/solo run time
    (tracks whatever the co-located host is doing to us right now).
    """

    def __init__(self, run, max_batch, spin, buckets, solo_s, margin=1.15):
        super().__init__(run, max_batch, spin)
        self.buckets, self.solo, self.margin, self.f = buckets, solo_s, margin, 1.0

    def bucket(self, b):
        return next(x for x in self.buckets if x >= b)

    def select(self, pending):
        if pending[0][3] is None:
            return super().select(pending)
        now, k, n = time.time(), self.f * self.margin, len(pending)
        best, i = (0, 0, 0), 0                       # (rounds served on time, bucket, first index that fits)
        for B in self.buckets:                       # T(B) grows with B, so i only moves forward
            fin = now + self.solo[B] * k
            while i < n and pending[i][3] < fin:
                i += 1
            served = min(B, n - i)
            if served > best[0]:
                best = (served, B, i)
            if n - i <= B:
                break
        served, B, i = best
        if served == 0:                              # nothing can finish in time, even alone
            return [], [], pending
        if i > 0:                                    # heads too old for the big batch: can they go first?
            Bh = self.bucket(min(i, self.max_batch))
            th = self.solo[Bh] * k
            if i <= self.max_batch and now + th <= pending[0][3] and \
                    now + th + self.solo[self.bucket(served)] * k <= pending[i][3]:
                return pending[:i], pending[i:], []
        return pending[i:i + served], pending[i + served:], pending[:i]

    def after_batch(self, b, svc_s):
        self.f = 0.8 * self.f + 0.2 * svc_s / self.solo[self.bucket(b)]


def memcap(dev):
    """KIT_MEMCAP_GB=<x>: cap this process's torch allocations at x GB (allocation beyond it raises OOM).
    The CUDA context itself (~0.3-0.5 GB) is outside the cap."""
    import os
    cap = float(os.environ.get("KIT_MEMCAP_GB", "0") or 0)
    if cap:
        total = torch.cuda.get_device_properties(dev).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 2**30 / total))
        print(f"INFO memory cap {cap} GB", flush=True)


def build(args, dev):
    m = Drafter(args.drafter, args, dev)
    base = BUCKETS if args.buckets == "coarse" else FINE_BUCKETS if args.buckets == "fine" else \
        sorted(int(x) for x in args.buckets.split(","))
    buckets = [x for x in base if x <= args.max_batch]
    if buckets[-1] != args.max_batch:
        buckets.append(args.max_batch)
    import flex
    fl = flex.guest_ladder() if args.cuda_graph else None       # None unless KIT_FLEX=guest:... is set

    def capture(stream, pool):
        """Capture the round for every bucket on `stream` (None = torch's default capture stream)."""
        gs = {}
        for B in reversed(buckets):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool, stream=stream):
                m.round(B)
            pool = g.pool()
            gs[B] = g
        return gs, pool

    graphs, ladder = {}, None
    with torch.inference_mode():
        if args.cuda_graph:
            for B in buckets:
                for _ in range(2):
                    m.round(B)
            torch.cuda.synchronize()
            if fl:
                streams, sm_counts, rung = fl
                ladder, pool = [], None
                for st in streams:
                    with torch.cuda.stream(st):
                        m.round(buckets[0])                     # touch the stream once before capturing on it
                    gs, pool = capture(st, pool)
                    ladder.append(gs)
            else:
                cur = torch.cuda.current_stream()              # the green-context stream when KIT_GREEN is set
                cur = cur if cur.cuda_stream else None         # default stream cannot capture: let torch pick one
                graphs, _ = capture(cur, None)
            torch.cuda.synchronize()

    def run(b):
        if args.cuda_graph:
            B = next(x for x in buckets if x >= b)
            (ladder[rung()] if ladder else graphs)[B].replay()
        else:
            m.round(b)
        return m.out[:b].cpu()
    run.buckets = buckets
    info = {"drafter": args.drafter, "steps_or_block": m.steps, "accept": args.accept, "ctx": args.ctx,
            "cuda_graph": args.cuda_graph, "buckets": buckets, "kv_slots": m.kv_slots, "lean_extend": m.lean,
            "kv_mb_per_stream": round(m.kv_bytes_per_stream / 2**20, 2), "flex_guest_sms": fl[1] if fl else None,
            "params_m": round(sum(p.numel() for p in m.parameters()) / 1e6
                              + sum(t.numel() for k, t in vars(m).items()
                                    if isinstance(t, torch.Tensor) and k in ("embed", "fc", "lm", "mw1", "mw2")) / 1e6
                              - (m.embed.numel() / 1e6 if m.lm is m.embed else 0), 1)}
    return run, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drafter", choices=sorted(DRAFTERS), required=True)
    ap.add_argument("--port", type=int, default=32000)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=2048, help="drafter KV context length per stream")
    ap.add_argument("--accept", type=int, default=4, help="tokens accepted by the last verify (fed back in)")
    ap.add_argument("--steps", type=int, default=0, help="draft tokens per round (0 = drafter default)")
    ap.add_argument("--lean-extend", action="store_true",
                    help="eagle3: the accepted tokens before the last one only get their K/V projected (exact)")
    ap.add_argument("--kv-streams", type=int, default=0,
                    help="keep the KV context of this many streams resident (memory realism); 0 = max-batch slots")
    ap.add_argument("--rows", type=int, default=0, help="jetspecpp: outcomes pre-drafted per round (0 = 4)")
    ap.add_argument("--jacobi", type=int, default=-1, help="jetspecpp: Jacobi passes after J0 (-1 = default 1)")
    ap.add_argument("--refresh", type=int, default=-1, help="jetspecpp: context refreshes (-1 = default 0)")
    ap.add_argument("--buckets", default="coarse", help="coarse | fine | comma-separated batch sizes to capture")
    ap.add_argument("--policy", choices=["fifo", "edf"], default="fifo",
                    help="fifo: all waiting rounds, up to max-batch. edf: deadline-aware batching + drop expired rounds")
    ap.add_argument("--no-cuda-graph", dest="cuda_graph", action="store_false")
    ap.add_argument("--no-spin", dest="spin", action="store_false")
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    t0 = time.time()
    import gctx
    gctx.enter()                                    # KIT_GREEN=first:N|rest:N|count:N (no-op when unset)
    memcap(dev)
    run, info = build(args, dev)
    solo = {}
    with torch.inference_mode():
        for b in [1, 4, 16, 64, args.max_batch]:
            if b > args.max_batch or b in solo:
                continue
            for _ in range(5):
                run(b)
            ts = []
            for _ in range(30):
                t = time.perf_counter()
                run(b)
                ts.append((time.perf_counter() - t) * 1e3)
            solo[b] = round(sorted(ts)[len(ts) // 2], 3)
    print(f"INFO cfg={info} gpu={torch.cuda.get_device_name(0)} build_s={time.time() - t0:.1f} "
          f"mem_alloc_gb={torch.cuda.memory_allocated() / 2**30:.2f} "
          f"mem_reserved_gb={torch.cuda.memory_reserved() / 2**30:.2f} round_ms_p50={solo}", flush=True)
    if args.policy == "edf":
        tb = {}
        with torch.inference_mode():
            for B in run.buckets:
                ts = []
                for _ in range(5):
                    t = time.perf_counter()
                    run(B)
                    ts.append(time.perf_counter() - t)
                tb[B] = sorted(ts)[2]
        print("INFO edf bucket_ms=" + str({B: round(v * 1e3, 2) for B, v in tb.items()}), flush=True)
        DeadlineServer(run, args.max_batch, args.spin, run.buckets, tb).serve(args.port)
    else:
        Server(run, args.max_batch, args.spin).serve(args.port)


if __name__ == "__main__":
    main()
