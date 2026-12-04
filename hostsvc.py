#!/usr/bin/env python3
"""Non-LLM inference host: one resident server process with dynamic batching.

  python hostsvc.py --model resnet50|dlrm|bert --port 31000

Protocol (TCP, newline-delimited, many requests per connection):
  client -> "<id>\n"          server -> "<id> <ok 0|1> <queue_ms> <svc_ms> <batch>\n"
  client -> "PING\n"          server -> "PONG\n"         (readiness)
A request is one query. Queries that are waiting when the GPU worker becomes free are batched
together (up to --max-batch), like a Triton-style dynamic batcher with zero added delay.

Inputs are synthetic but shaped like the real thing and are copied host->device per batch from
pinned memory, so every request pays the H2D copy. Weights are random (latency does not depend
on values); nothing is downloaded.

  resnet50  torchvision ResNet-50, 1x3x224x224 per query, fp16 + channels_last.
  dlrm      DLRM-v2-shaped model (MLPerf): 13 dense, 26 multi-hot sparse features, dim 128,
            bottom MLP 512-256-128, dot interaction, top MLP 1024-1024-512-256-1.
            Row counts are the Criteo-1TB cardinalities capped at --dlrm-max-rows so the tables fit
            (default 8M rows/table -> ~22.6 GB fp32). One query = --dlrm-samples user-item pairs.
            Lookups are uniform random (worst case for memory locality).
  bert      BERT-large (24 layers, hidden 1024) QA head, sequence length 384 (MLPerf SQuAD), fp16.
"""
import argparse
import selectors
import socket
import sys
import time

import torch

CRITEO_ROWS = [40000000, 39060, 17295, 7424, 20265, 3, 7122, 1543, 63, 40000000, 3067956, 405282, 10,
               2209, 11938, 155, 4, 976, 14, 40000000, 40000000, 40000000, 590152, 12973, 108, 36]
CRITEO_HOTS = [3, 2, 1, 2, 6, 1, 1, 1, 1, 7, 3, 8, 1, 6, 9, 5, 1, 1, 1, 12, 100, 27, 10, 3, 1, 1]


def graphed(fwd, static_inputs, max_batch, warm=5):
    """Optimized serving path: one CUDA graph per batch size over static input buffers, so a batch costs one
    launch instead of hundreds of CPU-issued kernels (what TensorRT / a compiled engine gives a real service).
    fwd(*inputs) -> output tensor; static_inputs(b) -> tuple of device tensors of batch size b.
    Returns run_graph(b, fill) where fill(inputs) copies the request payload into the static buffers."""
    cur = torch.cuda.current_stream()
    cur = cur if cur.cuda_stream else None                 # green-context stream if KIT_GREEN is set
    ins, outs, graphs = {}, {}, {}
    with torch.inference_mode():
        for b in range(1, max_batch + 1):
            ins[b] = static_inputs(b)
            for _ in range(warm):                          # cudnn autotune etc. must happen before capture
                fwd(*ins[b])
        torch.cuda.synchronize()
        for b in range(1, max_batch + 1):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=cur):
                outs[b] = fwd(*ins[b])
            graphs[b] = g
        torch.cuda.synchronize()

    def run_graph(b, fill):
        fill(ins[b])
        graphs[b].replay()
        return outs[b].cpu()
    return run_graph


def build_resnet50(args, dev):
    import torchvision
    m = torchvision.models.resnet50(weights=None).eval().to(dev).to(memory_format=torch.channels_last)
    if args.fp16:
        m = m.half()
    if args.opt == "graph":
        dt = torch.half if args.fp16 else torch.float
        pin = torch.randn(args.max_batch, 3, 224, 224).to(dt).contiguous(memory_format=torch.channels_last).pin_memory()
        rg = graphed(lambda x: m(x).argmax(1),
                     lambda b: (torch.zeros(b, 3, 224, 224, device=dev, dtype=dt).contiguous(
                         memory_format=torch.channels_last),), args.max_batch)

        def run(b):
            return rg(b, lambda ins: ins[0].copy_(pin[:b], non_blocking=True))
        return run, {"input": "1x3x224x224 per query", "fp16": args.fp16, "opt": "cuda graph per batch size"}
    pin = torch.randn(args.max_batch, 3, 224, 224).pin_memory()

    def run(b):
        x = pin[:b].to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        if args.fp16:
            x = x.half()
        return m(x).argmax(1).cpu()
    return run, {"input": "1x3x224x224 per query", "fp16": args.fp16}


class DLRM(torch.nn.Module):
    def __init__(self, rows, dim, dev):
        super().__init__()
        nn = torch.nn
        self.emb = nn.ModuleList([nn.EmbeddingBag(r, dim, mode="sum", device=dev) for r in rows])

        def mlp(sizes, last_act):
            layers = []
            for i in range(len(sizes) - 1):
                layers.append(nn.Linear(sizes[i], sizes[i + 1], device=dev))
                if i < len(sizes) - 2 or last_act:
                    layers.append(nn.ReLU())
            return nn.Sequential(*layers)
        self.bot = mlp([13, 512, 256, dim], True)
        n = len(rows) + 1
        self.tri = torch.tril_indices(n, n, -1, device=dev)
        self.top = mlp([dim + n * (n - 1) // 2, 1024, 1024, 512, 256, 1], False)

    def forward(self, dense, idx):
        x = self.bot(dense)
        feats = torch.stack([x] + [e(i) for e, i in zip(self.emb, idx)], dim=1)   # [B, 27, dim]
        z = torch.bmm(feats, feats.transpose(1, 2))[:, self.tri[0], self.tri[1]]
        return torch.sigmoid(self.top(torch.cat([x, z], dim=1)))


def build_dlrm(args, dev):
    rows = [min(r, args.dlrm_max_rows) for r in CRITEO_ROWS]
    m = DLRM(rows, 128, dev).eval()
    S, pool = args.dlrm_samples, 64 + args.max_batch
    g = torch.Generator().manual_seed(0)
    dense = torch.randn(pool * S, 13, generator=g).pin_memory()
    idx = [torch.randint(0, r, (pool * S, h), generator=g).pin_memory() for r, h in zip(rows, CRITEO_HOTS)]
    state = {"o": 0}

    def run(b):
        o = state["o"] = (state["o"] + 7) % 64      # rotate through the pool of query payloads
        lo, hi = o * S, (o + b) * S
        d = dense[lo:hi].to(dev, non_blocking=True)
        ii = [t[lo:hi].to(dev, non_blocking=True) for t in idx]
        return m(d, ii).cpu()
    gb = sum(rows) * 128 * 4 / 2**30
    return run, {"rows_cap": args.dlrm_max_rows, "emb_gb": round(gb, 2), "samples_per_query": S,
                 "hots": "MLPerf dlrm-v2 multi-hot sizes", "lookup": "uniform"}


def build_bert(args, dev):
    from transformers import BertConfig, BertForQuestionAnswering
    cfg = BertConfig(vocab_size=30522, hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
                     intermediate_size=4096, max_position_embeddings=512)
    m = BertForQuestionAnswering(cfg).eval().to(dev)
    if args.fp16:
        m = m.half()
    L = args.bert_seq
    ids = torch.randint(1000, 30000, (args.max_batch, L)).pin_memory()
    mask = torch.ones(args.max_batch, L, dtype=torch.long).pin_memory()
    if args.opt == "graph":
        def fwd(i, a):
            out = m(input_ids=i, attention_mask=a)
            return torch.stack([out.start_logits.argmax(1), out.end_logits.argmax(1)])
        rg = graphed(fwd, lambda b: (torch.zeros(b, L, dtype=torch.long, device=dev),
                                     torch.ones(b, L, dtype=torch.long, device=dev)), args.max_batch)

        def run_g(b):
            def fill(ins):
                ins[0].copy_(ids[:b], non_blocking=True)
                ins[1].copy_(mask[:b], non_blocking=True)
            return rg(b, fill)
        return run_g, {"arch": "bert-large", "seq_len": L, "fp16": args.fp16, "opt": "cuda graph per batch size"}

    def run(b):
        out = m(input_ids=ids[:b].to(dev, non_blocking=True), attention_mask=mask[:b].to(dev, non_blocking=True))
        return torch.stack([out.start_logits.argmax(1), out.end_logits.argmax(1)]).cpu()
    return run, {"arch": "bert-large", "seq_len": L, "fp16": args.fp16}


def build_resnet50_train(args, dev):
    """THROUGHPUT host: ResNet-50 training, one request = one iteration (forward, loss, backward, SGD step) on a
    batch of --train-batch images with mixed precision, optionally followed by a data-loading stall
    (--loader-stall-ms: the GPU sits idle while the input pipeline catches up). No latency SLO; what counts is
    iterations per second. Synthetic images and labels (speed does not depend on them)."""
    import torchvision
    m = torchvision.models.resnet50(weights=None).train().to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)
    B = args.train_batch
    x = torch.randn(B, 3, 224, 224, device=dev).contiguous(memory_format=torch.channels_last)
    y = torch.randint(0, 1000, (B,), device=dev)
    stall = args.loader_stall_ms / 1e3

    def run(b):
        with torch.inference_mode(False), torch.enable_grad():
            for _ in range(b):
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=args.fp16):
                    loss = torch.nn.functional.cross_entropy(m(x), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                loss.item()                                   # wait for the iteration (sync)
                if stall:                                     # the input pipeline is CPU work: spin, do not sleep
                    t_end = time.perf_counter() + stall       # (a sleeping core drops into a deep C-state on these
                    while time.perf_counter() < t_end:        # machines and the next iteration then runs slower)
                        pass
    return run, {"kind": "training", "train_batch": B, "amp": args.fp16, "loader_stall_ms": args.loader_stall_ms}


def build_bert_batch(args, dev):
    """THROUGHPUT host: offline batch inference with BERT-large (an embedding / scoring job over a corpus): one
    request = one batch of --offline-batch sequences. No latency SLO; what counts is batches per second."""
    from transformers import BertConfig, BertModel
    cfg = BertConfig(vocab_size=30522, hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
                     intermediate_size=4096, max_position_embeddings=512)
    m = BertModel(cfg, add_pooling_layer=False).eval().to(dev)
    if args.fp16:
        m = m.half()
    B, L = args.offline_batch, args.bert_seq
    ids = torch.randint(1000, 30000, (B, L), device=dev)
    mask = torch.ones(B, L, dtype=torch.long, device=dev)

    def run(b):
        for _ in range(b):
            out = m(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
            out.float().mean().item()                         # wait for the batch (sync)
    return run, {"kind": "offline batch inference", "arch": "bert-large", "offline_batch": B, "seq_len": L, "fp16": args.fp16}


def build_llm(args, dev):
    """A small LLM SERVICE as host (Qwen3-0.6B shape, random weights; the drafter model code of draftsrv.py): one
    request = a prompt of --llm-ctx tokens already in the K/V cache + --llm-tokens generated tokens, one forward
    of all 28 layers per token. Requests that are waiting together are generated as one batch. This is the host
    whose GPU work comes in long stretches (16 tokens ~ 70 ms): the hard case for a drafter with a 50 ms deadline.
    The same model on this card could also act as a fallback drafter (measured separately as drafter `qwen06b`)."""
    import types
    import draftsrv
    ns = types.SimpleNamespace(max_batch=args.max_batch, accept=1, ctx=args.llm_ctx, steps=args.llm_tokens, kv_streams=0)
    m = draftsrv.Drafter("qwen06b", ns, dev)

    # one CUDA graph per batch size (a real LLM server is not CPU-bound; eager PyTorch would take ~180 ms per request
    # here, almost all of it Python dispatch)
    buckets = [x for x in (1, 2, 4, 8, 16, 32) if x <= args.max_batch] or [args.max_batch]
    graphs = {}
    with torch.inference_mode():
        m.round(buckets[-1])
        torch.cuda.synchronize()
        for B in buckets:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                m.round(B)
            graphs[B] = g
        torch.cuda.synchronize()

    def run(b):
        graphs[next(B for B in buckets if B >= b)].replay()
        m.out[:1, 0].cpu()                                    # wait for the batch (sync)
    return run, {"kind": "small LLM service", "arch": "qwen3-0.6b shape", "ctx": args.llm_ctx, "tokens": args.llm_tokens,
                 "cuda_graph": True}


# name: (builder, default max requests per server batch). The last two are THROUGHPUT hosts: drive them closed-loop
# (hostload.py --closed 2) so that they are always busy; their criterion is throughput, not latency (slo.py).
BUILDERS = {"resnet50": (build_resnet50, 16), "dlrm": (build_dlrm, 8), "bert": (build_bert, 8),
            "resnet50-train": (build_resnet50_train, 1), "bert-batch": (build_bert_batch, 1), "llm": (build_llm, 8)}


class Server:
    """Single-threaded select loop: read whatever requests have arrived, run them as one batch, reply.

    Deliberately no threads / asyncio in this process: with a Python worker thread next to an event-loop
    thread, GIL hand-offs added 5-10 ms to every batch (measured), which a real serving frontend
    (C++ in Triton / TorchServe) does not have. queue_ms is measured from the moment the request was
    read from the socket, so it slightly under-reports waiting; the client-side e2e is the ground truth.
    """

    def __init__(self, run, max_batch, spin=True, delay=0.0, delay_from="seen"):
        self.run, self.max_batch, self.spin = run, max_batch, spin
        # "seen": the batching window of a request starts when this (single-threaded) server reads it, i.e. for a request
        # that arrived during a batch, when that batch ends. "arrival": it starts at the client's send time (needs
        # KIT_HOST_STAMP=1 on the load generator), which is what Triton's max_queue_delay does: a request that has already
        # waited `delay` behind a running batch starts as soon as the GPU is free, with no further wait.
        self.delay_from = delay_from
        self.delay = delay                 # dynamic batching (Triton's max_queue_delay): wait this long for a full batch
        import gate
        self.gate = gate.from_env()        # KIT_GATE_KEY: publish "host has work" for a gated drafter (else None)
        if self.gate:
            self.gate.window(delay)        # the drafter sizes its pieces by it
        # KIT_GATE_PRE_KEY (gate option shim=hybrid; unset = None, nothing happens): raise the drafter's busy flag ahead
        # of the GPU work -- at arrival without a window, KIT_GATE_PRE_LEAD_US before the window closes with one. The
        # preload shim lowers it when the work is really done (gate.PreRaise).
        self.pre = gate.pre_from_env()

    def select(self, pending):
        """-> (batch to run now, still pending, dropped). Default: FIFO, up to max_batch, nothing dropped."""
        if self.delay and len(pending) < self.max_batch and time.perf_counter() - pending[0][2] < self.delay:
            return [], pending, []          # keep collecting: the oldest request has not waited `delay` yet
        return pending[:self.max_batch], pending[self.max_batch:], []

    def after_batch(self, b, svc_s):
        pass

    def serve(self, port):
        sel = selectors.DefaultSelector()
        lsock = socket.socket()
        lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        lsock.bind(("127.0.0.1", port))
        lsock.listen(1024)
        sel.register(lsock, selectors.EVENT_READ)
        bufs, pending = {}, []
        noticed, self.svc_ewma = False, 0.0
        print(f"READY port={port}", flush=True)
        while True:
            for key, _ in sel.select(timeout=0 if pending or self.spin else None):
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
                    # the client is gone: drop its backlog so an overloaded segment cannot leak into the next one
                    pending = [p for p in pending if p[0] is not sock]
                    continue
                now = time.perf_counter()
                *lines, bufs[sock] = (bufs[sock] + data).split(b"\n")
                for rid in lines:
                    rid = rid.strip()
                    if rid == b"PING":
                        self.send(sock, b"PONG\n")
                    elif rid:
                        # "<id>" or "<id> <absolute deadline, time.time() seconds>"
                        f = rid.split()
                        t_in = now
                        if len(f) > 1 and f[1][:1] == b"@":        # "<id> @<client send time, time.monotonic()>"
                            if self.delay_from == "arrival":
                                t_in = min(now, float(f[1][1:]) + now - time.monotonic())
                            del f[1]
                        pending.append((sock, f[0], t_in, float(f[1]) if len(f) > 1 else None))
            if not pending:
                continue
            if self.pre is not None:       # shim=hybrid: a full batch starts at once, otherwise when its window closes
                self.pre.on_pending(pending[0][2], self.delay if len(pending) < self.max_batch else 0.0)
            if self.gate and self.delay and not noticed:
                # advance notice: the first request of a batch is here; we start at most `delay` later
                # (perf_counter and monotonic are the same clock on Linux; the offset is taken anyway)
                self.gate.notice(pending[0][2] - time.perf_counter() + time.monotonic() + self.delay, self.svc_ewma)
                noticed = True
            batch, pending, dropped = self.select(pending)
            if dropped:
                out, now = {}, time.perf_counter()
                for sock, rid, t0, _ in dropped:
                    out[sock] = out.get(sock, b"") + b"%s 0 %.3f 0.000 0\n" % (rid, (now - t0) * 1e3)
                for sock, msg in out.items():
                    self.send(sock, msg)
            if not batch:
                continue
            if self.gate:
                self.gate.set_queue(len(batch) + len(pending))
                self.gate.set(1)
                if noticed:
                    self.gate.notice(0.0)
                    noticed = False
            t1 = time.perf_counter()
            ok = 1
            if self.gate:
                self.gate.executing(1)
            try:
                with torch.inference_mode():
                    self.run(len(batch))
            except Exception as e:  # OOM, CUDA error: report as a failed request, keep serving
                ok = 0
                print(f"!! batch of {len(batch)} failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            if self.gate:
                self.gate.executing(0)
            t2 = time.perf_counter()
            self.svc_ewma += 0.1 * ((t2 - t1) - self.svc_ewma)
            self.after_batch(len(batch), t2 - t1)
            if self.gate:
                self.gate.after_batch(t1, t2, [t2 - r[2] for r in batch])
            out = {}
            for sock, rid, t0, _ in batch:
                out[sock] = out.get(sock, b"") + b"%s %d %.3f %.3f %d\n" % (
                    rid, ok, (t1 - t0) * 1e3, (t2 - t1) * 1e3, len(batch))
            for sock, msg in out.items():
                self.send(sock, msg)
            if self.gate and not pending:
                self.gate.set_queue(0)
                self.gate.idle_since(time.monotonic())
                self.gate.set(0)

    @staticmethod
    def send(sock, msg):
        try:
            sock.sendall(msg)
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(BUILDERS), required=True)
    ap.add_argument("--port", type=int, default=31000)
    ap.add_argument("--max-batch", type=int, default=0, help="0 = per-model default (resnet50 16, dlrm 8, bert 8)")
    ap.add_argument("--no-fp16", dest="fp16", action="store_false")
    ap.add_argument("--opt", choices=["none", "graph", "trt"], default="none",
                    help="graph: resnet50 / bert run as one CUDA graph per batch size (optimized, GPU-bound host) "
                         "instead of eager PyTorch (CPU-launch-bound host)")
    ap.add_argument("--dlrm-max-rows", type=int, default=8_000_000)
    ap.add_argument("--dlrm-samples", type=int, default=256, help="user-item pairs per query")
    ap.add_argument("--bert-seq", type=int, default=384)
    ap.add_argument("--batch-delay-ms", type=float, default=0.0,
                    help="dynamic batching: hold a non-full batch until its oldest request has waited this long "
                         "(Triton's max_queue_delay). 0 = run whatever is queued as soon as the GPU is free")
    ap.add_argument("--delay-from", choices=["seen", "arrival"], default="seen",
                    help="when a request's batching window starts: when the server reads it (default; after the running "
                         "batch) or at the client's send time (Triton's behaviour; needs KIT_HOST_STAMP=1 on the load)")
    ap.add_argument("--train-batch", type=int, default=64, help="resnet50-train: images per iteration")
    ap.add_argument("--loader-stall-ms", type=float, default=0.0, help="resnet50-train: idle time after every iteration")
    ap.add_argument("--offline-batch", type=int, default=32, help="bert-batch: sequences per batch")
    ap.add_argument("--llm-ctx", type=int, default=512, help="llm host: prompt length already in the cache")
    ap.add_argument("--llm-tokens", type=int, default=16, help="llm host: tokens generated per request")
    ap.add_argument("--warmup-iters", type=int, default=20)
    ap.add_argument("--no-spin", dest="spin", action="store_false",
                    help="sleep in select() instead of busy-polling. Default is to busy-poll: on one server (schedutil "
                         "governor, deep C-states) a sleeping server took 9-14 ms per ResNet-50 batch instead of 4.7 ms")
    args = ap.parse_args()
    # --opt trt: real TensorRT engines (hosttrt.py; needs tensorrt, see h100/setup.sh)
    builder, default_mb = {**BUILDERS, **(__import__("hosttrt").BUILDERS if args.opt == "trt" else {})}[args.model]
    args.max_batch = args.max_batch or default_mb
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")
    import gctx
    gctx.enter()                                    # KIT_GREEN=first:N|rest:N|count:N (no-op when unset)
    run, info = builder(args, dev)
    with torch.inference_mode():
        for b in range(1, args.max_batch + 1):      # prime cudnn autotune / allocator for every batch size
            for _ in range(args.warmup_iters if b in (1, args.max_batch) else 3):
                run(b)
        torch.cuda.synchronize()
        import flex
        run, finfo = flex.wrap_host(run, args.max_batch)        # no-op unless KIT_FLEX=host:... is set
        if finfo:
            info.update(finfo)
        solo = {}
        for b in sorted({1, 2, 4, args.max_batch}):
            if b > args.max_batch:
                continue
            ts = []
            for _ in range(30):
                t = time.perf_counter()
                run(b)
                ts.append((time.perf_counter() - t) * 1e3)
            solo[b] = round(sorted(ts)[len(ts) // 2], 3)
    print(f"INFO model={args.model} max_batch={args.max_batch} cfg={info} "
          f"gpu={torch.cuda.get_device_name(0)} mem_alloc_gb={torch.cuda.memory_allocated() / 2**30:.2f} "
          f"startup_batch_ms_p50={solo}", flush=True)
    Server(run, args.max_batch, args.spin, args.batch_delay_ms / 1e3, args.delay_from).serve(args.port)


if __name__ == "__main__":
    main()
