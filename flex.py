"""flexsm: batch-aware elastic SM partition between a host and a drafter that share one GPU under MPS.

Idea (ours, not from a paper). A static SM split (green contexts, MPS static partition, MIG) must be sized for
the host's peak and then wastes those SMs whenever the host is idle or serving small batches. But the host knows,
at the moment it launches a batch, how big the batch is, and a small batch needs few SMs (ResNet-50 on an A100:
batch <= 4 runs at full speed on 16 of 108 SMs, batch 16 needs ~54). So:

  * The host owns a ladder of green contexts first:N_0 < first:N_1 < ... (N = number of SMs). At startup it
    profiles itself: for every batch size b it finds the smallest rung whose latency is within EPS of the
    full-GPU latency. Before launching a batch of size b it publishes that rung in shared memory and runs the
    batch on that rung's stream.
  * The drafter owns the complementary ladder rest:N_k (the SMs the host is not using at rung k) and has its
    round captured as a CUDA graph once per rung. At the start of every round it reads the host's rung and
    replays the graph of the complementary partition. If the host has not published anything for HOLD ms the
    drafter assumes the idle rung (the rung the host uses for batch size 1).

The two SM sets are disjoint whenever both sides agree on the rung; they overlap only for the remainder of a
drafter round that was already in flight when the host stepped up (bounded by one drafter round).

Environment (off unless KIT_FLEX is set; the H100 round does not use it):
  KIT_FLEX=host:8,16,28,40,54,80   or   guest:8,16,28,40,54,80      ladder of host SM counts
  KIT_FLEX_KEY=<name>      shared-memory file /dev/shm/kit-flex-<name>
  KIT_FLEX_EPS=0.05        host: allowed slowdown vs full GPU when choosing a rung
  KIT_FLEX_HOLD_MS=20      guest: how long a published rung stays valid
  KIT_FLEX_BUMP=0          host: use this many rungs above the profiled one (safety margin)
  KIT_FLEX_TABLE=1:8,4:16  host: fixed "batch <= b needs n SMs" table instead of self-profiling
  KIT_FLEX_WIN_MS=50       host: peak-hold window before stepping down a rung
  KIT_FLEX_CONFINE=1       host: 1 = run each batch inside its rung's green context; 0 = host is not confined
                           (uses all SMs like under plain MPS) and only publishes the rung, so the drafter
                           still vacates the SMs the host needs (measured: an unconfined host next to a
                           drafter capped at 50 % of the SMs is not slowed at all, a host confined to 54 SMs
                           is slowed 1.1-1.25x on batches >= 9)
"""
import mmap
import os
import struct
import time

import torch

_keep = []
FMT = "<iid"         # current rung, idle rung (rung of batch size 1), time.monotonic() of the last publish


def spec():
    s = os.environ.get("KIT_FLEX")
    if not s:
        return None, None
    role, ladder = s.split(":")
    return role, [int(x) for x in ladder.split(",")]


def _shm():
    path = f"/dev/shm/kit-flex-{os.environ.get('KIT_FLEX_KEY', 'default')}"
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    if os.fstat(fd).st_size < 16:
        os.write(fd, struct.pack(FMT, 0, 0, 0.0).ljust(16, b"\0"))
    m = mmap.mmap(fd, 16)
    _keep.append(m)
    return m


def _green_stream(kind, n):
    """Stream of a green context holding the first n SMs (kind='first') or all the others (kind='rest')."""
    from torch.cuda import green_contexts as g
    from torch.cuda._utils import _check_cuda_bindings as chk, _cuda_bindings_driver as drv
    torch.zeros(1, device="cuda")
    dev = chk(drv.cuDeviceGet(torch.cuda.current_device()))
    sm = chk(drv.cuDeviceGetDevResource(dev, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM))
    split, nb, remaining = chk(drv.cuDevSmResourceSplitByCount(1, sm, 0, n))
    res = remaining if kind == "rest" else split[0]
    desc = chk(drv.cuDevResourceGenerateDesc([res], 1))
    gc = chk(drv.cuGreenCtxCreate(desc, dev, drv.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM))
    ctx = chk(drv.cuCtxFromGreenCtx(gc))
    obj = g.GreenContext.__new__(g.GreenContext)
    obj._init_from_cuda_objects(torch.cuda.current_device(), gc, ctx)
    stream = obj.Stream()
    _keep.extend([obj, stream])
    return stream, res.sm.smCount


def wrap_host(run, max_batch):
    """Host side. Returns (run', info) where run'(b) publishes the rung for b and runs on that rung's stream."""
    role, ladder = spec()
    if role != "host":
        return run, None
    eps = float(os.environ.get("KIT_FLEX_EPS", "0.05"))
    bump = int(os.environ.get("KIT_FLEX_BUMP", "0"))
    confine = os.environ.get("KIT_FLEX_CONFINE", "1") == "1"
    shm = _shm()
    streams = [_green_stream("first", n)[0] for n in ladder]

    def timed(b, stream, iters=7):
        ts = []
        for _ in range(iters):
            t = time.perf_counter()
            if stream is None:
                run(b)
            else:
                with torch.cuda.stream(stream):
                    run(b)
            ts.append(time.perf_counter() - t)
        return min(ts)                                    # min: least sensitive to CPU-side noise

    rung_of = [0] * (max_batch + 1)
    prof = {}
    table = os.environ.get("KIT_FLEX_TABLE")              # "1:8,4:16,16:54" = batch <= 1 -> 8 SMs, <= 4 -> 16, ...
    if table:                                             # given table (e.g. for a CUDA-graph host, whose graphs
        pairs = sorted((int(a), int(b)) for a, b in (x.split(":") for x in table.split(",")))   # ignore the
        for b in range(1, max_batch + 1):                 # current stream, so self-profiling cannot see SMs)
            sms = next((n for lim, n in pairs if b <= lim), pairs[-1][1])
            rung_of[b] = min(range(len(ladder)), key=lambda k: (ladder[k] < sms, abs(ladder[k] - sms)))
    with torch.inference_mode():
        if table:
            streams_prof = []
        else:
            streams_prof = streams
        for s in streams_prof:                            # warm every stream (cudnn autotune, allocator)
            for b in (1, max_batch):
                timed(b, s, 3)
        for b in range(1, max_batch + 1) if not table else ():
            full = timed(b, None)
            pick = len(ladder) - 1
            for k, s in enumerate(streams):
                if timed(b, s) <= full * (1 + eps):
                    pick = k
                    break
            rung_of[b] = min(len(ladder) - 1, pick + bump)
            prof[b] = ladder[rung_of[b]]
    for b in range(max_batch - 1, 0, -1):                 # monotone in b (profiling noise)
        rung_of[b] = min(rung_of[b], rung_of[b + 1])
    pack_into, mono = struct.pack_into, time.monotonic

    idle = rung_of[1]
    win = float(os.environ.get("KIT_FLEX_WIN_MS", "50")) / 1e3
    st = [0, 0.0]                                          # peak rung, time it was last needed

    def run2(b):
        # Peak-hold: step up immediately, step down only after `win` without needing the peak rung. A drafter
        # round that started on the big complement would otherwise overlap every time the batch size jitters.
        k, now = rung_of[b], mono()
        if k >= st[0] or now - st[1] > win:
            st[0], st[1] = k, now
        k = st[0]
        pack_into(FMT, shm, 0, k, idle, now)
        if not confine:                                    # host keeps the whole GPU; only the drafter moves
            return run(b)
        with torch.cuda.stream(streams[k]):
            return run(b)
    info = {"flex_ladder": ladder, "eps": eps, "bump": bump, "win_ms": win * 1e3, "confine": confine,
            "sms_for_batch": {b: ladder[rung_of[b]] for b in range(1, max_batch + 1)}}
    return run2, info


def guest_ladder():
    """Guest side. Returns (streams, sm_counts, current_rung_fn) or None. streams[k] is the complement of the
    host's rung k."""
    role, ladder = spec()
    if role != "guest":
        return None
    hold = float(os.environ.get("KIT_FLEX_HOLD_MS", "20")) / 1e3
    shm = _shm()
    pairs = [_green_stream("rest", n) for n in ladder]
    unpack_from, mono = struct.unpack_from, time.monotonic

    def rung():
        k, idle, ts = unpack_from(FMT, shm, 0)
        return k if mono() - ts < hold else idle
    return [p[0] for p in pairs], [p[1] for p in pairs], rung
