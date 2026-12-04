#!/usr/bin/env python3
"""TensorRT versions of the hostsvc.py hosts (ResNet-50, BERT-large, DLRM), same builder interface.

  build_resnet50(args, dev) / build_bert(args, dev) / build_dlrm(args, dev)  ->  (run, info)
      run(b) executes one batch of b queries (payload H2D copy, engine, result D2H copy) exactly like the
      hostsvc.py builders, so hostsvc.Server, flex.wrap_host, gate etc. work unchanged.

Use it either through hostsvc.py (`--opt trt`), or directly:

  python hosttrt.py --model resnet50 --port 31000 --max-batch 32      # = hostsvc.py with the TRT builders
  python hosttrt.py --build   --model bert --max-batch 32             # build + cache the engine, then exit
  python hosttrt.py --check   --model bert --max-batch 32             # numerical check against PyTorch
  python hosttrt.py --selftest --models resnet50,bert,dlrm --max-batch 32 --runs 300   # timing table

What is inside each engine
  resnet50  the whole torchvision ResNet-50 (fp16 weights and activations) + ArgMax. In: x [b,3,224,224] fp16.
            Out: logits [b,1000] fp16, cls [b] int64.
  bert      the whole BERT-large QA model (24 layers, fp16), sequence length fixed at --bert-seq. In: ids, mask
            [b,L] int64. Out: start, end [b,L] fp16, pos [b,2] int64 (argmax of start / end).
  dlrm      bottom MLP, pairwise dot interaction (27x27, strictly-lower triangle), top MLP, sigmoid; fp32
            (TensorRT may use TF32 on the A100, like its default). In: dense [n,13], emb [n,26,128] (the pooled
            embedding of each sparse feature), n = b * --dlrm-samples. Out: prob [n,1].
            NOT in the engine: the embedding tables (22.6 GB at the default cap; a TensorRT plan cannot hold
            them) and the multi-hot lookup + sum pooling. Those stay in PyTorch on the GPU, but as ONE
            embedding_bag over one concatenated table (indices carry their table's row offset), not 26
            EmbeddingBag calls + stack as in hostsvc.build_dlrm.

Dynamic batch 1..--max-batch through optimisation profiles (KIT_TRT_PROFILES, see batch_profiles(): default one
profile per power-of-two range; "single:N" = one profile min 1 / opt N / max) and one execution context per
batch size (KIT_TRT_CTX, see Engine). Engines are strongly typed (TensorRT 11 has no FP16 builder flag: precision comes from the ONNX
model, which is exported from the fp16 PyTorch module), built with max_aux_streams = 0 so that every kernel
is enqueued on the stream passed to execute_async_v3 = the current torch stream. That is what keeps the
engine inside a green context (gctx.py / flex.py make a green-context stream the current torch stream).

Weights are random but seeded (KIT_TRT_SEED), because the cached plan contains them. Plans are cached in
$KIT_TRT_CACHE, else $KIT_CACHE/trt, else ~/harvest-kit/trt-cache, keyed by model, precision, shape
parameters, max batch, profile layout, seed, TensorRT version and GPU name.
"""
import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time

import torch

SEED = int(os.environ.get("KIT_TRT_SEED", "20261123"))
_keep = []          # engines / runtimes must outlive the run closures
_LOG = None


def _trt():
    global _LOG
    import tensorrt as trt
    if _LOG is None:
        _LOG = trt.Logger(trt.Logger.WARNING)
    return trt


def cache_dir():
    d = os.environ.get("KIT_TRT_CACHE")
    if not d:
        d = os.path.join(os.environ["KIT_CACHE"], "trt") if os.environ.get("KIT_CACHE") else \
            os.path.expanduser("~/harvest-kit/trt-cache")
    os.makedirs(d, exist_ok=True)
    return d


def batch_profiles(max_batch):
    """-> [(lo, opt, hi)], the optimisation profiles in units of batch size, together covering 1..max_batch.

    KIT_TRT_PROFILES = pow2 (default): one profile per power of two, each tuned for the top of its range:
                         [1] [2] [3-4] [5-8] [9-16] [17-32] ... (TensorRT picks kernels for the opt shape only;
                         a single profile tuned for 16 was 50% slower at batch 1)
                       = 4,16 : tops of the ranges, max batch is appended: [1-4] [5-16] [17-max]
                       = single | single:N : one profile, min 1 / opt N (default max/2) / max (Triton's default shape)
    """
    v = os.environ.get("KIT_TRT_PROFILES", "pow2")
    if v.startswith("single"):
        opt = int(v.split(":")[1]) if ":" in v else max(1, max_batch // 2)
        return [(1, max(1, min(opt, max_batch)), max_batch)]
    if v == "pow2":
        tops = [1 << i for i in range(12) if (1 << i) < max_batch]
    else:
        tops = sorted({int(x) for x in v.split(",") if 0 < int(x) < max_batch})
    out, lo = [], 1
    for t in tops + [max_batch]:
        out.append((lo, t, t))
        lo = t + 1
    return out


def _ptag(profiles):
    if len(profiles) == 1:
        return f"single{profiles[0][1]}"
    return "p" + ".".join(str(t) for _, t, _ in profiles)


def _seeded(fn):
    """Run fn() with the global torch RNG seeded, then restore the RNG (module init uses the global RNG)."""
    st = torch.random.get_rng_state()
    torch.manual_seed(SEED)
    try:
        return fn()
    finally:
        torch.random.set_rng_state(st)


# ----------------------------------------------------------------------------------------------------------
# engine build / cache / execution

def plan_path(model, prec, max_batch, profiles, extra=""):
    trt = _trt()
    gpu = torch.cuda.get_device_name(torch.cuda.current_device())
    key = f"{model}-{prec}{'-' + extra if extra else ''}-b{max_batch}-{_ptag(profiles)}-s{SEED}-trt{trt.__version__}-{gpu}"
    return os.path.join(cache_dir(), re.sub(r"[^A-Za-z0-9_.+-]+", "_", key) + ".plan")


def _export_onnx(module, example, path, in_names, out_names, dyn):
    """dyn: {input name: {axis: (name, min, max)}}. Tries the dynamo exporter, then the TorchScript one."""
    errs = []
    try:
        dims = {}
        shapes = tuple({ax: dims.setdefault(nm, torch.export.Dim(nm, min=lo, max=hi))
                        for ax, (nm, lo, hi) in dyn.get(n, {}).items()} or None for n in in_names)
        torch.onnx.export(module, example, path, input_names=in_names, output_names=out_names,
                          dynamic_shapes=shapes, dynamo=True, external_data=True, verbose=False)
        return "dynamo"
    except Exception as e:                                          # noqa: BLE001
        errs.append(f"dynamo: {type(e).__name__}: {str(e)[:300]}")
    try:
        axes = {n: {ax: nm for ax, (nm, _, _) in d.items()} for n, d in dyn.items()}
        for n in out_names:
            axes[n] = {0: next(iter(next(iter(dyn.values())).values()))[0]}
        torch.onnx.export(module, example, path, input_names=in_names, output_names=out_names,
                          dynamic_axes=axes, dynamo=False, opset_version=17, do_constant_folding=True)
        return "torchscript"
    except Exception as e:                                          # noqa: BLE001
        errs.append(f"torchscript: {type(e).__name__}: {str(e)[:300]}")
    raise RuntimeError("ONNX export failed: " + " | ".join(errs))


def get_plan(path, make_module, example, in_names, out_names, dyn, profiles, shape_of):
    """-> (plan bytes, meta). Builds and caches when the plan is not on disk.
    make_module() -> torch module to export (only called on a cache miss); profiles: batch_profiles();
    shape_of(b) -> {input: shape at batch b}."""
    meta_path = path + ".json"
    if os.path.exists(path) and os.environ.get("KIT_TRT_REBUILD") != "1":
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        meta["cache"] = "hit"
        with open(path, "rb") as f:
            return f.read(), meta
    trt = _trt()
    t0 = time.time()
    work = path + f".build{os.getpid()}"
    os.makedirs(work, exist_ok=True)
    onnx_path = os.path.join(work, "model.onnx")
    module = make_module()
    with torch.no_grad():
        exporter = _export_onnx(module, example(), onnx_path, in_names, out_names, dyn)
    del module
    torch.cuda.empty_cache()
    t1 = time.time()
    builder = trt.Builder(_LOG)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(net, _LOG)
    if not parser.parse_from_file(onnx_path):
        raise RuntimeError("TensorRT ONNX parse failed: " + "; ".join(str(parser.get_error(i))
                                                                      for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.max_aux_streams = 0                     # everything on the caller's stream (green context / MPS share)
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(os.environ.get("KIT_TRT_WORKSPACE_GB", "8")) << 30)
    if os.environ.get("KIT_TRT_OPTLEVEL"):
        cfg.builder_optimization_level = int(os.environ["KIT_TRT_OPTLEVEL"])
    for lo, opt, hi in profiles:
        prof = builder.create_optimization_profile()
        for n in in_names:
            prof.set_shape(n, shape_of(lo)[n], shape_of(opt)[n], shape_of(hi)[n])
        cfg.add_optimization_profile(prof)
    plan = builder.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError("TensorRT engine build failed (see log above)")
    plan = bytes(plan)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(plan)
    os.replace(tmp, path)
    meta = {"plan": os.path.basename(path), "tensorrt": trt.__version__, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(torch.cuda.current_device()), "onnx_exporter": exporter,
            "batch_profiles_min_opt_max": [list(p) for p in profiles], "seed": SEED,
            "export_s": round(t1 - t0, 1), "build_s": round(time.time() - t1, 1),
            "plan_mb": round(len(plan) / 2**20, 1), "max_aux_streams": 0, "strongly_typed": True}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1)
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    meta["cache"] = "miss (built)"
    return plan, meta


class Engine:
    """One deserialized plan, I/O bound to torch CUDA tensors, execution on the current torch stream.

    Execution contexts (KIT_TRT_CTX):
      batch (default)  one context per batch size, created on first use; its input shape never changes, so a
                       batch never pays TensorRT's re-shape (measured for BERT-large: ~1-2 ms on the first
                       enqueue after a shape change).
      profile          one context per optimisation profile, set_input_shape whenever the batch size changes
                       (what Triton's TensorRT backend does).
    All contexts share ONE activation buffer (USER_MANAGED allocation, a torch tensor of the engine's maximum
    size), which is safe because the caller runs one batch at a time and synchronises before the next one.
    Outputs are preallocated torch tensors of the maximum shape (self.out[name]); a smaller batch fills a
    prefix. Inputs are bound with bind(name, tensor) (address only, no copy). execute() only enqueues;
    reading an output through torch (.cpu()) on the same stream is ordered after it.
    """

    def __init__(self, plan, shape_of, max_batch, profiles, dev):
        trt = self.trt = _trt()
        self.runtime = trt.Runtime(_LOG)
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        if self.engine is None:
            raise RuntimeError("TensorRT could not deserialize the plan (built by another TensorRT version / GPU?)")
        self.aux_streams = getattr(self.engine, "num_aux_streams", 0)
        if self.aux_streams:
            raise RuntimeError(f"engine wants {self.aux_streams} auxiliary streams; they would escape the caller's stream")
        if self.engine.num_optimization_profiles != len(profiles):
            raise RuntimeError("plan and KIT_TRT_PROFILES disagree")
        self.shape_of, self.max_batch, self.dev = shape_of, max_batch, dev
        self.prof_of = [0] * (max_batch + 1)
        for k, (lo, _, hi) in enumerate(profiles):
            for b in range(lo, hi + 1):
                self.prof_of[b] = k
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.outputs = [n for n in names if n not in self.inputs]
        dt = {trt.DataType.HALF: torch.half, trt.DataType.FLOAT: torch.float32, trt.DataType.INT64: torch.int64,
              trt.DataType.INT32: torch.int32, trt.DataType.BOOL: torch.bool}
        self.dtype = {n: dt[self.engine.get_tensor_dtype(n)] for n in names}
        self.per_batch = os.environ.get("KIT_TRT_CTX", "batch") != "profile"
        self.mem_size = int(self.engine.device_memory_size_v2)
        self.mem = torch.empty(max(self.mem_size, 512), dtype=torch.uint8, device=dev)
        assert self.mem.data_ptr() % 256 == 0
        self.device_mem_mb = round(self.mem_size / 2**20, 1)
        self.addr, self.tensors, self.ctxs, self.out = {}, {}, {}, {}
        ctx = self._context(max_batch)[0]                   # the context that can take the maximum shape
        for n in self.outputs:
            t = torch.zeros(tuple(ctx.get_tensor_shape(n)), dtype=self.dtype[n], device=dev)
            self.out[n] = self.tensors[n] = t
            self.addr[n] = t.data_ptr()
        _keep.append(self)

    def _context(self, b):
        key = b if self.per_batch else self.prof_of[b]
        c = self.ctxs.get(key)
        if c is None:
            ctx = self.engine.create_execution_context(self.trt.ExecutionContextAllocationStrategy.USER_MANAGED)
            ctx.set_device_memory(self.mem.data_ptr(), self.mem.numel())
            if self.prof_of[b]:
                s = torch.cuda.current_stream()
                if not ctx.set_optimization_profile_async(self.prof_of[b], s.cuda_stream):
                    raise RuntimeError(f"cannot select optimisation profile {self.prof_of[b]}")
                s.synchronize()
            c = self.ctxs[key] = [ctx, None, {}]            # context, batch its shapes are set for, bound addresses
        if c[1] != b:
            for n, shp in self.shape_of(b).items():
                c[0].set_input_shape(n, tuple(shp))
            c[1] = b
        return c

    def bind(self, name, tensor):
        assert tensor.dtype == self.dtype[name] and tensor.is_contiguous(), (name, tensor.dtype, self.dtype[name])
        self.addr[name] = tensor.data_ptr()
        self.tensors[name] = tensor                         # keep it alive while it is bound

    def execute(self, b):
        ctx, _, bound = self._context(b)
        for n, p in self.addr.items():
            if bound.get(n) != p:
                ctx.set_tensor_address(n, p)
                bound[n] = p
        if not ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 failed")


def _on_stream(run):
    """TensorRT warns against the NULL (legacy default) stream. When the current torch stream is the default
    one, run the batch on a private stream of the SAME context; when it is not (green-context stream set by
    gctx.enter() or flex.wrap_host), use it as is. KIT_TRT_NULL_STREAM=1 keeps the default stream."""
    if os.environ.get("KIT_TRT_NULL_STREAM") == "1":
        return run
    own = []

    def wrapped(b):
        if torch.cuda.current_stream().cuda_stream:
            return run(b)
        if not own:
            own.append(torch.cuda.Stream())
        with torch.cuda.stream(own[0]):
            return run(b)
    return wrapped


def _info(meta, eng, **kw):
    d = {"opt": "tensorrt", "tensorrt": _trt().__version__, "plan": meta.get("plan"), "cache": meta.get("cache"),
         "plan_mb": meta.get("plan_mb"), "trt_act_mem_mb": eng.device_mem_mb, "build_s": meta.get("build_s"),
         "profiles": os.environ.get("KIT_TRT_PROFILES", "pow2"), "contexts": "per batch size" if eng.per_batch else "per profile",
         "note": "TensorRT memory is outside torch's allocator (mem_alloc_gb does not count it)"}
    d.update(kw)
    return d


# ----------------------------------------------------------------------------------------------------------
# ResNet-50

class _ResNetWrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        y = self.m(x)
        return y, y.argmax(1)


def torch_resnet50(dev, fp16):
    """The reference PyTorch model with the seeded weights (same architecture as hostsvc.build_resnet50)."""
    import torchvision
    m = _seeded(lambda: torchvision.models.resnet50(weights=None)).eval().to(dev)
    return m.half() if fp16 else m


def engine_resnet50(args, dev):
    mb, profs = args.max_batch, batch_profiles(args.max_batch)
    dt = torch.half if args.fp16 else torch.float

    def shape_of(b):
        return {"x": (b, 3, 224, 224)}
    plan, meta = get_plan(
        plan_path("resnet50", "fp16" if args.fp16 else "fp32", mb, profs),
        lambda: _ResNetWrap(torch_resnet50(dev, args.fp16)).eval(),
        lambda: (torch.randn(2, 3, 224, 224, device=dev, dtype=dt),),
        ["x"], ["logits", "cls"], {"x": {0: ("b", 1, mb)}}, profs, shape_of)
    eng = Engine(plan, shape_of, mb, profs, dev)
    x = torch.zeros(mb, 3, 224, 224, device=dev, dtype=dt)
    eng.bind("x", x)
    return eng, meta, x, eng.execute


def build_resnet50(args, dev):
    eng, meta, x, infer = engine_resnet50(args, dev)
    dt = torch.half if args.fp16 else torch.float
    pin = torch.randn(args.max_batch, 3, 224, 224).to(dt).pin_memory()
    cls = eng.out["cls"]

    def run(b):
        x[:b].copy_(pin[:b], non_blocking=True)
        infer(b)
        return cls[:b].cpu()
    return _on_stream(run), _info(meta, eng, input="1x3x224x224 per query", fp16=args.fp16)


# ----------------------------------------------------------------------------------------------------------
# BERT-large

class _BertWrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ids, mask):
        out = self.m(input_ids=ids, attention_mask=mask)
        return out.start_logits, out.end_logits, torch.stack([out.start_logits.argmax(1), out.end_logits.argmax(1)], 1)


def torch_bert(dev, fp16):
    from transformers import BertConfig, BertForQuestionAnswering
    cfg = BertConfig(vocab_size=30522, hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
                     intermediate_size=4096, max_position_embeddings=512)
    m = _seeded(lambda: BertForQuestionAnswering(cfg)).eval().to(dev)
    return m.half() if fp16 else m


def engine_bert(args, dev):
    mb, profs, L = args.max_batch, batch_profiles(args.max_batch), args.bert_seq

    def shape_of(b):
        return {"ids": (b, L), "mask": (b, L)}
    plan, meta = get_plan(
        plan_path("bert-large", "fp16" if args.fp16 else "fp32", mb, profs, f"L{L}"),
        lambda: _BertWrap(torch_bert(dev, args.fp16)).eval(),
        lambda: (torch.randint(1000, 30000, (2, L), device=dev), torch.ones(2, L, dtype=torch.long, device=dev)),
        ["ids", "mask"], ["start", "end", "pos"], {"ids": {0: ("b", 1, mb)}, "mask": {0: ("b", 1, mb)}},
        profs, shape_of)
    eng = Engine(plan, shape_of, mb, profs, dev)
    ids = torch.zeros(mb, L, dtype=torch.long, device=dev)
    mask = torch.ones(mb, L, dtype=torch.long, device=dev)
    eng.bind("ids", ids)
    eng.bind("mask", mask)
    return eng, meta, (ids, mask), eng.execute


def build_bert(args, dev):
    eng, meta, (ids, mask), infer = engine_bert(args, dev)
    L = args.bert_seq
    pin_ids = torch.randint(1000, 30000, (args.max_batch, L)).pin_memory()
    pin_mask = torch.ones(args.max_batch, L, dtype=torch.long).pin_memory()
    pos = eng.out["pos"]

    def run(b):
        ids[:b].copy_(pin_ids[:b], non_blocking=True)
        mask[:b].copy_(pin_mask[:b], non_blocking=True)
        infer(b)
        return pos[:b].t().cpu()                    # [2, b] like hostsvc.build_bert
    return _on_stream(run), _info(meta, eng, arch="bert-large", seq_len=L, fp16=args.fp16)


# ----------------------------------------------------------------------------------------------------------
# DLRM

class DLRMCore(torch.nn.Module):
    """Everything of hostsvc.DLRM except the embedding tables: this is what goes into the engine."""

    def __init__(self, n_sparse=26, dim=128):
        super().__init__()
        nn = torch.nn

        def mlp(sizes, last_act):
            layers = []
            for i in range(len(sizes) - 1):
                layers.append(nn.Linear(sizes[i], sizes[i + 1]))
                if i < len(sizes) - 2 or last_act:
                    layers.append(nn.ReLU())
            return nn.Sequential(*layers)
        self.bot = mlp([13, 512, 256, dim], True)
        n = n_sparse + 1
        tri = torch.tril_indices(n, n, -1)
        self.register_buffer("flat", tri[0] * n + tri[1])
        self.top = mlp([dim + n * (n - 1) // 2, 1024, 1024, 512, 256, 1], False)

    def forward(self, dense, emb):                          # dense [n,13], emb [n,26,dim]
        x = self.bot(dense)
        feats = torch.cat([x.unsqueeze(1), emb], dim=1)     # [n,27,dim]
        z = torch.bmm(feats, feats.transpose(1, 2)).flatten(1).index_select(1, self.flat)
        return torch.sigmoid(self.top(torch.cat([x, z], dim=1)))


def torch_dlrm_core(dev):
    return _seeded(DLRMCore).eval().to(dev)


def engine_dlrm(args, dev):
    mb, profs, S = args.max_batch, batch_profiles(args.max_batch), args.dlrm_samples

    def shape_of(b):
        return {"dense": (b * S, 13), "emb": (b * S, 26, 128)}
    plan, meta = get_plan(
        plan_path("dlrm-core", "fp32", mb, profs, f"S{S}"),
        lambda: torch_dlrm_core(dev),
        lambda: (torch.randn(2 * S, 13, device=dev), torch.randn(2 * S, 26, 128, device=dev)),
        ["dense", "emb"], ["prob"], {"dense": {0: ("n", 1, mb * S)}, "emb": {0: ("n", 1, mb * S)}},
        profs, shape_of)
    eng = Engine(plan, shape_of, mb, profs, dev)
    dense = torch.zeros(mb * S, 13, device=dev)
    eng.bind("dense", dense)

    def infer(b, pooled):
        eng.bind("emb", pooled)                             # address only; the engine keeps a reference
        eng.execute(b)
    return eng, meta, dense, infer


class MergedTables:
    """All 26 embedding tables as one [sum(rows), dim] tensor; lookup + sum pooling of a whole batch for all
    features is one embedding_bag call. Index layout: [n, sum(hots)] int64, feature f's hots contiguous,
    each index already offset by its table's first row."""

    def __init__(self, rows, hots, dim, dev, weight=None):
        self.rows, self.hots, self.dim, self.nf = rows, hots, dim, len(rows)
        self.row_off = [0]
        for r in rows[:-1]:
            self.row_off.append(self.row_off[-1] + r)
        self.weight = weight if weight is not None else torch.empty(sum(rows), dim, device=dev).normal_()
        self.width = sum(hots)
        hot_off = [0]
        for h in hots[:-1]:
            hot_off.append(hot_off[-1] + h)
        self._hot_off = torch.tensor(hot_off, dtype=torch.long, device=dev)
        self._bag = None

    def bag_offsets(self, n):
        if self._bag is None or self._bag.numel() < n * self.nf:
            dev = self.weight.device
            self._bag = (torch.arange(n, device=dev)[:, None] * self.width + self._hot_off[None, :]).reshape(-1)
        return self._bag[:n * self.nf]

    def lookup(self, idx):                                  # idx [n, width] (offsets included) -> [n, 26, dim]
        n = idx.shape[0]
        return torch.nn.functional.embedding_bag(idx.reshape(-1), self.weight, self.bag_offsets(n),
                                                 mode="sum").view(n, self.nf, self.dim)


def build_dlrm(args, dev):
    import hostsvc
    rows = [min(r, args.dlrm_max_rows) for r in hostsvc.CRITEO_ROWS]
    hots = hostsvc.CRITEO_HOTS
    eng, meta, dense_buf, infer = engine_dlrm(args, dev)
    tables = MergedTables(rows, hots, 128, dev)
    tables.bag_offsets(args.max_batch * args.dlrm_samples)
    S, pool = args.dlrm_samples, 64 + args.max_batch
    g = torch.Generator().manual_seed(0)
    dense = torch.randn(pool * S, 13, generator=g).pin_memory()
    idx = torch.cat([torch.randint(0, r, (pool * S, h), generator=g) + o
                     for r, h, o in zip(rows, hots, tables.row_off)], dim=1).pin_memory()
    state = {"o": 0}
    prob = eng.out["prob"]

    def run(b):
        o = state["o"] = (state["o"] + 7) % 64      # rotate through the pool of query payloads
        lo, hi = o * S, (o + b) * S
        n = hi - lo
        dense_buf[:n].copy_(dense[lo:hi], non_blocking=True)
        infer(b, tables.lookup(idx[lo:hi].to(dev, non_blocking=True)))
        return prob[:n].cpu()
    gb = sum(rows) * 128 * 4 / 2**30
    return _on_stream(run), _info(meta, eng, rows_cap=args.dlrm_max_rows, emb_gb=round(gb, 2), samples_per_query=S,
                                   hots="MLPerf dlrm-v2 multi-hot sizes", lookup="uniform",
                                   engine="bottom MLP + interaction + top MLP (fp32)",
                                   outside_engine="one merged embedding table, one torch embedding_bag per batch")


BUILDERS = {"resnet50": (build_resnet50, 16), "dlrm": (build_dlrm, 8), "bert": (build_bert, 8)}


# ----------------------------------------------------------------------------------------------------------
# numerical check against the PyTorch models

def _cmp(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    scale = b.abs().max().item()
    return {"max_abs_diff": float(f"{(a - b).abs().max().item():.4g}"), "ref_max_abs": float(f"{scale:.4g}"),
            "rel_to_max": float(f"{(a - b).abs().max().item() / max(scale, 1e-30):.3g}"),
            "cosine": float(f"{torch.nn.functional.cosine_similarity(a, b, dim=0).item():.6f}")}


def _cur_ctx():
    """Handle of the CUDA context that is current on this thread (None if the cuda bindings are missing)."""
    try:
        from torch.cuda._utils import _check_cuda_bindings as chk, _cuda_bindings_driver as drv
        return int(chk(drv.cuCtxGetCurrent()))
    except Exception:                                               # noqa: BLE001
        return None


def check(args, dev):
    """TRT engine output vs the PyTorch module with the same (seeded) weights and the same input.
    Also records that TensorRT left the thread's current CUDA context alone and which stream it ran on."""
    torch.zeros(1, device=dev)
    ctx0 = _cur_ctx()
    res = {"model": args.model, "max_batch": args.max_batch, "green": os.environ.get("KIT_GREEN"),
           "stream": hex(torch.cuda.current_stream().cuda_stream), "batches": {}}
    g = torch.Generator().manual_seed(1)
    bs = [b for b in args.batches if b <= args.max_batch]
    with torch.inference_mode():
        if args.model == "resnet50":
            eng, meta, x, infer = engine_resnet50(args, dev)
            ref = torch_resnet50(dev, args.fp16)
            ref32 = torch_resnet50(dev, False)
            for b in bs:
                inp = torch.randn(b, 3, 224, 224, generator=g).to(dev)
                x[:b].copy_(inp)
                infer(b)
                torch.cuda.synchronize()
                y, y32 = ref(inp.to(x.dtype)), ref32(inp)
                out = eng.out["logits"][:b]
                res["batches"][b] = {"trt_vs_torch_same_precision": _cmp(out, y), "trt_vs_torch_fp32": _cmp(out, y32),
                                     "torch_same_precision_vs_fp32": _cmp(y, y32),
                                     "argmax_agree": int((eng.out["cls"][:b] == y.argmax(1)).sum().item()),
                                     "argmax_agree_fp32": int((eng.out["cls"][:b] == y32.argmax(1)).sum().item())}
        elif args.model == "bert":
            eng, meta, (ids, mask), infer = engine_bert(args, dev)
            ref = torch_bert(dev, args.fp16)
            ref32 = torch_bert(dev, False)
            L = args.bert_seq
            for b in bs:
                i = torch.randint(1000, 30000, (b, L), generator=g).to(dev)
                ids[:b].copy_(i)
                infer(b)
                torch.cuda.synchronize()
                o, o32 = ref(input_ids=i, attention_mask=mask[:b]), ref32(input_ids=i, attention_mask=mask[:b])
                y = torch.stack([o.start_logits, o.end_logits])
                y32 = torch.stack([o32.start_logits, o32.end_logits])
                out = torch.stack([eng.out["start"][:b], eng.out["end"][:b]])
                res["batches"][b] = {"trt_vs_torch_same_precision": _cmp(out, y), "trt_vs_torch_fp32": _cmp(out, y32),
                                     "torch_same_precision_vs_fp32": _cmp(y, y32),
                                     "argmax_agree": f"{int((eng.out['pos'][:b].t() == y.argmax(2)).sum().item())}/{2 * b}",
                                     "argmax_agree_fp32": f"{int((eng.out['pos'][:b].t() == y32.argmax(2)).sum().item())}/{2 * b}"}
        else:
            # full hostsvc.DLRM (26 EmbeddingBags + stack, eager) with small tables vs merged table + engine
            import hostsvc
            rows = [min(r, 100_000) for r in hostsvc.CRITEO_ROWS]
            hots, S = hostsvc.CRITEO_HOTS, args.dlrm_samples
            eng, meta, dense_buf, infer = engine_dlrm(args, dev)
            ref = hostsvc.DLRM(rows, 128, dev).eval()
            core = torch_dlrm_core(dev)
            ref.bot.load_state_dict(core.bot.state_dict())
            ref.top.load_state_dict(core.top.state_dict())
            tables = MergedTables(rows, hots, 128, dev, weight=torch.cat([e.weight for e in ref.emb]))
            for b in bs:
                n = b * S
                d = torch.randn(n, 13, generator=g).to(dev)
                ii = [torch.randint(0, r, (n, h), generator=g).to(dev) for r, h in zip(rows, hots)]
                y = ref(d, ii)
                merged = torch.cat([t + o for t, o in zip(ii, tables.row_off)], dim=1)
                pooled = tables.lookup(merged)
                pooled_ref = torch.stack([e(t) for e, t in zip(ref.emb, ii)], dim=1)
                dense_buf[:n].copy_(d)
                infer(b, pooled)
                torch.cuda.synchronize()
                out = eng.out["prob"][:n]
                res["batches"][b] = {"trt_vs_torch_same_precision": _cmp(out, y),
                                     "merged_lookup_vs_26_bags": _cmp(pooled, pooled_ref),
                                     "prob_range": [round(y.min().item(), 4), round(y.max().item(), 4)]}
    res["plan"] = meta.get("plan")
    res["cache"] = meta.get("cache")
    res["engine_aux_streams"] = eng.aux_streams
    res["cuda_ctx_unchanged_by_trt"] = None if ctx0 is None else (_cur_ctx() == ctx0)
    print("CHECK " + json.dumps(res), flush=True)
    return res


# ----------------------------------------------------------------------------------------------------------
# self-test: the kit's Server with each backend, batch execution time per batch size

def _pct(xs, p):
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, -(-p * len(s) // 100) - 1))]


def _drive(port, batches, runs, warm, mixed_runs):
    """Closed loop: send b request ids in ONE segment, the idle server reads them together -> one batch of b.
    Uses the server-reported service time of the batch (= time inside run(b)). Rounds in which the server
    split the b requests into several batches are dropped and counted."""
    import random
    sock = socket.create_connection(("127.0.0.1", port))
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    f = sock.makefile("rb")
    rid = [0]

    def round_(b):
        msg = b"".join(b"%d\n" % (rid[0] + i) for i in range(b))
        rid[0] += b
        t = time.perf_counter()
        sock.sendall(msg)
        svc, ok = None, True
        for _ in range(b):
            _, okf, _, s_ms, nb = f.readline().split()
            ok = ok and okf == b"1" and int(nb) == b
            svc = float(s_ms)
        return (svc if ok else None), (time.perf_counter() - t) * 1e3

    out = {"fixed": {}, "mixed": {}}
    for b in batches:
        for _ in range(warm):
            round_(b)
        svc, rt, split = [], [], 0
        for _ in range(runs):
            s, r = round_(b)
            if s is None:
                split += 1
            else:
                svc.append(s)
                rt.append(r)
        out["fixed"][b] = {"n": len(svc), "split_or_failed": split, "p50": round(_pct(svc, 50), 3),
                           "p99": round(_pct(svc, 99), 3), "min": round(min(svc), 3),
                           "mean": round(sum(svc) / len(svc), 3), "roundtrip_p50": round(_pct(rt, 50), 3)} if svc \
            else {"n": 0, "split_or_failed": split}
    if mixed_runs:
        rng = random.Random(0)
        acc = {b: [] for b in batches}
        for _ in range(mixed_runs * len(batches)):
            b = rng.choice(batches)
            s, _ = round_(b)
            if s is not None:
                acc[b].append(s)
        for b, v in acc.items():
            out["mixed"][b] = {"n": len(v), "p50": round(_pct(v, 50), 3), "p99": round(_pct(v, 99), 3)} if v else {"n": 0}
    sock.close()
    return out


def _wait_ready(port, proc, wait):
    end = time.time() + wait
    while time.time() < end:
        if proc.poll() is not None:
            return False
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
                c.sendall(b"PING\n")
                if c.makefile("rb").readline().strip() == b"PONG":
                    return True
        except OSError:
            pass
        time.sleep(1)
    return False


def selftest(a):
    here = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(a.out, exist_ok=True)
    pin = ["taskset", "-c", a.server_cpus] if a.server_cpus else []
    if a.client_cpus:
        os.sched_setaffinity(0, {int(c) for c in a.client_cpus.split(",")})
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    res = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "host": socket.gethostname(), "argv": sys.argv[1:],
           "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"), "gpus": gpu, "torch": torch.__version__,
           "env": {k: v for k, v in os.environ.items() if k.startswith(("KIT_", "CUDA_MPS"))},
           "runs_per_batch": a.runs, "models": {}}
    try:
        import tensorrt
        res["tensorrt"] = tensorrt.__version__
    except Exception as e:                                          # noqa: BLE001
        res["tensorrt"] = f"import failed: {e}"
    for model in a.models.split(","):
        mb = a.max_batch or BUILDERS[model][1]
        batches = [b for b in a.batches if b <= mb]
        common = ["--model", model, "--max-batch", str(mb), "--warmup-iters", "10"] + a.extra
        mres = res["models"][model] = {"max_batch": mb, "backends": {}}
        if "check" in a.steps:
            p = subprocess.run([sys.executable, os.path.join(here, "hosttrt.py"), "--check"] + common +
                               ["--batches", ",".join(map(str, batches))], capture_output=True, text=True)
            line = [ln for ln in p.stdout.splitlines() if ln.startswith("CHECK ")]
            mres["check"] = json.loads(line[-1][6:]) if line else {"error": (p.stderr or p.stdout)[-2000:]}
            print(f"== {model} check: {json.dumps(mres['check'])[:1500]}", flush=True)
        for be in a.backends:
            if be == "graph" and model == "dlrm":
                mres["backends"][be] = {"skipped": "hostsvc.py has no CUDA-graph variant of DLRM (--opt graph is ignored there)"}
                continue
            script, opt = {"eager": ("hostsvc.py", ["--opt", "none"]), "graph": ("hostsvc.py", ["--opt", "graph"]),
                           "trt": ("hosttrt.py", [])}[be]
            log = os.path.join(a.out, f"{model}-{be}.log")
            t0 = time.time()
            with open(log, "w") as lf:
                proc = subprocess.Popen(pin + [sys.executable, os.path.join(here, script), "--port", str(a.port)] +
                                        common + opt, stdout=lf, stderr=subprocess.STDOUT, cwd=here)
            try:
                if not _wait_ready(a.port, proc, a.wait):
                    mres["backends"][be] = {"error": "server not ready", "log_tail": open(log).read()[-1500:]}
                    print(f"== {model} {be}: server not ready, see {log}", flush=True)
                    continue
                r = _drive(a.port, batches, a.runs, a.warm, a.mixed)
                r["startup_s"] = round(time.time() - t0, 1)
                r["info"] = next((ln.strip() for ln in open(log) if ln.startswith("INFO model=")), None)
                q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True).stdout
                r["gpu_mem_mib"] = next((int(ln.split(",")[1]) for ln in q.splitlines()
                                         if ln.split(",")[0].strip() == str(proc.pid)), None)
                mres["backends"][be] = r
                print(f"== {model} {be}: " + "  ".join(f"b{b} {v.get('p50')}/{v.get('p99')}" for b, v in r["fixed"].items()),
                      flush=True)
            finally:
                proc.terminate()
                try:
                    proc.wait(20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                time.sleep(2)
        with open(os.path.join(a.out, "selftest.json"), "w") as f:
            json.dump(res, f, indent=1)
    print(table(res), flush=True)
    return res


def table(res):
    lines = []
    for model, m in res["models"].items():
        bes = [b for b, v in m["backends"].items() if "fixed" in v]
        if not bes:
            continue
        bs = list(m["backends"][bes[0]]["fixed"])
        lines.append(f"\n{model} (max batch {m['max_batch']}): batch execution time in the Server, ms, p50 / p99"
                     f" over n runs (fixed batch size), and p50 with batch sizes interleaved at random")
        lines.append("| batch | " + " | ".join(f"{b} p50 / p99 (n)" for b in bes) + " | " +
                     " | ".join(f"{b} mixed p50" for b in bes) + " |")
        lines.append("|---|" + "---|" * (2 * len(bes)))
        for b in bs:
            row = [str(b)]
            for be in bes:
                v = m["backends"][be]["fixed"].get(b) or m["backends"][be]["fixed"].get(str(b)) or {}
                row.append(f"{v.get('p50')} / {v.get('p99')} ({v.get('n')})")
            for be in bes:
                mx = m["backends"][be].get("mixed", {})
                v = mx.get(b) or mx.get(str(b)) or {}
                row.append(str(v.get("p50")))
            lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------------------

def _model_args(argv):
    """The subset of hostsvc.py's arguments the builders read (for --build / --check)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-batch", type=int, default=0)
    ap.add_argument("--no-fp16", dest="fp16", action="store_false")
    ap.add_argument("--dlrm-max-rows", type=int, default=8_000_000)
    ap.add_argument("--dlrm-samples", type=int, default=256)
    ap.add_argument("--bert-seq", type=int, default=384)
    ap.add_argument("--warmup-iters", type=int, default=20)
    ap.add_argument("--batches", default="1,2,4,8,16,32")
    a = ap.parse_args(argv)
    a.max_batch = a.max_batch or BUILDERS[a.model][1]
    a.batches = [int(x) for x in a.batches.split(",")]
    a.opt = "trt"
    return a


def main():
    argv = sys.argv[1:]
    if "--selftest" in argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--selftest", action="store_true")
        ap.add_argument("--models", default="resnet50,bert,dlrm")
        ap.add_argument("--backends", default="eager,graph,trt")
        ap.add_argument("--steps", default="check,time")
        ap.add_argument("--max-batch", type=int, default=32)
        ap.add_argument("--batches", default="1,2,4,8,16,32")
        ap.add_argument("--runs", type=int, default=300)
        ap.add_argument("--warm", type=int, default=30)
        ap.add_argument("--mixed", type=int, default=100, help="interleaved rounds per batch size (0 = skip)")
        ap.add_argument("--port", type=int, default=33900)
        ap.add_argument("--wait", type=float, default=1800)
        ap.add_argument("--server-cpus", default="")
        ap.add_argument("--client-cpus", default="")
        ap.add_argument("--out", default="results/trt-selftest")
        a, a.extra = ap.parse_known_args(argv)
        a.batches = [int(x) for x in a.batches.split(",")]
        a.backends = [b for b in a.backends.split(",") if b] if "time" in a.steps else []
        selftest(a)
        return
    if "--build" in argv or "--check" in argv:
        a = _model_args([x for x in argv if x not in ("--build", "--check")])
        dev = torch.device("cuda")
        import gctx
        gctx.enter()                                # KIT_GREEN: check / build on the green-context stream too
        if "--check" in argv:
            check(a, dev)
        else:
            _, info = BUILDERS[a.model][0](a, dev)
            print("BUILT " + json.dumps(info), flush=True)
        return
    # server: hostsvc.main() with the TRT builders ("--opt none|graph" on the command line keeps the originals)
    import hostsvc
    if "--opt" in argv:
        i = argv.index("--opt")
        if argv[i + 1] == "trt":
            del argv[i:i + 2]
    if "--opt" not in argv:
        hostsvc.BUILDERS = {**hostsvc.BUILDERS, **BUILDERS}        # other models (training, offline batch) pass through
    sys.argv = [sys.argv[0]] + argv
    hostsvc.main()


if __name__ == "__main__":
    main()
