"""CUDA green context helper (spatial SM partition inside one CUDA context, driver API >= 12.8 for torch).

  KIT_GREEN=first:N   this process uses the first N SMs of the GPU
  KIT_GREEN=rest:N    this process uses the SMs that remain after the first N (disjoint from first:N)
  KIT_GREEN=count:N   N SMs, same choice as torch.cuda.green_contexts.GreenContext(num_sms=N)

enter() creates the green context and makes one of its streams the current torch stream for the rest of
the process, so every op (and every CUDA graph captured afterwards) runs on those SMs.
Across processes the partition only matters when both share one hardware context, i.e. under MPS:
host = first:N and guest = rest:N gives them disjoint SM sets (A100: 108 SMs; CC 8.x granularity:
min 4 SMs, multiples of 2).
"""
import os

import torch

_keep = []


def enter(spec=None):
    spec = spec or os.environ.get("KIT_GREEN")
    if not spec:
        return None
    kind, n = spec.split(":")
    n = int(n)
    from torch.cuda import green_contexts as g
    from torch.cuda._utils import _check_cuda_bindings as chk, _cuda_bindings_driver as drv
    torch.cuda.init()
    torch.zeros(1, device="cuda")                       # make sure the primary context exists
    dev = chk(drv.cuDeviceGet(torch.cuda.current_device()))
    sm = chk(drv.cuDeviceGetDevResource(dev, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM))
    total = sm.sm.smCount
    split, nb, remaining = chk(drv.cuDevSmResourceSplitByCount(1, sm, 0, n))
    res = remaining if kind == "rest" else split[0]
    desc = chk(drv.cuDevResourceGenerateDesc([res], 1))
    gc = chk(drv.cuGreenCtxCreate(desc, dev, drv.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM))
    ctx = chk(drv.cuCtxFromGreenCtx(gc))
    obj = g.GreenContext.__new__(g.GreenContext)
    obj._init_from_cuda_objects(torch.cuda.current_device(), gc, ctx)
    stream = obj.Stream()
    cm = torch.cuda.stream(stream)
    cm.__enter__()
    _keep.extend([obj, stream, cm])
    info = f"green ctx {spec}: {res.sm.smCount} of {total} SMs"
    print("INFO " + info, flush=True)
    return info
