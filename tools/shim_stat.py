#!/usr/bin/env python3
"""Read what shim/libhostflag.so recorded in a gate file, next to the Python hook's flag.
  python3 tools/shim_stat.py <gate key> [seconds to sample, default 0 = one snapshot]
With a sampling time: share of samples with the Python flag up, with the hook's "executing" byte up, with the shim's
GPU-busy flag up, and the shim's own accumulated up time over the interval (exact, not sampled)."""
import mmap, os, struct, sys, time

key, secs = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
fd = os.open(f"/dev/shm/kit-gate-{key}", os.O_RDONLY)
m = mmap.mmap(fd, 192, prot=mmap.PROT_READ)


def snap():
    return dict(zip(("launches", "edges"), struct.unpack_from("<QQ", m, 128)), up=struct.unpack_from("<d", m, 144)[0],
                rt=struct.unpack_from("<Q", m, 152)[0], drv=struct.unpack_from("<Q", m, 160)[0],
                graph=struct.unpack_from("<Q", m, 168)[0], sync=struct.unpack_from("<Q", m, 176)[0])


a, t0 = snap(), time.monotonic()
if secs:
    n = py = ex = sh = 0
    while time.monotonic() - t0 < secs:
        n += 1
        py += m[0] == 1
        ex += m[12] == 1
        sh += m[104] == 1
        time.sleep(0.0002)                     # ~4000 samples/s without holding a core
    b, dt = snap(), time.monotonic() - t0
    print("samples %d over %.1f s: python flag up %.1f%%, executing %.1f%%, shim gpu-busy %.1f%% (exact %.1f%%)" % (
        n, dt, 100 * py / n, 100 * ex / n, 100 * sh / n, 100 * (b["up"] - a["up"]) / dt))
    print("per second: %.0f launches (%.0f runtime-API, %.0f driver-API, %.0f graph), %.0f up edges, %.0f sync returns; "
          "mean up time per edge %.3f ms" % tuple([(b[k] - a[k]) / dt for k in ("launches", "rt", "drv", "graph", "edges", "sync")]
                                                    + [1e3 * (b["up"] - a["up"]) / max(1, b["edges"] - a["edges"])]))
else:
    print(a)
