#!/usr/bin/env python3
"""Pick the CPU list run_colocate.sh wants (CPUS="<6 cores>,<their 6 hyperthread siblings>") for one GPU: physical cores on the
GPU's NUMA node that were idle for the last second. Without hyperthreading: 12 different cores. Prints the list; exits 1 when there are
not 6 idle physical cores (then set CPUS by hand, or accept noisy host latencies). AVOID=<list> in the environment: cores that are taken.   python3 h100/pick_cpus.py <gpu index>"""
import glob, os, subprocess, sys, time


def rng(s):
    out = []
    for p in s.strip().split(","):
        if p:
            a, _, b = p.partition("-")
            out += range(int(a), int(b or a) + 1)
    return out


def stat():
    r = {}
    for ln in open("/proc/stat"):
        f = ln.split()
        if f[0].startswith("cpu") and f[0] != "cpu":
            v = list(map(int, f[1:9]))
            r[int(f[0][3:])] = (sum(v), v[3] + v[4])
    return r


gpu = sys.argv[1] if len(sys.argv) > 1 else "0"
allowed = os.sched_getaffinity(0) - {int(x) for x in os.environ.get("AVOID", "").split(",") if x.strip()}
bus = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=pci.bus_id", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().lower()
node = -1
for d in glob.glob("/sys/bus/pci/devices/*"):
    if bus and bus.endswith(os.path.basename(d).lower()):
        node = int(open(d + "/numa_node").read())
if node >= 0:
    near = set(rng(open(f"/sys/devices/system/node/node{node}/cpulist").read())) & allowed
else:
    near = set(allowed)
a = stat(); time.sleep(1.0); b = stat()
busy = {c: 1 - (b[c][1] - a[c][1]) / max(1, b[c][0] - a[c][0]) for c in b}
cores = []
for c in sorted(near):
    sib = [x for x in rng(open(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read()) if x in allowed]
    if sib and sib[0] == c and all(busy.get(x, 1) < 0.10 for x in sib):
        cores.append(sib)
smt = [s for s in cores if len(s) > 1]
if len(smt) >= 6:                      # leave core 0 to the system when there is a choice
    s = (smt[1:] if len(smt) > 6 else smt)[:6]
    print(",".join(str(x[0]) for x in s) + "," + ",".join(str(x[1]) for x in s))
elif len(cores) >= 12:
    s = (cores[1:] if len(cores) > 12 else cores)[:12]
    print(",".join(str(x[0]) for x in s))
else:
    sys.exit(f"pick_cpus: only {len(cores)} idle physical cores near GPU {gpu} (NUMA node {node})")
