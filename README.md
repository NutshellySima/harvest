# harvest

Run a speculative-decoding **drafter** on a GPU that already serves **another model**, and measure both sides.

The setting: the large language model runs on its own GPUs and only verifies draft tokens. The drafter (DSpark, EAGLE-3 or a small LLM) runs
somewhere else, on a GPU whose own job leaves it partly idle: an image, recommendation or text-encoder service, called the **host** here. Two things matter:

- the host must stay almost as fast as when it runs alone (p99 latency);
- a batch of drafts must be back before a deadline, the time the large model needs to verify the other half of its requests.

This repository holds the servers, the load generators and the scripts for one such experiment on one NVIDIA H100.

**Status.** The code was developed and used on A100 80GB cards (driver 580, CUDA 13.0). `h100/first.sh` was run end to end only with stand-ins
for the GPU tools and the two servers, and for `h100/setup.sh` only the availability of the packages was checked. Nothing here has run on an H100 yet.
That is why `check` comes first below.

## Requirements

- Linux x86-64, one free NVIDIA GPU, driver 525 or newer (580 or newer is preferred), `nvidia-cuda-mps-control`, `gcc`
- 6 idle physical CPU cores with hyperthreading (12 without) on the GPU's side of the machine; 50 GB of free disk is plenty
- No root, no Docker, no Hugging Face account. No weights are downloaded: every model has its published shape and random weights.
  Timing does not depend on the weights. How many draft tokens a target would accept does, so these runs say nothing about acceptance.

## Run it

```bash
git clone https://github.com/NutshellySima/harvest.git && cd harvest
export GPU=0                        # a card nobody else uses
bash h100/setup.sh                  # once: ./.venv with PyTorch and TensorRT (several GB), and the small C library in shim/
bash h100/first.sh check            # ~5 min; must end with "CHECK OK"
bash h100/first.sh drafter          # ~10 min; drafters alone: time of one round and of its longest uninterruptible piece
bash h100/first.sh host             # ~15 min; hosts alone at 1x and 2x the A100 request rates
bash h100/first.sh share resnet50   # ~45 min each; DSpark next to one host, three ways of sharing
bash h100/first.sh share dlrm
bash h100/first.sh share bert
bash h100/first.sh table            # everything so far as tables (works at any time)
```

The durations are estimates. Use `tmux` for the long steps, one step at a time per GPU.

- **Do not skip `check`.** The drafter yields by reading a flag that a library preloaded into the host raises when it sees the host's CUDA calls.
  With another CUDA or TensorRT version it may see nothing, and the drafter would silently never yield. `check` measures this. If it fails, do not run `share`.
- **Look at the GPU utilization after `host`.** On the A100 the 1x rates (1000, 700 and 30 requests/s) kept the card about 30 %, 10 % and 8 % busy.
  `share` uses 2x. If 2x is far from those shares on your card, set `RATEX=<n>` for `share`.
- **The deadlines are parameters.** The defaults are 64 requests per batch with 27 ms and 128 with 48 ms, 1 to 4 batches per deadline.
  Use the verification time of your own target: `SETS="64 20 4;128 35 4" bash h100/first.sh share resnet50`.

| variable | default | meaning |
|---|---|---|
| `GPU` | 0 | card index |
| `TAG` | `h1` | prefix of the result directories. Repeating a step with the same `TAG` overwrites its results (`check` refuses instead), so use a new one |
| `SEED` | unset | `share` only: another arrival sequence of the host, separate result directory |
| `DUR` | 60 | measured seconds per point |
| `RATEX` | 2 | multiplier of the host's request rate in `share` |
| `SETS` | `64 27 4;128 48 4` | `<requests per batch> <deadline ms> <most batches per deadline>` |
| `CPUS` | chosen by `h100/pick_cpus.py` | `<6 cores>,<their 6 hyperthread siblings>` |

### What `table` prints

- `host ratio`: the host's p99 next to the drafter divided by its p99 alone in the same run.
- `on time`: draft tokens that were back before the deadline, as a share of all 7 per request. A late round counts as zero.
- `batches that fit`: the most batches per deadline with at least 97 % on time and a host ratio of at most 1.10 / 1.20.
- `notes`: anything that makes a row doubtful, such as another user on the card or a load generator that fell behind.

### Getting an H100 on AWS

`h100/find_capacity.sh` is for AWS CloudShell. It tries every zone of a region until it gets one `p5.4xlarge` (1 H100), opens SSH to one address only, and
installs a service that stops the machine when its GPUs have been idle for 15 minutes, or after 6 hours at the latest. **It starts a machine that costs money**; read its header first.

```bash
KEY=<your key pair name> MYIP=<your public IP> bash find_capacity.sh
```

When you start the machine in the AWS console instead, paste `h100/autostop-userdata.txt` into "User data" to get the same self-stop.
A stopped machine keeps its disk, and the disk keeps costing a little until you terminate the instance. Copy `results/` off first.

## How the sharing works

Host and drafter are two processes on one GPU under NVIDIA MPS. The three ways `share` compares:

| `run_colocate.sh` mode | what the drafter does |
|---|---|
| `mps` (direct sharing) | runs whenever it has work |
| `x:gate@...+coarse=1` (yield, not cut) | waits while the host has work; a round is submitted as one uninterruptible piece |
| `x:gate@...+arows=16+mlp=4+voc=16+sync=tick+gq=1+shim=drive` (full setting) | also cuts the round into short pieces and looks at the flag before each one |

- **Flag.** Raised when the host puts work on the GPU, lowered when that work is done. It lives in `/dev/shm`.
- **Cutting.** A piece that has started cannot be stopped, so the longest piece bounds how long a host request waits.
  Attention is cut by groups of requests, the feed-forward part and the vocabulary projection in chunks of their weights.
- **Clocked submission** (`sync=tick`). The next piece is submitted just before the previous one ends, using its known duration.
- **Planning.** The server estimates whether a batch can finish in time and returns fewer tokens, or refuses the round, if not. A missing draft is never an error for the target; it only gains less.

The cut sizes were tuned on the A100. Shorter pieces cost more submissions, so on a faster card they are worth another look.

Comments in the code number the stages: level 0 is direct sharing, level 1 yields, level 2 yields and cuts, level 3 also moves the drafter to compute units the host does not need while the host is busy.

## Files

| file | what it is |
|---|---|
| `h100/` | the entry points above: `setup.sh`, `first.sh`, `summary.py` (tables), `pick_cpus.py`, and the two AWS files |
| `run_colocate.sh` | one host and one drafter on one GPU, a list of sharing modes; writes `results/<RUN>/<mode>/<load>/`. Its header explains every option |
| `mech/gate/mode.sh` | the yielding modes and all their options. Only those in the table above are part of this round; the rest are experiments, off by default |
| `hostsvc.py`, `hosttrt.py`, `hostload.py` | the host server (ResNet-50, DLRM, BERT-large), its TensorRT engines, its Poisson load generator |
| `draftsrv2.py`, `draftsrv.py`, `drafter_bench.py` | the drafter server that can be cut and can yield, the model shapes and a plain server, the draft-request generator |
| `gate.py`, `shim/hostflag.c`, `tools/shim_stat.py` | the flag, the preloaded library that raises it, a tool that shows what the library saw |
| `tiers.py`, `flex.py`, `gctx.py`, `shim/timeslice.c` | optional mechanisms, off by default |
| `report.py`, `segcheck.py`, `kitlib.py` | per-run table, pass/fail of one point, shared helpers |
| `tests/` | tests that need no GPU |

To run a single point by hand, for example EAGLE-3 next to ResNet-50:

```bash
source env.sh; export KIT_HOST_STAMP=1 CPUS=$("$VENV/bin/python" h100/pick_cpus.py 0)
GPU=0 HOST=resnet50 HOST_ARGS="--opt trt --max-batch 32 --batch-delay-ms 1 --delay-from arrival" HOST_LOAD=rate:2000 \
  GUEST=eagle3 GUEST_SRV=draftsrv2.py GUEST_BATCH=128 GUEST_MAXB=128 DEADLINE=50 GUEST_ARGS="--ctx 1024 --degrade adaptive --margin 1.3" \
  GUEST_LOADS="open:128:50 open:256:50" RUN=eagle3-try bash run_colocate.sh solo-host mps "x:gate@maxb=128+arows=16+voc=2+sync=tick+shim=drive"
```

## Tests without a GPU

```bash
for t in tests/test_*.py; do .venv/bin/python $t >/dev/null 2>&1 && echo "ok   $t" || echo "FAIL $t"; done
```

## On a shared machine

- The scripts refuse a GPU that has any process on it or more than 1000 MiB in use. `FORCE=1` in `run_colocate.sh` overrides its own check; do not use it.
- They start a private MPS daemon for that one GPU (`/tmp/mps-$USER-gpu$GPU`) and stop it after each mode. They do not touch another MPS daemon, the driver, MIG, clocks or other people's processes.
- Nobody else may use the card or the pinned CPU cores during a run, or the host's p99 means nothing.
- Both servers listen on 127.0.0.1 only and have no authentication. Do not expose their ports.
- `results/` is in `.gitignore` on purpose: it records the machine's host name and, if somebody else was on the card, their user name.

## License

No license has been chosen yet, so all rights are reserved for now.
