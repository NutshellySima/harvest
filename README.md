# harvest

Run a speculative-decoding **drafter** on a GPU that already serves **another model**, and measure both sides.

The setting: the large language model runs on its own GPUs and only verifies draft tokens. The drafter (DSpark, EAGLE-3 or a small LLM) runs
somewhere else, on a GPU whose own job leaves it partly idle: an image, recommendation or text-encoder service, called the **host** here. Two things matter:

- the host must stay almost as fast as when it runs alone (p99 latency);
- a batch of drafts must be back before a deadline, the time the large model needs to verify the other half of its requests.

This repository holds the servers, the load generators and the scripts for one such experiment on one NVIDIA H100.

**Status.** The code was developed and used on A100 80GB cards (driver 580, CUDA 13.0). `h100/first.sh` was run end to end only with stand-ins
for the GPU tools and the two servers, and for `h100/setup.sh` only the availability of the packages was checked. Nothing here has run on an H100 yet.
That is why `check` comes first.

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
tmux new -d -s harvest "GPU=$GPU bash h100/first.sh all 2>&1 | tee all.log"      # about 3.5 hours on one card
```

With **two free cards** start the two halves side by side instead, from the same directory (about 2 hours). The second one waits by itself until the check on the first card has passed:

```bash
tmux new -d -s harvest0 "GPU=0 bash h100/first.sh all 1/2 2>&1 | tee all-0.log"
tmux new -d -s harvest1 "GPU=1 bash h100/first.sh all 2/2 2>&1 | tee all-1.log"
```

`all` runs these steps for the DSpark drafter and ends with the tables and `h100-results.tgz`:

| step (`bash h100/first.sh <step>`) | half | time | what it measures |
|---|---|---|---|
| `check` | 1 | 5 min | is the whole pipeline alive, does the host's flag work? `all` stops here if not |
| `drafter` | 1 | 10 min | one round and its longest uninterruptible piece, drafter alone, 64 and 128 requests, 1K and 2K context (DSpark, and EAGLE-3 for comparison) |
| `host` | 1 | 15 min | hosts alone at 1x and 2x the base request rates |
| `main resnet50` | 1 | 15 min | DSpark next to ResNet-50 in the full setting: one batch per 20 ms, 32 to 256 requests in steps of 32 |
| `alone` | 1 | 30 min | the same drafter load with no host: the capacity of a dedicated card |
| `main dlrm`, `main bert` | 2 | 25 min each | as `main resnet50`, other hosts |
| `load` | 2 | 60 min | the full setting next to hosts at other rates: ResNet-50 at 1x, 4x and 6x the base rate, DLRM at 1x, 4x and 8x, BERT at 1x, 4x and 8x (1x = the rates of prior work; `main` is 2x) |
| `table`, `pack` | | seconds | all results so far as tables; the archive to send back. Both work at any time |

Comparisons and ablations are **not part of `all`**. Run them only when you are asked to:

| step | time | what it measures |
|---|---|---|
| `share <host>` | 70 min | three ways of sharing: direct sharing, yielding without cutting, and the full setting |
| `caps` | 10 min | next to ResNet-50, 128 and 256 requests / 20 ms, under MPS with the drafter capped at 25, 50 and 75 % of the compute units |
| `ablate <host>` | 15 min | 128 and 256 requests / 20 ms: the full setting and five variants that change one choice each (coarser and finer pieces, pieces waited for instead of timed, planning that counts the time spent yielding, the flag raised by the host's own code) |
| `spare <host>` | 20 min | the full setting, but while the host is busy the drafter continues on the compute units the host does not get (host on 2/3 or 4/5 of the card). Skipped by itself when the driver is older than 580 |
| `window` | 40 min | the full setting with other batching windows of the host: ResNet-50 with 0, 0.5 and 2 ms, BERT with 0 and 2 ms (everything else uses 1 ms) |

The durations are estimates. After an interruption start the same command again: finished steps are skipped, the interrupted one is repeated.
Optional, not part of `all`: EAGLE-3 next to a host (`share <host> eagle3`, `alone eagle3`), and `a100`, ResNet-50 with the settings of our A100 runs (1x rate, 2K context, 64 requests / 50 ms).

### If you are an AI agent running this for somebody

**Start with [TASK.md](TASK.md)**: what is wanted, in which order, and the measurements that you should write yourself. These rules apply to all of it.

1. Check that the card is free (`nvidia-smi`) and stays yours for the whole run (about 3.5 hours; two cards: about 2 hours). Two cards must not be shared with anybody either, and they need 12 idle physical cores together. If other people use the machine, ask your user first.
2. Run `setup.sh`, then `all` in `tmux` as above. Look at the logs now and then. Report the output of `check` and `drafter` to your user as soon as they are done. Run nothing else on the card or on the CPU cores it printed (`CPUS=`).
3. **If `check` fails, do not work around it.** The drafter yields by reading a flag that a library preloaded into the host raises when it sees the host's CUDA calls.
   With another CUDA or TensorRT version it may see nothing; then the drafter silently never yields and every later number is wrong. Send back the output and `results/h1-check/`.
4. You may fix environment problems (a missing package, a path); write down every change. **Do not change** (TASK.md asks for new files, and allows new ways of cutting as options that are off by default) the drafter, the flag, the library in `shim/`, the load generators,
   or how a time is measured: mistakes there fail silently. After about an hour on one problem, report the exact error and go on with a step that does not depend on it.
   A server that crashes at start is reported only after 15 minutes of waiting. If a step seems stuck, read the newest `results/*/*/host.server.log` and `guest.server.log`.
5. Do not delete, rename or edit results. Report failed and bad results exactly like good ones.
6. When it is done, look at two things and repeat if needed, with a new `TAG` so that nothing is overwritten:
   - "requests that fit" shows a `+`: the largest batch that was tried still fits. Repeat that step with larger batches, for example
     `TAG=h2 SETS="288 20 1;320 20 1;384 20 1" bash h100/first.sh main resnet50`.
   - A high host rate in `load` may be more than the host can serve at all: then its p99 alone is already huge. That is a valid result, say so and leave the row in.
   - The GPU utilization under "hosts alone". `main` uses twice the rates of prior work (2000, 1400 and 60 requests/s); `load` includes the rates of prior work themselves (1x). Report the utilization they give on this card; do not change `RATEX`.
7. Repeat `main` for the three hosts with other arrival sequences: `SEED=1 bash h100/first.sh main resnet50`, then `SEED=2`.
8. Send back: the GPU name and count, the driver version, `nproc`; the output of `bash h100/first.sh table`; `h100-results.tgz` (run `pack` again after a repeat or when both cards are done; with another `TAG`,
   `TAG=h2 bash h100/first.sh pack` writes the same file name, so rename the first archive); what you changed, what failed, what you did not run, and what else ran on the machine.
   The archive contains the machine's host name and, if somebody else was on the card, their user name: hand it to your user, do not upload it anywhere.
9. Leave the machine clean: no process of yours in `nvidia-smi`, no MPS daemon of yours running.

### Settings

The deadline is a parameter: 20 ms, as the target's side set it. One batch of drafts arrives per deadline, and `main` grows it from 32 to 256 requests; the result is the largest batch that fits. Results under the earlier settings (several batches of 64 per deadline; 14 / 22 / 27 / 41 ms) are kept and are not mixed with these.

| variable | default | meaning |
|---|---|---|
| `GPU` | 0 | card index |
| `TAG` | `h1` | prefix of the result directories. Repeating a step with the same `TAG` and settings overwrites its results (`check` refuses instead) |
| `SEED` | unset | `main` and `share`: another arrival sequence of the host, separate result directory |
| `DUR` | 60 | measured seconds per point |
| `RATEX` | 2 | multiplier of the host's request rate in `main` and `share`. 1 = ResNet-50 1000, BERT-large 30 requests/s, the rates of LithOS (SOSP '25), and DLRM 700; 2 = 2000, 60 and 1400 |
| `LOADS` | see `first.sh` | `load` only: `"<host> <multiple of the base rate>;..."` |
| `CTX` | 1024 | tokens of context per draft request in `main`, `share` and `alone` |
| `SETS` | `32 20 1;64 20 1;...;256 20 1` | `<requests per batch> <deadline ms> <batches per deadline>` (`alone` adds 320, 384 and 512) |
| `CUT_D` | `arows=16+mlp=4+voc=16+sync=tick+gq=1` | how DSpark is cut. Tuned on an A100 |
| `CPUS` | chosen by `h100/pick_cpus.py` | `<6 cores>,<their 6 hyperthread siblings>` |

Do not export `CTX`, `RATEX`, `SETS`, `DUR` or `SEED` while running `all`: they would apply to every step.

### What `table` prints

- `host ratio`: the host's p99 next to the drafter divided by its p99 alone in the same run.
- `on time`: draft tokens that were back before the deadline, as a share of a full round (7 tokens per request for DSpark, 6 for EAGLE-3). A late round counts as zero.
- `requests that fit`: the largest number of requests per deadline with at least 97 % on time and a host ratio of at most 1.10 / 1.20 (over all batch sizes tried). `batches that fit` is the same per batch size.
- `notes`: anything that makes a row doubtful, such as another user on the card or a load generator that fell behind.

## How the sharing works

Host and drafter are two processes on one GPU under NVIDIA MPS. The three ways `share` compares:

| `run_colocate.sh` mode | what the drafter does |
|---|---|
| `mps` (direct sharing) | runs whenever it has work; `mps-pct<N>` (step `caps`) does the same on at most N % of the compute units |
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
| `h100/` | the entry points above: `setup.sh`, `first.sh`, `summary.py` (tables), `pick_cpus.py` |
| `run_colocate.sh` | one host and one drafter on one GPU, a list of sharing modes; writes `results/<RUN>/<mode>/<load>/`. Its header explains every option |
| `mech/gate/mode.sh` | the yielding modes and all their options. Only those in the table above and the variants in the steps `ablate` and `spare` are part of this round; the rest are experiments, off by default |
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
  GUEST_LOADS="open:128:50 open:256:50" RUN=eagle3-try bash run_colocate.sh solo-host mps "x:gate@maxb=128+arows=16+voc=2+sync=tick+plan=1+shim=drive"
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
