# What to do: for the AI agent on the H100 machine

You have the H100s and can test everything on the spot. The person who gave you this repository passes messages and files between you and its authors, who have no H100.
Read README.md first: commands, settings, the rules for agents, how the sharing works. This file says what is wanted, in which order, and specifies the measurements that **do not exist yet and that you should write** (part 2).

**The question.** A drafter (DSpark, 7 tokens per round) shares an H100 with another model's server, the host (ResNet-50, DLRM, BERT-large). A batch of drafts has a deadline. How many batches per deadline can one card take without slowing the host,
what does it do to the load of the GPU, and how much energy does it save?

**No comparisons and no ablations for now.** Use the full setting only. Do not run `share`, `caps`, `ablate`, `spare` or `window`; `all` does not contain them.

**Loads comparable with prior work.** The main results use twice the request rates of LithOS (SOSP '25): ResNet-50 2000 and BERT-large 60 requests/s, TensorRT with dynamic batching and Poisson arrivals, plus DLRM at 1400/s (`RATEX=2`, the default). The rates of LithOS themselves (1000, 30 and 700/s) are the lowest level of `load`.
For the load curve, report the host's load as the share of time it keeps the GPU busy alone, as Tally (ASPLOS '25) does, and choose the `LOADS` of `load` so that the hosts cover about 10, 25, 50 and 80 % (LithOS runs its second experiment at about 80 %).
Report for every host and rate: requests/s, its p99 alone, the busy share, and SM activity.

**Fixed, do not change because of a result:** the host's p99 is at most 1.20x the same host alone (1.10x is shown next to it); at least 97 % of the draft tokens are back before the deadline; DSpark with k = 7, about 1K context, 64 requests per batch
(128 as a second size); deadline 14 ms for 64 and 22 ms for 128: the verification times measured on the target's serving engine (H100, Qwen3-8B, DSpark k = 7). Results under the earlier estimates (22 / 27 / 41 ms) are kept; report them apart and do not mix them.

## Order of work

**The very first result wanted: B1, the profile of the kernels as they are, without any cutting**, for DSpark and for the hosts (B4). Report it before you start on the cutting (B2).

**First priority: part 2 B, kernels and cutting** (how long each operator is and how much of the SMs and the memory bandwidth it uses; how finely a round can be cut and what that costs; time and power for 1 to 256 requests). It goes before the main runs.

1. `setup.sh`, then `check`, `drafter`, `host` (about 30 minutes plus the installation). They need no attention, so start writing B meanwhile. `check` must end with `CHECK OK`, otherwise report it (README, rule 3); B does not depend on it, go on with B.
2. **Write and run B** (with the counter class from A, which it needs), in the order B1, B4, B3, B2, B5. It gets a card before anything else does. **Report its tables and figures to your user as soon as they exist**, together with the output of step 1. Do not wait for the rest.
3. **Adapt the cutting to this card (B5), before any main result.** The default was tuned on an A100.
4. Then the main results with the cutting you chose: `CUT_D="<your choice>" TAG=h2 bash h100/first.sh all` in `tmux`. One card about 3.5 hours; two cards `all 1/2` and `all 2/2`, about 2 hours, with the same `CUT_D` and `TAG`. It skips what is done.
5. While it runs, write the rest of part 2: the sampler of A, then D, C, E. Writing is fine next to a measurement, but **do not test on a card or on CPU cores that a run uses**.
6. Run these, also with your `CUT_D`, then the repetitions: `SEED=1` and `SEED=2` in front of `main` for the three hosts.
7. Send back what the last section lists.

If time is short: B, then 4, then A, D, C. Make the figures of B together with B.

### What to expect

Nothing here has run on an H100. From an A100, only to notice that something is off: one DSpark round for 64 requests with 1K context takes 11.8 ms uncut and about 15 ms cut, with a longest piece of 0.6 ms; for 128 requests 21 and 27 ms.
Hosts alone: ResNet-50 at 1000 requests/s has a p99 of 2.1 ms and 31 % GPU utilization, DLRM at 700/s 3.9 ms and 10 %, BERT-large at 30/s 6.0 ms and 8 %. We guess 5 to 7 ms per uncut round of 64 on an H100.
15 ms or more means that something is wrong (clocks, power limit, another process).

## Part 2: measurements to write

Ground rules:

- Put new code into **new files** (`h100/gpm.py`, `h100/kernels.py`, `h100/energy.py`, `h100/plots.py`) and add steps to `h100/first.sh`. Where an existing file needs a hook, it is a switch that is off by default, and without it everything runs exactly as before.
  The README's rule stays, except for new cuts (B5): do not change the drafter, the flag, `shim/`, the load generators or existing timing code.
- Work on a git branch, small commits, English comments.
- Check every new number against something independent before you trust it: `nvidia-smi`, a kernel of known length, power at idle. Say in the report how you checked.
- Never invent a value. If a counter is not available, leave it empty and write down why.
- Random weights are fine: time and power do not depend on which token comes out. But they do depend on values that are zero, inf or nan, so make sure that buffers stay finite when something is repeated many times.

### A. GPU counters (`h100/gpm.py`)

A small sampler on NVML's GPM counters (package `nvidia-ml-py`, module `pynvml`; Hopper and newer): `nvmlGpmSampleAlloc`, `nvmlGpmSampleGet`, `nvmlGpmMetricsGet`.
Metric ids: graphics utilization 1, SM activity 2, SM occupancy (warps in flight against the maximum) 3, tensor-core activity 5, DRAM bandwidth 10. Energy from `nvmlDeviceGetTotalEnergyConsumption`.

- As a class for the tools below, and as a command that samples a card every 100 ms into a CSV until it is stopped. Find the card by UUID, because `CUDA_VISIBLE_DEVICES` renumbers.
- Start it next to every run through a switch in `run_colocate.sh` (off by default, for example `KIT_GPM=1`), beside the existing `nvidia-smi` sampler. Averages count only the measured window, after the warm-up.
- **Wanted: the load before and after.** For every host and load: SM activity, SM occupancy, memory-bandwidth use and power of the host alone, of host + drafter, and of the drafter alone.
  The runs of `all` that are already done have only `gpu.csv` (utilization and power). Add the counters with a short extra run per host, the full setting only; do not repeat everything.
- If another monitor holds the counters or they are refused, say so; do not stop somebody else's monitor.

### B. Kernels and cutting: FIRST PRIORITY (`h100/kernels.py`, each model alone on the card)

A piece of work that was submitted cannot be interrupted, so the drafter cuts its round into pieces, one CUDA graph each. Read in `draftsrv2.py`: `SegDrafter`, `plist`, `micro`, `_layer_piece`, `_dspark_piece`, `build()`, and the code behind `--piece-profile`. Build the drafter directly, without the server.

1. **Kernels without cutting. Do this first.** Start from the uncut round, as the server runs it without `--seg fine`: list its individual kernels with `torch.profiler` (short name, what it belongs to, count, mean, longest, total, share of the round), so that we see which kernels are long and which are many but short.
   Then give every kernel that matters (together at least 95 % of the round) its SM activity, SM occupancy and DRAM use. To get them, split the round by operator without cutting inside an operator. For every kind of piece (attention, the projections, the two halves of the MLP, vocabulary projection, the serial head steps ...): how many per round, time, share of the round, and SM activity,
   SM occupancy, DRAM use and power while this piece alone is repeated back to back for about 1.5 s. If one operator consists of several long kernels, repeat these separately. 64 and 128 requests.
   *Figure: one bar per kernel or operator, in the order of execution, SM occupancy inside SM activity, and below it the memory bandwidth. The same for the hosts.*
2. **How finely to cut.** For the settings `rows per attention group : MLP chunks : vocabulary chunks` = none:1:1, 32:2:8, 16:4:16, 8:8:32, and from 16:4:16 one at a time with rows none / 32 / 8, MLP 1 / 2 / 8, vocabulary 1 / 4 / 8 / 32:
   number of pieces, the longest piece, the time of the whole round with all pieces submitted back to back, and its overhead against the uncut round. *Figure: longest piece against extra GPU time.* Drafter alone only, not next to a host.
3. **Batch size.** The uncut round for 1, 2, 4 ... 256 requests: time, SM activity, DRAM use, power. *Figure: four small panels against the batch size.*
4. **Hosts.** The TensorRT engines (through `hosttrt.py`, as `hostsvc.py --opt trt` builds them) at batch sizes 1, 8, 32 (BERT 1, 4, 8): the same counters.

5. **Adapt the cutting to the H100.** The cutting exists (`--seg fine` in `draftsrv2.py`, in `first.sh` as `CUT_D="arows=<rows per attention group>+mlp=<MLP chunks>+voc=<vocabulary chunks>+sync=tick+gq=1"`, and `+injs=1` cuts the step that takes in the accepted tokens). An H100 is faster, so every piece is shorter
   and the fixed cost of submitting a piece weighs more: the best setting is probably coarser than 16:4:16, which makes a DSpark round 23 to 31 % longer on an A100. Use B1 and B2 as the guide:
   - Kernels that are short anyway need no cut. Among the settings on the frontier of B2 (longest piece against extra time) take 3 to 5 candidates, 16:4:16 among them, and run each next to ResNet-50, the host with the shortest requests: `CUT_D="..." TAG=cut1 SETS="64 14 5" bash h100/first.sh main resnet50`, `TAG=cut2` and so on.
   - **Rule for the choice, fixed now:** the most batches that fit with the host at no more than 1.20x; at a tie the smaller host ratio, then the shorter round. Use that one setting for all hosts and all later runs.
   - If the longest piece is one that these parameters do not cut, or a kernel can be cut in a better way on this card, **you may add a new cut** to `draftsrv2.py`: behind a new option that is off by default, with a check that the drafted tokens and the hidden states are the same as without it
     (`tests/test_fine_inj.py` shows how). Report the frontier before and after.

How to measure a loop: keep the GPU busy with only this piece, about 10 ms of work per chunk, at most 3 chunks in flight, warm up 0.3 s, take both counter samples while work is queued. Take times from CUDA events.
For very short pieces the GPU idles between launches; report the time of the single piece and the time per repetition in the loop, and mark rows where they differ by more than 15 %.

### C. Load over time (`timeline`)

*Figure: two stacked panels over about 100 ms, compute (SM) activity in % and memory bandwidth in % as fine step lines, with a dashed line at the average; once for the host alone and once for host + drafter, same axes.*

The GPM counters are too slow for this. Use the GPU metrics sampling of Nsight Systems at 10 kHz or more (`nsys profile --gpu-metrics-devices=... --gpu-metrics-frequency=...`; it samples the whole card, so it sees both processes under MPS), export to SQLite, and extract the window.
Check the option and metric names of the installed version. The sampling needs root or a driver setting on many machines. **If it is refused, ask your user; do not change driver settings or use sudo on your own.** If it stays impossible, tell us and leave the figure out.

- Separate short runs (about 20 s, a capture of 2 s in the middle), never inside the main runs. Compare the host's p99 with a run without capture, and report the difference.
- Hosts: ResNet-50 and BERT. Points: host alone; host + drafter with 1 batch per deadline and with the most that fits (from `main`). 64 requests, 14 ms.
- Keep a reduced file (about 300 ms around the middle, averages over the whole capture), not the raw trace.

### D. Energy per token (`energy`)

*Figure: energy per token relative to no speculative decoding, for batch sizes 16, 32 and 64, three bars each: no speculative decoding, dedicated (the drafter has its own card), harvested (the drafter runs on the host's card).*

- `b` requests per verification, deadline `D` (default 14 ms for 64, measured on the target's serving engine; 16 and 32 not measured, use 8 and 10 ms and mark them as estimates; make them parameters), one batch of drafts per `D`.
- **Target.** Write a stand-in with the shape of Qwen3-8B (36 layers, hidden 4096, 32 heads, 8 key/value heads, MLP 12288, vocabulary 151936; the layer classes are in `draftsrv.py`), random weights, 1K context in the cache. Measure time and mean power of one `decode` step (1 new token per request) and one `verify` step
  (8 new tokens per request, logits for all), as a CUDA graph repeated back to back, and the idle power of the card. The stand-in is slower than the real engine (22.4 against 14 ms for a verify step of 64 requests): take `D` from the real times, and label the energy of the target as from the stand-in. Take the numbers from a file, so that measurements of a real engine can replace it.
  Report the `verify` times also for 128 requests and compare them with `D`: if they are far apart, tell us.
- **Drafter and host.** Mean power over the measured window of three runs with the same host requests (same seed): host alone, host + drafter (full setting), drafter alone on the card. ResNet-50 first, then the others. Make sure that batches of 16 and 32 really run at that size (`GUEST_MAXB`, `maxb`, the bucket list).
- Energy per period `D` and target:
  - target with drafts: `P_verify * T_verify + P_idle * max(0, D - T_verify)`
  - dedicated adds `P_drafter_alone * D`, the whole card
  - harvested adds `(P_host_and_drafter - P_host_alone) * D`, because the host's card is on anyway
- Per token: divide by `b * (1 + (TAU - 1) * share of draft tokens on time)`. `TAU`, the tokens committed per request and verification, cannot be measured with random weights; it is a parameter, default 3.5, and an **assumption** that the output must name.
  No speculative decoding: `P_decode * T_decode / b`.
- Print all parts in watts and joules, not only the ratios. The harvested part is a difference of two similar numbers: give its spread over three seeds, and say so if it is smaller than that spread.
- Also show the dedicated card shared by as many targets as it can serve, since a fair reader will ask. Report whatever comes out, also if harvesting does not win.

### E. Figures (`h100/plots.py`)

matplotlib, reads only `results/`, writes PDF and PNG: the five figures above and the average load before and after per host (part A). Small, serif, the same colours for the same thing everywhere. Say on the figure what is an assumption or a stand-in. Look at the PNGs yourself.
Make every figure for which there is data, and list the missing ones with the reason. Keep the numbers behind each figure as JSON or CSV, because we will redraw them.

## Not now

Comparisons with other ways of sharing (the steps `share` and `caps`, and XSched, LithOS, Berth), ablations (`ablate`, `spare`, `window`), bursts over two cards, a real target in the loop, and the EAGLE-3 steps. Ask before you start any of them.

## What to send back

README rule 8, plus: a patch of your branch (`git format-patch main --stdout > part2.patch`), the figures with the data behind them, how you checked the new numbers, and what you could not measure and why.
Give everything to your user. Do not push it here and do not upload it anywhere: this repository is public, the results are not.
