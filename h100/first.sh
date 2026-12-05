#!/usr/bin/env bash
# First round on an H100. Every phase writes new directories under results/<TAG>-*; nothing outside this directory is written except the
# private MPS directory /tmp/mps-$USER-gpu$GPU and one small file in /dev/shm (both per GPU).
#   bash h100/first.sh all              the main results for DSpark: check, drafter, host, main x 3 hosts, alone, load (~3.5 h). Run it again to continue after an interruption
#   bash h100/first.sh all 1/2 | all 2/2    the same split over two cards, one command per card with a different GPU=<n> (~2 h)
#   bash h100/first.sh check            one short shared run: is the whole pipeline alive, does the host's flag work? (~5 min, run it first)
#   bash h100/first.sh drafter          drafters alone: round time and longest piece, 1K and 2K context, uncut and final cut   (~10 min)
#   bash h100/first.sh host             hosts alone at 1x and 2x the A100 request rates                                        (~15 min)
#   bash h100/first.sh main <host>      the drafter next to resnet50 | dlrm | bert in the full setting only: one batch per 20 ms, 32 to 256 requests in steps of 32 (~15 min each)
#   bash h100/first.sh share <host> [dspark|eagle3]   the drafter next to resnet50 | dlrm | bert: one batch per 20 ms of 32 to 256 requests, three
#                                       ways of sharing (~70 min each). Default dspark; eagle3 is optional and not part of "all"
#   bash h100/first.sh alone [dspark|eagle3]          the same drafter load on an otherwise empty card: its capacity without a host (~30 min)
#   bash h100/first.sh caps [dspark|eagle3]           next to resnet50 under MPS with the drafter capped at 25 / 50 / 75 % of the SMs, 128 and 256 requests / 20 ms (~10 min)
#   bash h100/first.sh ablate <host>    DSpark next to the host, 128 and 256 requests / 20 ms: the full setting and five variants that change one design choice each (~40 min)
#   bash h100/first.sh spare <host>     as ablate, but while the host is busy the drafter goes on using the compute units left over: host on 2/3 or 4/5 of the card (~20 min)
#   bash h100/first.sh window           the full setting next to resnet50 and bert with other batching windows of the host (~40 min)
#   bash h100/first.sh load             the full setting next to hosts at other request rates (1x = the rates of prior work), for the capacity curve and model (~60 min)
#   bash h100/first.sh a100 [dspark|eagle3]           next to resnet50 with the settings of our A100 runs: 1x rate, 2K context, 50 ms (~25 min; not part of "all")
#   bash h100/first.sh table            all results so far as tables
#   bash h100/first.sh pack             h100-results.tgz to send back (summaries, logs, and the request logs of the hosts alone)
# TAG=<name> result prefix (h1), DUR=<s> measured seconds (60), RATEX=<n> request-rate multiplier in "main" / "share" (2 = twice the rates of prior work, the default; 1 = their rates), GPU (0), SEED,
# CTX=<n> tokens of context in "share" and "alone" (1024), CPUS="<6 cores>,<their 6 hyperthread siblings>" (default: chosen by
# h100/pick_cpus.py), SETS="<requests> <deadline ms> <max batches>;..." for "share" and "alone".
set -uo pipefail
cd "$(dirname "$0")/.."; export USER=${USER:-$(id -un)}; source env.sh
export GPU=${GPU:-0} DURATION=${DUR:-60}; TAG=${TAG:-h1}; RATEX=${RATEX:-2} CTX=${CTX:-1024}
export KIT_HOST_STAMP=1 KIT_TRT_CACHE=${KIT_TRT_CACHE:-$KIT_DIR/trt-cache} ${SEED:+HOST_LOAD_ARGS="--seed $SEED"}
ready() {   # refuse a GPU that is in use by anybody, including other jobs of the same user
  local p m i; for i in 1 2 3 4; do      # our own previous phase may need a few seconds to leave the GPU
    p=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader); m=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
    [ -z "$p" ] && [ "${m:-99999}" -le 1000 ] && break; sleep 5; done
  if [ -n "$p" ] || [ "${m:-99999}" -gt 1000 ]; then echo "GPU $GPU is not free (processes: ${p:-none visible}, $m MiB used). Not starting."; exit 1; fi
  if [ -z "${CPUS:-}" ]; then CPUS=$("$VENV/bin/python" h100/pick_cpus.py "$GPU") || { echo "set CPUS by hand"; exit 1; }; fi
  export CPUS; echo "GPU $GPU, CPUS=$CPUS, results/$TAG-*"; }
hostcfg() { case $1 in
  resnet50) HA="--opt trt --max-batch 32 --batch-delay-ms 1 --delay-from arrival"; R=1000 ;;
  dlrm)     HA="--opt trt --max-batch 32 --batch-delay-ms 3 --delay-from arrival"; R=700 ;;
  bert)     HA="--opt trt --max-batch 8 --batch-delay-ms 1 --delay-from arrival"; R=30 ;;
  *) echo "unknown host $1"; exit 2 ;; esac; }
CUT_D=${CUT_D:-arows=16+mlp=4+voc=16+sync=tick+gq=1}      # how DSpark is cut; the default was tuned on an A100
drafter() { case $1 in      # final settings of each drafter: SETS0, GA = server options, GF = options of the uncut server, FULL = full setting. $2 = requests per batch
  dspark) SETS0="$SWEEP"; GF="--attn-grouped"; MB=$2; FULL="$CUT_D+shim=drive" ;;
  eagle3) SETS0="$SWEEP"; GF="--lean-extend"; MB=128; FULL="arows=16+voc=2+sync=tick+plan=1+shim=drive" ;;
  *) echo "unknown drafter $1"; exit 2 ;; esac; GA="--ctx $CTX --degrade adaptive --margin 1.3"; }
SWEEP="32 20 1;64 20 1;96 20 1;128 20 1;160 20 1;192 20 1;224 20 1;256 20 1"     # one batch per 20 ms (the deadline the target side gave), 32..256 requests
S2="128 20 1;256 20 1"; SL="64 20 1;128 20 1;192 20 1;256 20 1"     # fewer sizes in the side steps
loads() { L=; for n in $(seq "$3"); do L="$L open:$(($1 * n)):$2"; done; }
case ${1:-} in
check)
  ready; hostcfg resnet50; R0=$TAG-check; D=results/$R0/x-gate-maxb=64+$CUT_D+shim=drive/open-64-20
  [ -e "results/$R0" ] && { echo "results/$R0 exists; use another TAG"; exit 1; }
  ( for i in $(seq 900); do [ -e "$D/guest.out" ] && break; sleep 1; done; sleep 14
    "$VENV/bin/python" tools/shim_stat.py "$USER-gpu$GPU" 6 >"results/$R0/flag.txt" 2>&1 ) & w=$!
  DURATION=25 HOST=resnet50 HOST_ARGS="$HA" HOST_LOAD=rate:$R GUEST=dspark GUEST_SRV=draftsrv2.py GUEST_BATCH=64 GUEST_MAXB=64 DEADLINE=20 \
    GUEST_ARGS="--ctx 1024 --degrade adaptive --margin 1.3" GUEST_LOADS=open:64:20 RUN=$R0 bash run_colocate.sh solo-host "x:gate@maxb=64+$CUT_D+shim=drive"
  kill $w 2>/dev/null; cat "results/$R0/flag.txt"; "$VENV/bin/python" h100/summary.py check "results/$R0" ;;
table) "$VENV/bin/python" h100/summary.py table "$TAG" ;;
drafter)
  ready
  O=results/$TAG-drafter; mkdir -p "$O"; rc=0
  nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader >"$O/gpu.txt"
  for c in 1024 2048; do
    one() { n=$1; shift; CUDA_VISIBLE_DEVICES=$GPU taskset -c "$CPUS" "$VENV/bin/python" draftsrv2.py "$@" --ctx $c --max-batch 128 --buckets 64,128 \
            --piece-profile "$O/$n-$c.json" >"$O/$n-$c.log" 2>&1; e=$?; [ $e = 0 ] || rc=1; echo "== $n ctx $c (exit $e)"; grep -E "PIECES|Error|ERROR" "$O/$n-$c.log" | cut -c1-600; }
    one dspark-uncut  --drafter dspark
    one dspark-uncut-gq --drafter dspark --attn-grouped
    one dspark-cut    --drafter dspark --seg fine --fine-arows 16 --fine-mlp 4 --fine-vocab 16 --attn-grouped
    one dspark-cut32  --drafter dspark --seg fine --fine-arows 32 --fine-mlp 2 --fine-vocab 8 --attn-grouped
    one eagle3-uncut  --drafter eagle3
    one eagle3-uncut-lean --drafter eagle3 --lean-extend
    one eagle3-cut    --drafter eagle3 --seg fine --fine-arows 16 --fine-vocab 2
  done; exit $rc ;;
host)
  ready; rc=0
  for h in resnet50 dlrm bert; do hostcfg $h
    for x in 1 2; do
      HOST=$h HOST_ARGS="$HA" HOST_LOAD=rate:$((R * x)) GUEST=none RUN=$TAG-host-$h-x$x bash run_colocate.sh solo-host || rc=1; done; done; exit $rc ;;
share)
  h=${2:?host}; dr=${3:-dspark}; hostcfg "$h"; drafter "$dr" 64; ready; rc=0
  [ -n "${WIN:-}" ] && HA=${HA/--batch-delay-ms * --delay/--batch-delay-ms $WIN --delay}      # WIN, WAYS: set by the steps below
  IFS=';' read -ra sets <<<"${SETS:-$SETS0}"
  for s in "${sets[@]}"; do read -r b dl nmax <<<"$s"; drafter "$dr" "$b"; loads "$b" "$dl" "$nmax"; g="x:gate@maxb=$MB"
    case ${WAYS:-} in
      "") m=(mps "$g+coarse=1" "$g+$FULL") ;;
      caps) m=(mps-pct25 mps-pct50 mps-pct75) ;;
      full) m=("$g+$FULL") ;;
      spare) m=("$g+$FULL"); for M in $SPARE; do m+=("$g+$FULL+hsm=$M+patience=0+sat=1.1"); done ;;
      ablate) m=("$g+$FULL" "$g+arows=32+mlp=2+voc=8+sync=tick+gq=1+shim=drive" "$g+arows=8+mlp=8+voc=32+sync=tick+gq=1+injs=1+shim=drive"
                 "$g+arows=16+mlp=4+voc=16+sync=event+gq=1+shim=drive" "$g+$CUT_D+plan=1+shim=drive" "$g+$CUT_D") ;;
    esac
    HOST=$h HOST_ARGS="$HA" HOST_LOAD=rate:$((R * RATEX)) GUEST=$dr GUEST_SRV=draftsrv2.py GUEST_BATCH=$b GUEST_MAXB=$MB DEADLINE=$dl \
      GUEST_ARGS="$GA" GUEST_LOADS="$L" RUN=$TAG-share-$h-$dr-b$b-d$dl-c$CTX-x$RATEX${WIN:+-w$WIN}${WAYS:+-$WAYS}${SEED:+-s$SEED} \
      bash run_colocate.sh solo-host "${m[@]}" || rc=1
  done; exit $rc ;;
main) WAYS=full exec bash h100/first.sh share "${2:?host}" "${3:-dspark}" ;;
ablate) WAYS=ablate SETS=${SETS:-$S2} exec bash h100/first.sh share "${2:?host}" dspark ;;
spare)
  # M = compute units for the host; multiples of 8, which every split on H100 accepts. Needs driver >= 580 (CUDA 13 build); skipped otherwise.
  mkdir -p results
  SPARE=${SPARE:-$(CUDA_VISIBLE_DEVICES=$GPU "$VENV/bin/python" -c "
import torch, gctx
t = torch.cuda.get_device_properties(0).multi_processor_count; m = [t * 2 // 3 // 8 * 8, t * 4 // 5 // 8 * 8]
for x in m: gctx.enter(f'first:{x}'); gctx.enter(f'rest:{x}')
print('SPARE', *m)" 2>"results/$TAG-spare-check.log" | sed -n 's/^SPARE //p')}
  [ -n "$SPARE" ] || { echo "SKIPPED: this driver / PyTorch cannot split the compute units, see results/$TAG-spare-check.log"; exit 0; }
  export SPARE; WAYS=spare SETS=${SETS:-$S2} exec bash h100/first.sh share "${2:?host}" dspark ;;
window) rc=0; for x in "resnet50 0" "resnet50 0.5" "resnet50 2" "bert 0" "bert 2"; do read -r h w <<<"$x"
    WAYS=full WIN=$w SETS=${SETS:-$S2} bash h100/first.sh share "$h" || rc=1; done; exit $rc ;;
load) rc=0; IFS=';' read -ra lx <<<"${LOADS:-resnet50 1;resnet50 4;resnet50 6;dlrm 1;dlrm 4;dlrm 8;bert 1;bert 4;bert 8}"      # "<host> <multiple of the base rate>;..."
  for x in "${lx[@]}"; do read -r h r <<<"$x"
    WAYS=full RATEX=$r SETS=${SETS:-$SL} bash h100/first.sh share "$h" || rc=1; done; exit $rc ;;
alone)
  dr=${2:-dspark}; drafter "$dr" 64; ready; rc=0
  IFS=';' read -ra sets <<<"${SETS:-$SETS0;320 20 1;384 20 1;512 20 1}"     # alone: also larger batches, to find the dedicated card's limit
  for s in "${sets[@]}"; do read -r b dl nmax <<<"$s"; drafter "$dr" "$b"; loads "$b" "$dl" $((nmax > 1 ? nmax + 2 : 1))
    HOST=none GUEST=$dr GUEST_SRV=draftsrv2.py GUEST_BATCH=$b GUEST_MAXB=$MB DEADLINE=$dl GUEST_ARGS="$GA $GF" GUEST_LOADS="$L" \
      RUN=$TAG-alone-$dr-b$b-d$dl-c$CTX bash run_colocate.sh solo-guest || rc=1
  done; exit $rc ;;
caps) WAYS=caps SETS=${SETS:-$S2} exec bash h100/first.sh share resnet50 "${2:-dspark}" ;;
a100)
  case ${2:-dspark} in dspark) S="64 50 6" ;; *) S="128 50 8" ;; esac
  CTX=2048 RATEX=1 SETS=$S exec bash h100/first.sh share resnet50 "${2:-dspark}" ;;
all)
  one=(check drafter host "main resnet50" alone); two=("main dlrm" "main bert" load)      # not here: share, caps, ablate, spare, window
  case ${2:-} in "") steps=("${one[@]}" "${two[@]}") ;; 1/2) steps=("${one[@]}") ;; 2/2) steps=("${two[@]}") ;; *) echo "all [1/2 | 2/2]"; exit 2 ;; esac
  O=results/$TAG-steps; mkdir -p "$O"; bad=
  if [ "${2:-}" = 2/2 ]; then echo "waiting for the check on the other card"
    for i in $(seq 2400); do [ -e "$O/check.done" ] || [ -e "$O/check.failed" ] && break; sleep 1; done
    [ -e "$O/check.done" ] || { echo "No successful check (40 min). Not starting."; exit 1; }; fi
  rm -f "$O/cpus-gpu$GPU"
  AVOID=$(cat "$O"/cpus-gpu* 2>/dev/null | paste -sd, -); export AVOID      # cores of the run on the other card
  ready; echo "$CPUS" >"$O/cpus-gpu$GPU"; trap 'rm -f "$O/cpus-gpu$GPU"' EXIT
  for st in "${steps[@]}"; do
    f=$O/${st// /-}; [ -e "$f.done" ] && { echo "### $st: done before"; continue; }
    echo "### $st  ($(date +%T))"; rm -f "$f.failed"
    if bash h100/first.sh $st 2>&1 | tee "$f.log"; then touch "$f.done"; else
      bad="$bad [$st]"; touch "$f.failed"; echo "### $st FAILED, see $f.log"
      [ "$st" = check ] && { echo "The check failed: not going on. Fix the cause, remove results/$TAG-check, run 'all' again."; exit 1; }; fi
  done
  bash h100/first.sh table | tee "$O/table.md"
  for st in "${one[@]}" "${two[@]}"; do [ -e "$O/${st// /-}.done" ] || [ -e "$O/${st// /-}.failed" ] || { echo "### this card is finished, the other one is still at work; run 'table' and 'pack' when it is done"; break; }; done
  bash h100/first.sh pack
  [ -z "$bad" ] && echo "### ALL STEPS DONE" || { echo "### FAILED:$bad. Run the same command again to repeat only these."; exit 1; } ;;
pack)
  find results/"$TAG"-* -type f \( ! -name '*.jsonl.gz' -o -path '*/solo-host/*' \) | tar czf h100-results.tgz -T - && ls -lh h100-results.tgz ;;
*) sed -n 2,23p "$0"; exit 2 ;;
esac
