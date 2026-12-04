#!/usr/bin/env bash
# First round on an H100. Every phase writes new directories under results/<TAG>-*; nothing outside this directory is written except the
# private MPS directory /tmp/mps-$USER-gpu$GPU and one small file in /dev/shm (both per GPU).
#   bash h100/first.sh check            one short shared run: is the whole pipeline alive, does the host's flag work? (~5 min, run it first)
#   bash h100/first.sh drafter          drafters alone: round time and longest piece, 1K and 2K context, uncut and final cut   (~10 min)
#   bash h100/first.sh host             hosts alone at 1x and 2x the A100 request rates                                        (~15 min)
#   bash h100/first.sh share <host>     DSpark next to resnet50 | dlrm | bert: 64 requests / 27 ms and 128 / 48 ms, three ways of sharing (~45 min each)
#   bash h100/first.sh table            all results so far as tables
# TAG=<name> result prefix (h1), DUR=<s> measured seconds (60), RATEX=<n> request-rate multiplier in "share" (2), GPU (0), SEED,
# CPUS="<6 cores>,<their 6 hyperthread siblings>" (default: chosen by h100/pick_cpus.py), SETS="<requests> <deadline ms> <max batches>;..." for "share".
set -uo pipefail
cd "$(dirname "$0")/.."; export USER=${USER:-$(id -un)}; source env.sh
export GPU=${GPU:-0} DURATION=${DUR:-60}; TAG=${TAG:-h1}; RATEX=${RATEX:-2}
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
CUT_D="arows=16+mlp=4+voc=16+sync=tick+gq=1"
case ${1:-} in
check)
  ready; hostcfg resnet50; R0=$TAG-check; D=results/$R0/x-gate-maxb=64+$CUT_D+shim=drive/open-64-27
  [ -e "results/$R0" ] && { echo "results/$R0 exists; use another TAG"; exit 1; }
  ( for i in $(seq 900); do [ -e "$D/guest.out" ] && break; sleep 1; done; sleep 14
    "$VENV/bin/python" tools/shim_stat.py "$USER-gpu$GPU" 6 >"results/$R0/flag.txt" 2>&1 ) & w=$!
  DURATION=25 HOST=resnet50 HOST_ARGS="$HA" HOST_LOAD=rate:$R GUEST=dspark GUEST_SRV=draftsrv2.py GUEST_BATCH=64 GUEST_MAXB=64 DEADLINE=27 \
    GUEST_ARGS="--ctx 1024 --degrade adaptive --margin 1.3" GUEST_LOADS=open:64:27 RUN=$R0 bash run_colocate.sh solo-host "x:gate@maxb=64+$CUT_D+shim=drive"
  kill $w 2>/dev/null; cat "results/$R0/flag.txt"; "$VENV/bin/python" h100/summary.py check "results/$R0" ;;
table) "$VENV/bin/python" h100/summary.py table "$TAG" ;;
drafter)
  ready
  O=results/$TAG-drafter; mkdir -p "$O"
  nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader >"$O/gpu.txt"
  for c in 1024 2048; do
    one() { n=$1; shift; CUDA_VISIBLE_DEVICES=$GPU "$VENV/bin/python" draftsrv2.py "$@" --ctx $c --max-batch 128 --buckets 64,128 \
            --piece-profile "$O/$n-$c.json" >"$O/$n-$c.log" 2>&1; echo "== $n ctx $c (exit $?)"; grep -E "PIECES|Error|ERROR" "$O/$n-$c.log" | cut -c1-600; }
    one dspark-uncut  --drafter dspark
    one dspark-uncut-gq --drafter dspark --attn-grouped
    one dspark-cut    --drafter dspark --seg fine --fine-arows 16 --fine-mlp 4 --fine-vocab 16 --attn-grouped
    one dspark-cut32  --drafter dspark --seg fine --fine-arows 32 --fine-mlp 2 --fine-vocab 8 --attn-grouped
    one eagle3-uncut  --drafter eagle3
    one eagle3-cut    --drafter eagle3 --seg fine --fine-arows 16 --fine-vocab 2
  done ;;
host)
  ready
  for h in resnet50 dlrm bert; do hostcfg $h
    for x in 1 2; do
      HOST=$h HOST_ARGS="$HA" HOST_LOAD=rate:$((R * x)) GUEST=none RUN=$TAG-host-$h-x$x bash run_colocate.sh solo-host; done; done ;;
share)
  h=${2:?host}; hostcfg "$h"; ready
  IFS=';' read -ra sets <<<"${SETS:-64 27 4;128 48 4}"
  for s in "${sets[@]}"; do read -r b dl nmax <<<"$s"
    L=; for n in $(seq "$nmax"); do L="$L open:$((b * n)):$dl"; done
    HOST=$h HOST_ARGS="$HA" HOST_LOAD=rate:$((R * RATEX)) GUEST=dspark GUEST_SRV=draftsrv2.py GUEST_BATCH=$b GUEST_MAXB=$b DEADLINE=$dl \
      GUEST_ARGS="--ctx 1024 --degrade adaptive --margin 1.3" GUEST_LOADS="$L" RUN=$TAG-share-$h-b$b${SEED:+-s$SEED} \
      bash run_colocate.sh solo-host mps "x:gate@maxb=$b+coarse=1" "x:gate@maxb=$b+$CUT_D+shim=drive"
  done ;;
*) sed -n 2,11p "$0"; exit 2 ;;
esac
