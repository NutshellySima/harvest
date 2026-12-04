#!/usr/bin/env bash
# Colocate a non-LLM inference host and a drafter guest on ONE GPU and measure both sides.
#
#   GPU=0 HOST=resnet50 HOST_LOAD=rate:40 GUEST=eagle3 GUEST_LOADS="open:32:50 open:64:50" \
#     bash run_colocate.sh solo-host solo-guest timeslice mps mps-pct50
#
# HOST       resnet50 | dlrm | bert | none                      (hostsvc.py)
# HOST_LOAD  rate:<req/s> | burst:<HI>,<LO>,<ON_S>,<OFF_S>     (hostload.py, open-loop Poisson)
# GUEST      eagle3 | dspark | qwen06b | none                   (server script: $GUEST_SRV, default draftsrv.py)
# FAULT=<kill|term|stop|oom|cudaerr>@<seconds into the measured part>: inject that fault into the drafter server
# GUEST_LOADS space-separated list, each open:<N streams>:<period ms> or closed:<concurrency>, or hold (servers and
#            host load only, for an external multi-card client; with SEG_START_AT=<epoch s> the segment starts then), or
#            search:<period ms>:<step>:<max N> = binary search (grid step, 2*step, ..., max) for the largest N whose
#            drafter misses stay < 1 %, once per host SLO level (host p99 <= 1.1x / 1.5x / 2x the solo-host p99 of
#            this RUN or $SOLO_REF, and <= the MLPerf bound). Writes <mode>/capacity.txt.
# modes      solo-host solo-guest mps-solo-host (host alone under MPS) timeslice mps mps-pct<N> (N = guest CUDA_MPS_ACTIVE_THREAD_PERCENTAGE)
#            x:<name>[@<param>]  plug-in mechanism: sources mech/<name>/mode.sh with $1=<param> (may be empty).
#              mode.sh may set HOST_WRAP / GUEST_WRAP (command prefix), HOST_ENV / GUEST_ENV ("K=V K=V"),
#              HOST_ARGS_X / GUEST_ARGS_X (extra server args), NEED_MPS=1, and define mech_start / mech_stop
#              (called before the servers start / after they are torn down). The mode dir name is the mode string
#              with ':' and '@' replaced by '-'.
# Results: results/<RUN>/<mode>/<segment>/{host,guest}.jsonl(.summary.json), gpu.csv, meta.json
# Each run is pinned to the CPU slot of its GPU (CPUS) so parallel runs on other GPUs do not share cores.
set -euo pipefail
source "$(dirname "$0")/env.sh"; cd "$KIT_DIR"
GPU=${GPU:-0}
HOST=${HOST:-resnet50}; HOST_LOAD=${HOST_LOAD:-rate:20}; HOST_ARGS=${HOST_ARGS:-}
GUEST=${GUEST:-eagle3}; GUEST_LOADS=${GUEST_LOADS:-open:32:50}; GUEST_ARGS=${GUEST_ARGS:-}
GUEST_SRV=${GUEST_SRV:-draftsrv.py}     # draftsrv.py = all-or-nothing rounds; draftsrv2.py = segmented, degrading
DEADLINE=${DEADLINE:-50}
DURATION=${DURATION:-120}; WARMUP=${WARMUP:-10}
HOST_PORT=${HOST_PORT:-$((31000 + 10 * GPU))}; GUEST_PORT=${GUEST_PORT:-$((32000 + 10 * GPU))}
RUN=${RUN:-$(date +%m%d-%H%M%S)-$HOST-$GUEST-g$GPU}; OUT=$KIT_DIR/results/$RUN
MODES=("$@"); [ ${#MODES[@]} -gt 0 ] || MODES=(solo-host solo-guest timeslice mps mps-pct50)
PY=$VENV/bin/python
case "$GUEST" in qwen06b) GMB=64 ;; *) GMB=256 ;; esac
GUEST_MAXB=${GUEST_MAXB:-$GMB}
GUEST_MAXB0=$GUEST_MAXB

# CPU slot of this run. Set CPUS yourself (h100/pick_cpus.py prints one); the default, every CPU, is only fit for a first try.
if [ -z "${CPUS:-}" ]; then
  CPUS=$(seq -s, 0 $(( $(nproc) - 1 )))
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PIN="taskset -c $CPUS"
# Inside the slot every role gets its own physical core(s) so that the two busy-polling servers, the load
# generators and the MPS daemon never share a core or a hyperthread pair (the hosts are CPU-launch-bound, so a
# shared hyperthread would show up as "interference"). Slot lists are "<6 cores>,<their 6 HT siblings>".
IFS=, read -ra _c <<<"$CPUS"; _h=$(( ${#_c[@]} / 2 ))
if [ "${#_c[@]}" -ge 12 ] && [ "${STRICT_PIN:-1}" = 1 ]; then
  PIN_HS="taskset -c ${_c[0]},${_c[$_h]}"; PIN_GS="taskset -c ${_c[1]},${_c[$((_h+1))]}"
  PIN_HL="taskset -c ${_c[2]},${_c[$((_h+2))]}"; PIN_GL="taskset -c ${_c[3]},${_c[$((_h+3))]}"
  PIN_MISC="taskset -c ${_c[4]},${_c[5]},${_c[$((_h+4))]},${_c[$((_h+5))]}"
else
  PIN_HS=$PIN; PIN_GS=$PIN; PIN_HL=$PIN; PIN_GL=$PIN; PIN_MISC=$PIN
fi

UUID=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
GPUNAME=$(nvidia-smi -i "$GPU" --query-gpu=name --format=csv,noheader)
others_on_gpu() {
  nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | while read -r p; do
    [ -n "$p" ] && ps -o user= -p "$p" 2>/dev/null; done | grep -vx "$USER" | sort -u | tr '\n' ' ' || true
}
o=$(others_on_gpu)
if [ -n "${o// /}" ] && [ "${FORCE:-0}" != 1 ]; then echo "GPU $GPU is in use by: $o-- refusing"; exit 1; fi

PGIDS=(); MPS_ON=0
# Teardown: graceful is the default; KIT_TEARDOWN=legacy restores "SIGTERM to all, SIGKILL 2 s later".
: "${KIT_TEARDOWN:=graceful}"
[ "$KIT_TEARDOWN" = graceful ] && export KIT_GRACEFUL=1      # the drafter server installs its SIGTERM handler
HOST_WRAP0=${HOST_WRAP-}; GUEST_WRAP0=${GUEST_WRAP-}; HOST_ENV0=${HOST_ENV-}; GUEST_ENV0=${GUEST_ENV-}
MPS_DIR=/tmp/mps-$USER-gpu$GPU
start_mps() {
  export CUDA_MPS_PIPE_DIRECTORY=$MPS_DIR/pipe CUDA_MPS_LOG_DIRECTORY=$MPS_DIR/log
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  CUDA_VISIBLE_DEVICES=$UUID $PIN_MISC nvidia-cuda-mps-control -d; MPS_ON=1
}
stop_mps() {
  [ "$MPS_ON" = 1 ] || return 0
  echo quit | nvidia-cuda-mps-control || true
  sleep 1; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; MPS_ON=0
}
start_server() {  # name port logfile cmd...   (runs in its own process group)
  local name=$1 port=$2 log=$3; shift 3
  local pin=$PIN_HS; [ "$name" = guest ] && pin=$PIN_GS
  setsid env CUDA_VISIBLE_DEVICES="$UUID" $pin "$@" >"$log" 2>&1 &
  local pid=$!; PGIDS+=("$pid")
  [ "$name" = guest ] && GUEST_PID=$pid
  if ! $PY hostload.py --port "$port" --ping --wait 900; then
    echo "!! $name not ready"; tail -20 "$log"; return 1; fi
  kill -0 "$pid" 2>/dev/null || { echo "!! $name died"; tail -20 "$log"; return 1; }
}
teardown() {
  if [ "${KIT_TEARDOWN:-graceful}" = graceful ]; then
    # the drafter goes first and gets time to stop submitting and release its context
    # while the host is still being served; then the others. SIGKILL only if a group is still alive after 10 s, and say so.
    local i alive
    if [ -n "${GUEST_PID:-}" ] && kill -0 "$GUEST_PID" 2>/dev/null; then
      kill -TERM -- "-$GUEST_PID" 2>/dev/null || true
      for i in $(seq 100); do kill -0 "$GUEST_PID" 2>/dev/null || break; sleep 0.1; done
    fi
    GUEST_PID=
    for g in "${PGIDS[@]:-}"; do [ -n "$g" ] && kill -TERM -- "-$g" 2>/dev/null || true; done
    for i in $(seq 100); do
      alive=0; for g in "${PGIDS[@]:-}"; do [ -n "$g" ] && kill -0 -- "-$g" 2>/dev/null && alive=1; done
      [ "$alive" = 0 ] && break; sleep 0.1
    done
    for g in "${PGIDS[@]:-}"; do
      if [ -n "$g" ] && kill -0 -- "-$g" 2>/dev/null; then echo "!! teardown: group $g still alive after 10 s, SIGKILL"; kill -KILL -- "-$g" 2>/dev/null || true; fi
    done
  else
  for g in "${PGIDS[@]:-}"; do [ -n "$g" ] && kill -TERM -- "-$g" 2>/dev/null || true; done
  sleep 2
  for g in "${PGIDS[@]:-}"; do [ -n "$g" ] && kill -KILL -- "-$g" 2>/dev/null || true; done
  fi
  PGIDS=()
  if declare -F mech_stop >/dev/null; then mech_stop || true; fi
  unset -f mech_start mech_stop 2>/dev/null || true
  stop_mps
}
trap teardown EXIT

host_load() {  # outdir
  local a
  case "$HOST_LOAD" in rate:*) a=(--rate "${HOST_LOAD#rate:}") ;; burst:*) a=(--burst "${HOST_LOAD#burst:}") ;;
    closed:*) a=(--closed "${HOST_LOAD#closed:}") ;;      # throughput hosts (training, offline batch): always busy
    *) echo "bad HOST_LOAD"; exit 2 ;; esac
  $PIN_HL $PY hostload.py --port "$HOST_PORT" "${a[@]}" ${HOST_LOAD_ARGS:-} --duration "$DURATION" --warmup "$WARMUP" \
    --model "$HOST" --out "$1/host.jsonl"
}
guest_load() {  # outdir load
  local a
  IFS=: read -r kind x y <<<"$2"
  if [ "$kind" = hold ]; then      # servers and host load only; an external client drives the guest
    sleep "$(( ${DURATION%.*} + ${WARMUP%.*} + 2 ))"; return 0
  fi
  case "$kind" in
    open) a=(--mode open --streams "$x" --period-ms "$y")
      # GUEST_BATCH=B: the draft requests arrive as whole batches of B (one batch per target model and period, all
      # B at the same instant; the batches of different targets have random phases) instead of one by one
      [ -n "${GUEST_BATCH:-}" ] && a+=(--groups "$(( x / GUEST_BATCH ))")
      # GUEST_FRAG=1 (default off): whole batches of GUEST_BATCH plus one smaller last batch, instead of x / GUEST_BATCH even groups
      [ -n "${GUEST_BATCH:-}" ] && [ "${GUEST_FRAG:-0}" = 1 ] && a+=(--group-size "$GUEST_BATCH")
      ;;
    openx)      # openx:<N>:<P>:<forced fallback level>:<max tokens per round>  (profiling the host table)
      IFS=: read -r _ x y lv ku <<<"$2"
      $PY gate.py force "$USER-gpu$GPU" "$lv"
      a=(--mode open --streams "$x" --period-ms "$y"); [ "${ku:-0}" != 0 ] && a+=(--max-units "$ku")
      [ -n "${GUEST_BATCH:-}" ] && a+=(--groups "$(( x / GUEST_BATCH ))") ;;
    closed) a=(--mode closed --concurrency "$x") ;;
    *) echo "bad guest load $2"; exit 2 ;;
  esac
  $PIN_GL $PY drafter_bench.py --port "$GUEST_PORT" "${a[@]}" ${GUEST_LOAD_ARGS:-} --deadline-ms "$DEADLINE" \
    --duration "$DURATION" --warmup "$WARMUP" --model "$GUEST" --out "$1/guest.jsonl"
}

run_segment() {  # <guest load: open:N:P | closed:C | none>; runs one measured segment in $d, sets SEG
  local gl=$1
  s=$d/${gl//:/-}; mkdir -p "$s"
  $PIN_MISC nvidia-smi -i "$GPU" --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm \
    --format=csv,noheader,nounits -lms 200 >"$s/gpu.csv" & smi=$!
  pids=()
  if [ -n "${SEG_START_AT:-}" ]; then            # start the segment at a wall-clock instant (multi-card runs)
    $PY -c "import time,sys; time.sleep(max(0.0, float(sys.argv[1]) - time.time()))" "$SEG_START_AT"
  fi
  if [ -n "${FAULT:-}" ] && [ -n "${GUEST_PID:-}" ]; then   # fault injection into the drafter server
    ( fk=${FAULT%@*}; sleep "$(( ${WARMUP%.*} + ${FAULT#*@} ))"
      echo "$(date +%s.%N) fault $fk -> pid $GUEST_PID" >"$s/fault.txt"
      case $fk in
        kill) kill -KILL "$GUEST_PID" ;;
        term) kill -TERM "$GUEST_PID" ;;
        stop) kill -STOP "$GUEST_PID"; sleep "${FAULT_HOLD:-15}"; kill -CONT "$GUEST_PID" ;;
        oom)  kill -USR1 "$GUEST_PID" ;;       # drafter allocates GPU memory until it fails, holds it, then frees it
        cudaerr) kill -USR2 "$GUEST_PID" ;;    # drafter triggers a device-side CUDA error
      esac ) &
  fi
  date +%s.%N >"$s/t_start"
  [ $want_host = 1 ]  && { host_load "$s" >"$s/host.out" 2>&1 & pids+=($!); }
  [ $want_guest = 1 ] && { guest_load "$s" "$gl" >"$s/guest.out" 2>&1 & pids+=($!); }
  wait "${pids[@]}"; kill "$smi" 2>/dev/null || true
  date +%s.%N >"$s/t_end"
  gzip -f "$s"/*.jsonl 2>/dev/null || true
  o=$(others_on_gpu)
  printf '{"mode":"%s","host":"%s","host_load":"%s","guest":"%s","guest_load":"%s","guest_args":"%s","guest_srv":"%s","host_args":"%s","gpu":"%s","gpu_idx":%s,"machine":"%s","cpus":"%s","strict_pin":"%s","duration":%s,"warmup":%s,"deadline_ms":%s,"contaminated_by":"%s","end":"%s","guest_maxb":"%s","guest_batch":"%s"}\n' \
    "$mode" "$HOST" "$HOST_LOAD" "$GUEST" "$gl" "$GUEST_ARGS" "$GUEST_SRV" "$HOST_ARGS" "$GPUNAME" "$GPU" "$(hostname)" "$CPUS" "${STRICT_PIN:-1}" \
    "$DURATION" "$WARMUP" "$DEADLINE" "$o" "$(date -Is)" "$GUEST_MAXB" "${GUEST_BATCH:-}" >"$s/meta.json"
  if [ -n "${o// /}" ]; then echo "!! contaminated: $o"; fi
  echo "  $gl: host $(grep -o '"e2e_p99_ms": [0-9.]*' "$s/host.out" 2>/dev/null | head -1)  guest $(grep -o '"e2e_p99_ms": [0-9.]*\|"miss_frac": [0-9.]*' "$s/guest.out" 2>/dev/null | tr '\n' ' ')"
  SEG=$s
}

mkdir -p "$OUT"
for mode in "${MODES[@]}"; do
  echo "=== $mode -> $OUT/$mode  ($(date +%T))"
  want_host=1; want_guest=1; gpct=100
  HOST_WRAP=${HOST_WRAP0-}; GUEST_WRAP=${GUEST_WRAP0-}; HOST_ENV=${HOST_ENV0-}; GUEST_ENV=${GUEST_ENV0-}
  HOST_ARGS_X=; GUEST_ARGS_X=; NEED_MPS=0; GUEST_MAXB=$GUEST_MAXB0
  [ "$HOST" = none ] && want_host=0; [ "$GUEST" = none ] && want_guest=0
  case "$mode" in
    solo-host)  want_guest=0 ;;
    mps-solo-host) want_guest=0; start_mps ;;      # control: the host alone, but as an MPS client
    solo-guest) want_host=0 ;;
    timeslice)  ;;
    mps)        start_mps ;;
    mps-pct*)   start_mps; gpct=${mode#mps-pct} ;;
    x:*)        x=${mode#x:}; xn=${x%%@*}; xp=; [ "$x" != "$xn" ] && xp=${x#*@}
                [ -f "mech/$xn/mode.sh" ] || { echo "no mech/$xn/mode.sh"; exit 2; }
                source "mech/$xn/mode.sh" "$xp"
                [ "$NEED_MPS" = 1 ] && start_mps
                if declare -F mech_start >/dev/null; then mech_start; fi ;;
    *) echo "unknown mode $mode"; exit 2 ;;
  esac
  mdir=${mode//:/-}; mdir=${mdir//@/-}
  d=$OUT/$mdir; mkdir -p "$d"
  [ $want_host = 1 ] && start_server host "$HOST_PORT" "$d/host.server.log" env ${HOST_ENV:-} ${HOST_WRAP:-} \
    $PY hostsvc.py --model "$HOST" --port "$HOST_PORT" $HOST_ARGS $HOST_ARGS_X
  [ $want_guest = 1 ] && start_server guest "$GUEST_PORT" "$d/guest.server.log" \
    env CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$gpct ${GUEST_ENV:-} ${GUEST_WRAP:-} \
    $PY "$GUEST_SRV" --drafter "$GUEST" --port "$GUEST_PORT" --max-batch "$GUEST_MAXB" $GUEST_ARGS $GUEST_ARGS_X
  loads=($GUEST_LOADS); [ $want_guest = 0 ] && loads=(none)
  for gl in "${loads[@]}"; do
    case "$gl" in
      search:*)   # search:<period ms>:<step>:<max N>
        # Largest N on the grid that passes, for every host SLO level (tightest first: 1.1x / 1.5x / 2x solo p99
        # and the MLPerf bound, sorted by their value in ms so the levels are nested). Probes are cached, a level
        # starts from the previous level's capacity, and an N that failed on drafter misses caps all levels.
        IFS=: read -r _ sp sstep smax <<<"$gl"
        solo=${SOLO_REF:-$OUT/solo-host/none}
        if [ $want_host = 1 ]; then levels=$($PY segcheck.py --bounds "$solo" "$HOST"); else levels="none:0"; fi
        lo=0; gmax=$(( smax / sstep ))
        for lb in $levels; do
          label=${lb%%:*}; bnd=${lb##*:}
          sa=$(( lo + 1 )); sb=$gmax; best=$lo
          while [ $sa -le $sb ]; do
            sm=$(( (sa + sb) / 2 )); n=$(( sm * sstep )); SEG=$d/open-$n-$sp
            [ -f "$SEG/meta.json" ] || run_segment "open:$n:$sp"
            rc=0
            if [ $want_host = 1 ]; then $PY segcheck.py "$SEG" "$solo" --bound-ms "$bnd" >"$SEG/check-$label.txt" || rc=$?
            else $PY segcheck.py "$SEG" >"$SEG/check-$label.txt" || rc=$?; fi
            echo "    search P=$sp [$label] N=$n: $(cat "$SEG/check-$label.txt")"
            if [ $rc = 0 ]; then best=$sm; sa=$(( sm + 1 ))
            else sb=$(( sm - 1 )); [ $rc = 2 ] && gmax=$(( sm - 1 )); fi
          done
          echo "  capacity @${sp}ms [host p99 <= $label = ${bnd} ms] = $(( best * sstep )) streams (step $sstep, max $smax)" | tee -a "$d/capacity.txt"
          lo=$best
        done ;;
      *) run_segment "$gl" ;;
    esac
  done
  teardown
done
$PY report.py "$OUT" || true
