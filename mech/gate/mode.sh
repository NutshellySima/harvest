# x:gate[@<opts>]  host-signalled yielding under MPS (needs GUEST_SRV=draftsrv2.py and an EAGLE-3 drafter).
# The host publishes "I have work" (KIT_GATE_KEY, gate.py); the drafter runs each step as three short CUDA graphs
# and does not start the next one while the flag is set. The drafter is NOT capped to a subset of SMs by default:
# it has the whole GPU whenever the host is idle. Category: host provides information.
# <opts> ('+'-separated): pct=<N> additionally caps the drafter's SMs; lazy=1 adds --lazy; coarse=1 gates between
# whole steps instead of the four pieces; maxb=<N> caps the drafter batch size (shorter segments);
# fb=<SMs> gives the drafter a small fallback partition to keep running on when the host stays busy longer than
# patience=<ms> (default 3): the host keeps absolute priority on the rest, the drafter is not starved.
# fb=<a>-<b>-<c> builds several fallback partitions; fbmap=<signal>:<thr>=<SMs>-<thr>=<SMs>... picks one from the
# host's published load (signal = duty | batch | viol | queue | busy | busymax; see gate.py; busytau=<s> sets the horizon of busy), e.g. fb=14-28+fbmap=duty:0.9=14-0=28. slo=<ms> makes the host publish its share of requests over that latency.
pct=; lazy=0; coarse=0; maxb=; fb=; patience=3; fbmap=; slo=; busytau=; busytauf=; hold=; slack=; table=; tmargin=; rows=; lpp=; notice=; nguard=; sub=; ilead=; ctx=; voc=; adapt=; after=; hsm=; hsmk=; hmask=; hconn=; hfree=0; sat=; fbcoarse=; align=; sync=; arows=; shim=; mlp=; plan=; nomps=; tslice=; fbdeny=; auto=; fbk=; fbfrac=; fbbudget=; fbbper=; grace=; lead= prio=; tier=; gq=; injs=; torder=; tguard=; tquiet=; thold=
IFS=+ read -ra _kv <<<"${1:-}"
for kv in "${_kv[@]}"; do [ -n "$kv" ] && eval "${kv%%=*}='${kv#*=}'"; done
NEED_MPS=1
HOST_ENV="KIT_GATE_KEY=$USER-gpu$GPU"
GUEST_ENV="KIT_GATE_KEY=$USER-gpu$GPU"
[ -n "$pct" ] && GUEST_ENV="$GUEST_ENV CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=$pct"
GUEST_ARGS_X="--gate"
[ "$coarse" = 1 ] || GUEST_ARGS_X="$GUEST_ARGS_X --seg fine"
[ "$lazy" = 1 ] && GUEST_ARGS_X="$GUEST_ARGS_X --lazy"
[ -n "$fb" ] && { GUEST_ENV="$GUEST_ENV KIT_GATE_FALLBACK_SMS=${fb//-/,}"; GUEST_ARGS_X="$GUEST_ARGS_X --gate-patience-ms $patience"; }
[ -n "$fbmap" ] && GUEST_ENV="$GUEST_ENV KIT_GATE_FB_MAP=${fbmap//-/,}"
# fbk=<lo>:<hi>[:<period s>] (default off): slow feedback on the host's latency slack; the drafter pauses longer
# after each piece while the slack is below <lo> and shorter while it is above <hi>. Without slo= the defended latency is
# 1.10 x the host's p99 alone (from $SOLO_REF or this run's solo-host segment).
if [ -n "$fbk" ]; then
  if [ -z "$slo" ]; then
    slo=$($PY -c "import json,sys; print('%.4f' % (1.10 * json.load(open(sys.argv[1]))['e2e_p99_ms']))" "${SOLO_REF:-$OUT/solo-host/none}/host.jsonl.summary.json" 2>/dev/null)
  fi
  GUEST_ENV="$GUEST_ENV KIT_GATE_FEEDBACK=$fbk"
fi
# fbfrac=<percent 0-100> / fbbudget=<ratio> (with hsm= or hsmk=; both default off; draftsrv2.py FracRelease / FracBudget):
# while the host is busy release only <percent> % of the piece time that would retreat onto the fall-back partition,
# cheapest kinds first (attention, then MLP, then the vocabulary projection); the rest waits for the flag as at level 2.
# 100 = plain level 3, 0 = level 2 with the partition built but unused. fbbudget=<ratio>: the fraction follows the host's
# recent p99 (AIMD every fbbper=<s> seconds, default 2) to stay <= <ratio> x its p99 alone; with fbfrac= as well, fbfrac
# is the start and the ceiling. The host publishes its p99 only with KIT_SLO_MS, so fbbudget= sets slo= (= <ratio> x the
# server-side p99 alone) unless slo= is given; the drafter gets that p99 alone as KIT_GATE_FB_SOLO_MS. The p99 alone is
# taken SERVER SIDE (queue + service, what the host publishes) from the solo-host segment's host.jsonl(.gz), after its
# warm-up; if that file is missing, from its summary (queue p99 + service p99, an approximation, with a warning).
if [ -n "$fbfrac$fbbudget" ] && [ -z "$hsm$hsmk" ]; then echo "gate: fbfrac= / fbbudget= need hsm= or hsmk="; exit 2; fi
if [ -n "$fbfrac" ]; then
  [[ "$fbfrac" =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v p="$fbfrac" 'BEGIN{exit !(p >= 0 && p <= 100)}' \
    || { echo "gate: fbfrac=<percent> must be a number in 0..100"; exit 2; }
  GUEST_ENV="$GUEST_ENV KIT_GATE_FB_FRAC=$(awk -v p="$fbfrac" 'BEGIN{printf "%.4f", p / 100}')"
fi
if [ -n "$fbbudget" ]; then
  [[ "$fbbudget" =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v r="$fbbudget" 'BEGIN{exit !(r >= 1)}' \
    || { echo "gate: fbbudget=<ratio> must be a number >= 1 (e.g. 1.05)"; exit 2; }
  _sref=${SOLO_REF:-$OUT/solo-host/none}
  _ssrv=$($PY - "$_sref" <<'PYEOF'
import gzip, json, os, sys
d = sys.argv[1]
warm = 10.0
try:
    warm = float(json.load(open(os.path.join(d, "meta.json"))).get("warmup", 10))
except Exception:
    pass
for fn in ("host.jsonl", "host.jsonl.gz"):
    p = os.path.join(d, fn)
    if os.path.exists(p):
        op = gzip.open if fn.endswith(".gz") else open
        xs = []
        with op(p, "rt") as f:
            for ln in f:
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                if r.get("ok") and r.get("sched", 0) >= warm and "queue_ms" in r:
                    xs.append(r["queue_ms"] + r["svc_ms"])
        if len(xs) >= 200:
            xs.sort()
            print("%.4f jsonl %d" % (xs[int(0.99 * len(xs))], len(xs)))
            sys.exit(0)
try:
    s = json.load(open(os.path.join(d, "host.jsonl.summary.json")))
    print("%.4f summary %d" % (s["queue_p99_ms"] + s["svc_p99_ms"], s.get("n_ok", 0)))
except Exception:
    print("0 none 0")
PYEOF
)
  read -r _ssolo _ssrc _sn <<<"$_ssrv"
  if [ "$_ssrc" = none ] || [ -z "$_ssolo" ]; then
    echo "gate: fbbudget= needs the host's p99 alone: no solo-host segment at $_sref (run solo-host first or set SOLO_REF)"; exit 2
  fi
  [ "$_ssrc" = summary ] && echo "  WARN fbbudget: no host.jsonl in $_sref; p99 alone approximated by queue p99 + service p99 = $_ssolo ms"
  echo "  fbbudget: host p99 alone (server side, $_ssrc, $_sn requests) = $_ssolo ms, budget ${fbbudget}x"
  [ -z "$slo" ] && slo=$(awk -v r="$fbbudget" -v s="$_ssolo" 'BEGIN{printf "%.4f", r * s}')
  GUEST_ENV="$GUEST_ENV KIT_GATE_FB_BUDGET=$fbbudget KIT_GATE_FB_SOLO_MS=$_ssolo${fbbper:+ KIT_GATE_FB_BUDGET_PERIOD=$fbbper}"
fi
[ -n "$slo" ] && HOST_ENV="$HOST_ENV KIT_SLO_MS=$slo"
[ -n "$busytau" ] && GUEST_ENV="$GUEST_ENV KIT_GATE_BUSY_TAU=$busytau"
[ -n "$busytauf" ] && GUEST_ENV="$GUEST_ENV KIT_GATE_BUSY_TAUF=$busytauf"
# slack=<lo>:<hi>:<cool s> (needs slo=<ms> and several fb sizes): control loop on the host's latency slack
[ -n "$slack" ] && GUEST_ENV="$GUEST_ENV KIT_GATE_SLACK=$slack"
# table=<name> (needs slo=<defended latency ms>, and hosttable.py with its tables, which are not published): pick the operating point from profiles/hosttable/<name>.json by the
# front end's request rate; tmargin=<fraction> is the safety margin (default 0.1)
[ -n "$table" ] && GUEST_ENV="$GUEST_ENV KIT_GATE_TABLE=profiles/hosttable/$table.json${tmargin:+ KIT_GATE_TABLE_MARGIN=$tmargin}"
[ -n "$hold" ] && GUEST_ENV="$GUEST_ENV KIT_GATE_FB_HOLD=$hold"      # hold=<busy share>:<seconds>, e.g. 0.97:15
# rows=<R>: cut the long pieces of a step (attention, lm_head) into row ranges of at most R streams (--fine-rows)
[ -n "$rows" ] && GUEST_ARGS_X="$GUEST_ARGS_X --fine-rows $rows"
# lpp=<n>: DSpark / standalone drafters: n backbone layers per piece (--fine-layers)
[ -n "$lpp" ] && GUEST_ARGS_X="$GUEST_ARGS_X --fine-layers $lpp"
# notice=fit|block: use the host's advance notice (a host with a batching window announces when its next batch starts):
# fit = do not start a piece that would still run at that time; block = start nothing once a batch is announced.
# nguard=<ms>: safety margin of "fit" (default 0.1)
[ -n "$notice" ] && GUEST_ENV="$GUEST_ENV KIT_GATE_NOTICE=$notice${nguard:+ KIT_GATE_NOTICE_GUARD_MS=$nguard}"
# ctx=<N> / voc=<M> (EAGLE-3): attention in N context chunks, lm_head in M vocabulary chunks: short
# uninterruptible pieces without cutting the batch (--fine-ctx / --fine-vocab)
# auto=<fraction> (EAGLE-3; the constants are A100 timings): choose the cut from the host's own latency instead of fixing it. A host
# request can be held up by at most one drafter piece, so the longest piece is allowed to be <fraction> x the host's p99 alone
# (read from $SOLO_REF or this run's solo-host segment): attention in row ranges of the largest R whose piece (0.0069 ms per
# row, measured) fits, the vocabulary projection in 2 chunks only if one piece (0.30 ms) does not
# fit, and no cut at all when even the unsplit attention (1.4 ms) fits. Sets arows= / voc= (explicit ones win).
if [ -n "$auto" ]; then
  _ref=${SOLO_REF:-$OUT/solo-host/none}
  _pick=$($PY - "$_ref/host.jsonl.summary.json" "$auto" <<'PYEOF'
import json, sys
try:
    p99 = json.load(open(sys.argv[1]))["e2e_p99_ms"]
except Exception:
    print("16 2 0"); sys.exit(0)
b = float(sys.argv[2]) * p99
if b >= 1.45:
    print("0 0 %.3f" % b); sys.exit(0)
R = max([r for r in (16, 24, 32, 48, 64, 96, 128) if 0.0069 * r + 0.005 <= b] or [16])
print("%d %d %.3f" % (R, 0 if b >= 0.31 else 2, b))
PYEOF
)
  read -r _ar _vo _bud <<<"$_pick"
  echo "  auto cut: piece budget ${_bud} ms -> arows=${_ar} voc=${_vo}"
  [ -z "$arows" ] && [ "$_ar" != 0 ] && arows=$_ar
  [ -z "$voc" ] && [ "$_vo" != 0 ] && voc=$_vo
fi
[ -n "$ctx" ] && GUEST_ARGS_X="$GUEST_ARGS_X --fine-ctx $ctx"
# both default off: align=1 -> --fine-align (context chunks on multiples of 8);
# sync=event|sync -> --seg-sync (wait for a piece on a CUDA event / synchronize instead of a read-back)
[ "$align" = 1 ] && GUEST_ARGS_X="$GUEST_ARGS_X --fine-align"
# arows=<R>: one-pass attention per row range of R streams, projections once per step (--fine-arows; instead of ctx=)
[ -n "$arows" ] && GUEST_ARGS_X="$GUEST_ARGS_X --fine-arows $arows"
[ "$plan" = 1 ] && GUEST_ARGS_X="$GUEST_ARGS_X --plan-wait"       # time predictions include the yielding (default off)
# tier=<K1> (default off): two-tier rounds (--tiers K1, EAGLE-3 / standalone): every batch
# in flight gets its first K1 tokens (earliest deadline first) before any gets more; leftover time goes breadth-first into
# more tokens and what would end after the deadline is dropped, not counted as a miss. Not with fb= / hsm= / hsmk= / fbfrac= / lazy=1.
if [ -n "$tier" ]; then
  [[ "$tier" =~ ^[1-9][0-9]*$ ]] || { echo "gate: tier=<K1> must be a positive integer"; exit 2; }
  [ -n "$fb$hsm$hsmk$fbfrac$fbbudget" ] && { echo "gate: tier= cannot be combined with fb= / hsm= / hsmk= / fbfrac= / fbbudget="; exit 2; }
  [ "$lazy" = 1 ] && { echo "gate: tier= cannot be combined with lazy=1"; exit 2; }
  GUEST_ARGS_X="$GUEST_ARGS_X --tiers $tier"
fi
# torder=bfs|edf (with tier=; default bfs): order of the extra tokens. edf: the earliest-deadline batch keeps going until it
# is answered (switches only when a batch arrives). tguard=<ms> (default 1): requests count as due this long before their
# deadline. tquiet=<ms> / thold=<ms> (defaults 1 / 8): a burst of one-line requests is admitted when it fills the largest
# bucket, or after tquiet without arrivals, or thold after its first request.
if [ -n "$torder$tguard$tquiet$thold" ] && [ -z "$tier" ]; then echo "gate: torder= / tguard= / tquiet= / thold= need tier="; exit 2; fi
if [ -n "$torder" ]; then
  [ "$torder" = bfs ] || [ "$torder" = edf ] || { echo "gate: torder= must be bfs or edf"; exit 2; }
  GUEST_ARGS_X="$GUEST_ARGS_X --tier-order $torder"
fi
if [ -n "$tier" ]; then
  for _tv in tguard:--tier-guard-ms tquiet:--tier-quiet-ms thold:--tier-hold-ms; do
    _tn=${_tv%%:*}; _tval=${!_tn}
    if [ -n "$_tval" ]; then
      [[ "$_tval" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "gate: $_tn=<ms> must be a number"; exit 2; }
      GUEST_ARGS_X="$GUEST_ARGS_X ${_tv#*:} $_tval"
    fi
  done
fi
[ -n "$mlp" ] && GUEST_ARGS_X="$GUEST_ARGS_X --fine-mlp $mlp"      # DSpark / standalone with arows=: MLP in N chunks
# gq=1 (default off; DSpark / standalone only, draftsrv2.py refuses it otherwise): attention with several query
# tokens per stream in the grouped form (--attn-grouped: query heads of a KV head folded into the query length; same math)
if [ -n "$gq" ]; then
  [ "$gq" = 1 ] || [ "$gq" = 0 ] || { echo "gate: gq= must be 0 or 1"; exit 2; }
  [ "$gq" = 1 ] && GUEST_ARGS_X="$GUEST_ARGS_X --attn-grouped"
fi
# injs=1 (default off; DSpark with arows= only, draftsrv2.py refuses it otherwise): the injection piece cut into
# fc + block input and one piece per layer (--fine-inj: K / V of the accepted tokens; same math, longest piece ~0.6 -> 0.2 ms)
if [ -n "$injs" ]; then
  [ "$injs" = 1 ] || [ "$injs" = 0 ] || { echo "gate: injs= must be 0 or 1"; exit 2; }
  [ "$injs" = 1 ] && GUEST_ARGS_X="$GUEST_ARGS_X --fine-inj"
fi
[ -n "$sync" ] && GUEST_ARGS_X="$GUEST_ARGS_X --seg-sync $sync"
[ -n "$voc" ] && GUEST_ARGS_X="$GUEST_ARGS_X --fine-vocab $voc"
# adapt=1: also capture the unsplit attention / lm_head and use them whenever the host cannot start a batch before they
# end (announced start, or the host's batching window); after=<ms>: for a host without a window, allow them for this
# long after the host went idle. The fine pieces themselves only obey the busy flag (add notice=fit to also hold them
# back before an announced batch; the first test showed that this starves the drafter and does not help the host).
if [ "$adapt" = 1 ]; then
  GUEST_ARGS_X="$GUEST_ARGS_X --adapt"
  [ -n "$after" ] && GUEST_ENV="$GUEST_ENV KIT_GATE_AFTER_MS=$after"
fi
# hsm=<M> ("level 3"): the host needs M SMs (measure it alone, KIT_GREEN=first:M). The host is confined to the first M
# (hfree=1: it is not), and while the host is busy the drafter does not stop but continues on the SMs that remain after
# the first M; it is back on the whole card as soon as the host is idle. patience=<ms> (default 3; 0 = at once) is how
# long it waits before it falls back; sat=<share> above which it stays on the partition (1.1 = never: always hop back);
# fbcoarse=1 (with adapt=1): unsplit operators while on the partition.
if [ -n "$hsm" ]; then
  [ "$hfree" = 1 ] || [ -n "$hmask" ] || HOST_ENV="$HOST_ENV KIT_GREEN=first:$hsm"
  GUEST_ENV="$GUEST_ENV KIT_GATE_FALLBACK_REST=$hsm"
  GUEST_ARGS_X="$GUEST_ARGS_X --gate-patience-ms $patience"
fi
# hsmk=<M> (level 3 by TPC mask with libsmctrl, A100 only; default off): the libsmctrl twin of hsm=.
# Same host confinement (first M SMs by green context, unless hfree=1 or hmask=), but the drafter's fall-back is a second set
# of its pieces masked to TPCs ceil(M/2)..53 on its OWN stream (KIT_GATE_FB_SMCTRL in draftsrv2.py) instead of a second
# green context; patience= / sat= / fbdeny= / fbcoarse= work as for hsm=. Library: $KIT_SMCTRL_LIB.
if [ -n "$hsmk" ]; then
  [ -n "$hsm" ] && { echo "gate: hsm= and hsmk= cannot be combined (one fall-back mechanism at a time)"; exit 2; }
  [ "$hfree" = 1 ] || [ -n "$hmask" ] || HOST_ENV="$HOST_ENV KIT_GREEN=first:$hsmk"
  GUEST_ENV="$GUEST_ENV KIT_GATE_FB_SMCTRL=$hsmk"
  GUEST_ARGS_X="$GUEST_ARGS_X --gate-patience-ms $patience"
fi
# hmask=<M> (nvtaskset's mechanism, A100 only; default off): confine the host to its first M SMs
# (TPCs 0..ceil(M/2)-1) WITHOUT touching its code: libsmctrl's libcuda.so.1 wrapper first on the host's library path and
# LIBSMCTRL_MASK = the disable mask of TPCs ceil(M/2)..53. With hsm= / hsmk=
# it replaces their green-context confinement of the host; hfree=1 still means "host not confined at all" and wins.
# hconn=<n>: CUDA_DEVICE_MAX_CONNECTIONS for the host (the wrapper sets 8 when it is unset, unlike any other host run).
if [ -n "$hmask" ] && [ "$hfree" != 1 ]; then
  [[ "$hmask" =~ ^[0-9]+$ ]] && [ "$hmask" -ge 1 ] || { echo "gate: hmask=<SMs> must be a positive integer"; exit 2; }
  _smd=${KIT_SMCTRL_DIR:-$KIT_DIR/third_party/libsmctrl}
  [ -e "$_smd/libcuda.so.1" ] || { echo "gate: no libsmctrl wrapper libcuda.so.1 in $_smd"; exit 2; }
  _ht=$(( (hmask + 1) / 2 )); [ "$_ht" -gt 54 ] && _ht=54            # A100: 54 TPCs (bits 0..53)
  HOST_ENV="$HOST_ENV LD_LIBRARY_PATH=$_smd${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} LIBSMCTRL_MASK=$(printf '0x%x' $(( ((1 << 54) - 1) ^ ((1 << _ht) - 1) )))"
  [ -n "$hconn" ] && HOST_ENV="$HOST_ENV CUDA_DEVICE_MAX_CONNECTIONS=$hconn"
fi
[ -n "$sat" ] && GUEST_ARGS_X="$GUEST_ARGS_X --gate-saturated $sat"
# fbdeny=<kind>-<kind> (with hsm=): piece kinds that never run on the fall-back partition (e.g. ln-lv-lf = vocabulary projection)
[ -n "$fbdeny" ] && GUEST_ENV="$GUEST_ENV KIT_GATE_FB_DENY=${fbdeny//-/,}"
[ "$fbcoarse" = 1 ] && GUEST_ARGS_X="$GUEST_ARGS_X --fb-coarse"
[ "$sub" = 1 ] && GUEST_ARGS_X="$GUEST_ARGS_X --fine-sub"      # DSpark: attention / MLP halves per layer (with rows=)
# shim=observe|drive: preload shim/libhostflag.so into the HOST process. observe: it only records
# when the host's own CUDA calls put work on the GPU (tools/shim_stat.py reads it); drive: the drafter obeys that flag and the
# host's Python hook is switched off (the host gets no KIT_GATE_KEY: category "host untouched").
# shim=hybrid (default off; category "host provides information"): as drive, but the host's FRONT END
# (hostsvc.py, KIT_GATE_PRE_KEY) also raises the flag BEFORE the GPU work starts: at arrival without a batching window,
# lead=<us> (default 300) before the window closes with one; the shim lowers it when the work is really done (rules:
# gate.py PreRaise). The drafter ORs the pre-raise in (KIT_GATE_PRE=1). The Python hook stays off as for drive.
if [ -n "$lead" ] && [ "$shim" != hybrid ]; then echo "gate: lead= needs shim=hybrid"; exit 2; fi
if [ -n "$lead" ] && ! [[ "$lead" =~ ^[0-9]+([.][0-9]+)?$ ]]; then echo "gate: lead=<microseconds> must be a number"; exit 2; fi
if [ -n "$shim" ]; then
  [ "$shim" = drive ] && HOST_ENV="${HOST_ENV/KIT_GATE_KEY=$USER-gpu$GPU/} KIT_SHIM_MODE=drive"
  if [ "$shim" = hybrid ]; then
    HOST_ENV="${HOST_ENV/KIT_GATE_KEY=$USER-gpu$GPU/} KIT_SHIM_MODE=hybrid KIT_GATE_PRE_KEY=$USER-gpu$GPU KIT_GATE_PRE_LEAD_US=${lead:-300}"
    GUEST_ENV="$GUEST_ENV KIT_GATE_PRE=1"
  fi
  HOST_ENV="$HOST_ENV KIT_SHIM_KEY=$USER-gpu$GPU LD_PRELOAD=$KIT_DIR/shim/libhostflag.so"
fi
# prio=1 (default off): the drafter is an MPS client at BELOW_NORMAL priority (CUDA_MPS_CLIENT_PRIORITY=1). A hint to the MPS server only; it cannot stop work already on the GPU.
[ "$prio" = 1 ] && GUEST_ENV="$GUEST_ENV CUDA_MPS_CLIENT_PRIORITY=1"
# grace=<us> (2026-11-25; Berth's 0.5 ms grace; default off): the drafter treats the host as busy until <us> after the flag
# was last up. The flag's writer publishes the time it dropped (the Python hook, or the shim with shim=drive|hybrid), so
# it does not depend on when the drafter happens to look. Applies wherever the drafter reads the flag (gate.Gate.busy).
if [ -n "$grace" ]; then
  [[ "$grace" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "gate: grace=<microseconds> must be a number"; exit 2; }
  GUEST_ENV="$GUEST_ENV KIT_GATE_GRACE_US=$grace"
fi
# both new options need the busy-flag extension (gate.py / shim: drop time, pre-raise words, 256-byte file) on BOTH sides;
# without KIT_GATE_EXT everything is the old code, and the new variables are refused at start-up
if [ -n "$grace" ] || [ "$shim" = hybrid ]; then
  HOST_ENV="$HOST_ENV KIT_GATE_EXT=1"
  GUEST_ENV="$GUEST_ENV KIT_GATE_EXT=1"
fi
# the new options need a shim built from the current shim/hostflag.c (drop time, pre-raise acknowledgement): rebuild it
# when it is older than the source (shim/build.sh renames the new library into place; running hosts keep theirs)
if [ "$shim" = hybrid ] || { [ -n "$grace" ] && [ "$shim" = drive ]; }; then
  if [ ! -e "$KIT_DIR/shim/libhostflag.so" ] || [ "$KIT_DIR/shim/libhostflag.so" -ot "$KIT_DIR/shim/hostflag.c" ]; then
    bash "$KIT_DIR/shim/build.sh" || { echo "gate: building shim/libhostflag.so failed"; exit 2; }
  fi
  grep -q hybrid "$KIT_DIR/shim/libhostflag.so" || { echo "gate: $KIT_DIR/shim/libhostflag.so predates shim=hybrid / grace= (run shim/build.sh)"; exit 2; }
fi
# nomps=1 / tslice=<us> (Berth's layout, arXiv 2611.25091): host and drafter are NOT MPS clients, each
# has its own context and the driver's time-slicer switches between them; the gate still stops the drafter from submitting
# while the host has work. tslice rewrites the drafter context's time slice (driver default 2048 us; Berth uses 500).
[ "$nomps" = 1 ] && NEED_MPS=0
[ -n "$tslice" ] && GUEST_ENV="$GUEST_ENV KIT_TIMESLICE_US=$tslice LD_PRELOAD=$KIT_DIR/shim/libtimeslice.so"
[ -n "$maxb" ] && GUEST_MAXB=$maxb       # smaller batches = shorter segments = less overlap with the host
# slack control: the host's FRONT END (the load generator) measures end-to-end latency and publishes the slack; the
# variables are exported so that the load generator and the drafter (both started by run_colocate.sh) see them
# ilead=<ms>: the host's FRONT END (the load generator) tells the drafter about every request <ms> before it reaches the
# host (for hosts without a batching window); the drafter treats it like the host's own notice (notice=fit is implied)
[ -n "$ilead" ] && [ -z "$notice" ] && GUEST_ENV="$GUEST_ENV KIT_GATE_NOTICE=fit${nguard:+ KIT_GATE_NOTICE_GUARD_MS=$nguard}"
mech_start() { rm -f "/dev/shm/kit-gate-$USER-gpu$GPU" "/dev/shm/kit-ingress-$USER-gpu$GPU"
  if [ -n "$slack$table" ]; then export KIT_INGRESS_KEY=$USER-gpu$GPU KIT_SLO_MS=$slo; fi
  if [ -n "$ilead" ]; then export KIT_NOTICE_LEAD_MS=$ilead KIT_NOTICE_GATE_KEY=$USER-gpu$GPU; fi; }
mech_stop() { rm -f "/dev/shm/kit-gate-$USER-gpu$GPU" "/dev/shm/kit-ingress-$USER-gpu$GPU"; unset KIT_INGRESS_KEY KIT_SLO_MS KIT_NOTICE_LEAD_MS KIT_NOTICE_GATE_KEY; }
