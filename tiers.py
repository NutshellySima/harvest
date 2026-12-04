"""Two-tier draft rounds (draftsrv2.py --tiers K1; default off): the scheduling logic alone, no torch, no sockets.

The first 1-2 tokens of every round must be on time; if there is time left in the period, keep drafting more tokens;
whatever does not make the deadline is simply dropped and is NOT a miss. Compared
with --plan-wait, which decides the number of tokens of a batch up front.

Rules (stepwise drafters: one unit = one more token per stream):
  * Tier 1: among the batches in flight, every batch gets its first K1 units before any batch gets a unit beyond K1.
    Order: earliest deadline first (ties: admission order).
  * Tier 2: once every batch in flight has its K1 units, extend the batches one unit at a time, breadth-first: fewest
    tokens so far first, ties earliest deadline, then admission order.
  * A batch admitted while tier 2 is running gets its tier 1 first (decisions are taken between units only; a unit is
    never preempted).
  * A request is answered as soon as it cannot get another unit of its batch: all units done, its max-units cap
    reached, or the time model says the batch's next unit would end after the request's deadline. Before a unit of
    batch Y starts, the requests of every OTHER batch X that could not get a unit of X after Y's unit are answered
    right away (otherwise they would only be answered after Y's unit, possibly late).
  * Admission: a batch is formed like SegServer.select does (same bucket choice), but it must be able to get
    need = max(kmin, K1) tokens in time AFTER the tier-1 work still owed to the batches already in flight.
  * Burst coalescing (ready()): a client batch can arrive as one line per stream spread over a few ms (drafter_bench.py
    sends 128 separate lines; its send lag p99 on one server is ~3 ms). serve() gets whole groups mostly because it is busy with
    a round while they arrive; serve_tiers() decides between every unit, so it would admit half groups. Pending
    requests are admitted only when they fill the largest bucket, or nothing arrived for `quiet`, or the oldest has
    waited `hold` (the bound on the extra admission delay).
  * Tier-2 order (order=): "bfs" (default) one unit per batch in turn, fewest tokens first; "edf" the batch with the
    earliest deadline keeps going unit after unit until it is answered, so batches only switch when one arrives or
    finishes.
  * guard: requests are treated as due `guard` seconds before their deadline (the reply still has to reach the
    client; ok is judged against the real deadline). sw: predicted cost of a switch (the server's measured average),
    added to every prediction for a batch that is not the live one.

The static buffers of the drafter hold the state of ONE batch (the "live" one). switch(Y) says what the server must
copy before running a unit of Y: snapshot the live batch (if it is still in flight and has run units) and restore Y
(if it has run units before).

Requests are the server's tuples (sock, id, arrival, absolute deadline, max units)."""


def bucket_of(buckets, n):
    """Smallest bucket >= n (n is clamped to the largest bucket)."""
    n = min(n, buckets[-1])
    return next(x for x in buckets if x >= n)


def ready(pending, now, max_bucket, quiet, hold):
    """Burst coalescing: may the pending requests be admitted now? Yes when they fill the largest bucket, or the newest
    arrived >= quiet ago, or the oldest arrived >= hold ago. pending is in arrival order (r[2] = arrival time)."""
    if not pending:
        return False
    return len(pending) >= max_bucket or now - pending[-1][2] >= quiet or now - pending[0][2] >= hold


def select(pending, now, need, buckets, t_first):
    """SegServer.select without --lazy and with an explicit `need` (tokens a round must get in time to be admitted).
    t_first(B, k): predicted time until a batch of bucket B has k tokens. Returns (batch, still pending, rejected).
    `now` may be shifted by the tier-1 backlog of the batches in flight."""
    n, best, i = len(pending), (0, 0, 0), 0
    for B in buckets:
        fin = now + t_first(B, need)
        while i < n and pending[i][3] < fin:
            i += 1
        served = min(B, n - i)
        if served > best[0]:
            best = (served, B, i)
        if n - i <= B:
            break
    served, B, i = best
    if served == 0:
        return [], [], pending
    if i > 0:
        Bh = bucket_of(buckets, i)
        th = t_first(Bh, need)
        if i <= buckets[-1] and now + th <= pending[0][3] and \
                now + th + t_first(bucket_of(buckets, served), need) <= pending[i][3]:
            return pending[:i], pending[i:], []
    return pending[i:i + served], pending[i + served:], pending[:i]


class Batch:
    """A batch in flight: its remaining requests, units done (= tokens per stream), shadow slot, start time."""
    __slots__ = ("id", "reqs", "j", "slot", "t_start", "bsz", "saved")

    def __init__(self, bid, reqs, slot, t_start):
        self.id, self.reqs, self.j, self.slot, self.t_start, self.bsz = bid, list(reqs), 0, slot, t_start, len(reqs)
        self.saved = 0                       # rows in the shadow slot (set by the server's snapshot)

    def deadline(self):
        return min(r[3] for r in self.reqs)

    def cap(self):
        return max(r[4] for r in self.reqs)

    def __repr__(self):
        return f"Batch({self.id}, n={len(self.reqs)}, j={self.j})"


class TierSched:
    """Decides which batch runs the next unit and which requests are answered now.

    k1: tier-1 units; units: most units per round; need: tokens for ok (max(kmin, k1)); t_unit(n, j): predicted
    duration of the next unit of a batch of n remaining requests that has done j units (the server's time model:
    t_first(B, 1) for j = 0, t_next(B) after); nslots: shadow slots = most batches in flight at once; order: tier-2
    order "bfs" | "edf"; guard: seconds before a deadline a request counts as due. self.sw (seconds, set by the server)
    is the predicted cost of a switch."""

    def __init__(self, k1, units, need, t_unit, nslots, order="bfs", guard=0.0):
        if order not in ("bfs", "edf"):
            raise ValueError("tier order must be bfs or edf")
        self.k1, self.units, self.need, self.t_unit = k1, units, need, t_unit
        self.order, self.guard, self.sw = order, guard, 0.0
        self.free = list(range(nslots))
        self.inflight, self.live, self.n = [], None, 0
        # counters (the server appends them to its STAT line): tier-1 / tier-2 units run; answer groups (a set of
        # requests of one batch answered together) with fewer than / exactly / more than k1 tokens; requests that had
        # >= need tokens but were answered after their deadline (unit: requests); switches with a snapshot / a restore;
        # rows (requests) summed over the units run; batches admitted and their rows
        self.st = dict(t1u=0, t2u=0, alt=0, aeq=0, agt=0, late=0, sw=0, snap=0, rest=0, rows=0, adm=0, admrows=0)

    # --- admission ----------------------------------------------------------------------------------------------
    def has_free(self):
        return bool(self.free)

    def backlog(self):
        """Predicted time of the tier-1 units still owed to the batches in flight (a new batch runs after them; with
        EDF it may run before some of them, so this is conservative)."""
        s = 0.0
        for X in self.inflight:
            n, j1 = len(X.reqs), min(self.k1, self.units, X.cap())
            for j in range(X.j, j1):
                s += self.t_unit(n, j)
            if X.j < j1:
                s += self._swc(X)
        return s

    def _swc(self, X):
        """Predicted switch cost before X's next unit if it ran now."""
        if X is self.live:
            return 0.0
        return self.sw if (X.j > 0 or (self.live is not None and self.live.j > 0)) else 0.0

    def admit(self, reqs, now):
        X = Batch(self.n, reqs, self.free.pop(0), now)
        self.n += 1
        self.st["adm"] += 1
        self.st["admrows"] += len(X.reqs)
        self.inflight.append(X)
        return X

    # --- decisions --------------------------------------------------------------------------------------------------
    def _answer(self, X, rs, now, ans):
        if not rs:
            return
        ids = set(map(id, rs))
        X.reqs = [r for r in X.reqs if id(r) not in ids]
        tok = X.j
        ans.append((X, rs, tok, X is self.live))
        self.st["alt" if tok < self.k1 else "aeq" if tok == self.k1 else "agt"] += 1
        if tok >= self.need:
            self.st["late"] += sum(1 for r in rs if now > r[3])
        if not X.reqs:
            self.inflight.remove(X)
            self.free.append(X.slot)
            if self.live is X:
                self.live = None             # the static buffers hold nothing that is still needed

    def drop_sock(self, sock):
        """A client went away: forget its requests (no reply)."""
        for X in list(self.inflight):
            X.reqs = [r for r in X.reqs if r[0] is not sock]
            if not X.reqs:
                self.inflight.remove(X)
                self.free.append(X.slot)
                if self.live is X:
                    self.live = None

    def step(self, now):
        """Returns (answers, Y): answers = [(batch, requests, tokens, batch was live), ...] to reply now; Y = the batch
        whose next unit runs now, or None (nothing in flight)."""
        ans, g = [], self.guard
        # 1. requests that cannot get another unit of their batch even if it started right now
        for X in list(self.inflight):
            d = self.t_unit(len(X.reqs), X.j) + self._swc(X)
            self._answer(X, [r for r in X.reqs if X.j >= self.units or X.j >= r[4] or r[3] - g < now + d], now, ans)
        if not self.inflight:
            return ans, None
        # 2. the next unit: tier 1 (EDF) before tier 2 (breadth-first, or EDF with order="edf")
        t1 = [X for X in self.inflight if X.j < self.k1]
        if t1:
            Y = min(t1, key=lambda X: (X.deadline(), X.id))
        elif self.order == "edf":
            Y = min(self.inflight, key=lambda X: (X.deadline(), X.id))
        else:
            Y = min(self.inflight, key=lambda X: (X.j, X.deadline(), X.id))
        # 3. requests of other batches that could not get a unit after Y's (and a switch back): answer them now, not
        # after Y's unit
        d = self.t_unit(len(Y.reqs), Y.j) + self._swc(Y)
        for X in list(self.inflight):
            if X is not Y:
                dx = self.t_unit(len(X.reqs), X.j) + self.sw    # after Y's unit Y is live with j >= 1: a switch
                self._answer(X, [r for r in X.reqs if r[3] - g < now + d + dx], now, ans)
        return ans, Y

    def switch(self, Y):
        """Before a unit of Y: (batch to snapshot or None, restore Y?). Updates the live batch."""
        if Y is self.live:
            return None, False
        snap = self.live if (self.live is not None and self.live.j > 0 and self.live in self.inflight) else None
        rest = Y.j > 0
        self.live = Y
        if snap is not None or rest:
            self.st["sw"] += 1
            self.st["snap"] += snap is not None
            self.st["rest"] += rest
        return snap, rest

    def ran(self, Y):
        """Y's unit has run."""
        self.st["t1u" if Y.j < self.k1 else "t2u"] += 1
        self.st["rows"] += len(Y.reqs)
        Y.j += 1
