# omlx-server request-queue fairness audit (R72)

Audited at `aaf2add3d5e6` (post 0.8.8, `fix(scheduler): wait for running
requests before rejecting on the prefill memory guard`). Scope: request
intake → waiting queue → admission → generation, and the head-of-line
(HOL) blocking question. All line numbers refer to `omlx/scheduler.py`
unless noted.

## Architecture in one paragraph

Per model, an engine runs a `Scheduler` with a **strict-FCFS waiting
deque** (`self.waiting: deque[Request]`, line 2728, "following vLLM's
design"), a `running` dict of admitted requests, and a chunked-prefill
deque. `engine_pool` gives each loaded model its own scheduler, so
**there is no cross-model queue**: model A's long prefill never blocks
model B's intake. Cross-engine interference is bounded not by queues but
by the **decode-fairness gate** (see below), which is process-wide.

## Findings

### 1. HOL blocking exists at admission — by design, and bounded (OK)

`_admit_requests` peeks only `self.waiting[0]` (line ~14309) and
`break`s on any gate failure (admission pause, prefill gate closed,
store-cache cap, batch-generator missing, cache-freshness wait — the
last re-seats the head via `appendleft`). Newer requests are **never
bypassed** while the head waits: strict FCFS, matching vLLM. This is
deliberate anti-starvation (a bypass would let small requests starve a
large head indefinitely), and the stall is bounded because every gate
has a resolution path:

- Memory/admission pause: resolves when in-flight generation completes;
  the **first** request always passes ("no admitted work yet"), so the
  system cannot deadlock empty.
- Oversized head: the prefill memory guard **rejects the head before
  its turn** (preflight rejection path, `_PreflightRejection` → 503),
  which unblocks the queue — the queue never wedges behind an
  impossible request.
- Abort/cancel: `_pending_abort_ids` (GIL-atomic set) is drained at the
  top of every `step()`; an aborted head is removed from `waiting` and
  unblocks the queue within one step.

### 2. Queue intake is capped and backpressured (OK)

`add_request` (line ~12202) rejects with `SchedulerQueueFullError` →
HTTP 503 + Retry-After at `max(max_num_seqs * 4, 32)` waiting
(default cap 1024). No unbounded client accumulation; a flood sheds
load instead of growing HOL latency without bound.

### 3. Decode-vs-prefill fairness is implemented and tunable (GOOD)

`_prefill_gate_open` (line 7055) + `_DECODE_FAIR_SHARE = 0.5`
(line 1985): prefill runs in bounded chunks that accrue decode time
debt, repaid by own-engine decode steps and, for *other* engines'
decodes, by a shared process-wide wall-clock hold
(`_prefill_hold_until`, extended via `get_decode_activity()`). Metal
cannot preempt kernels, so bounding chunk duration IS the interleave
mechanism. Adaptive share (`_adaptive_decode_share`) trims debt when
running decodes exceed the per-row floor rate. This directly answers
"one long prefill monopolizes the GPU" — the main practical HOL risk
on a single GPU.

### 4. Serial-model types force max_num_seqs=1 (NOTED)

`_serialize_requests` (line 2644) collapses concurrency for serial
model types; every request then head-of-line blocks the next by
construction. Correct for the model class, but worth documenting in
`/health`/model metadata so operators don't read the serialization as a
defect.

### 5. No per-client / per-tenant fairness (GAP, low priority)

Scheduling has no client identity — a single client issuing a burst
occupies the whole FCFS window ahead of everyone else's requests. With
the 503 cap (finding 2) and decode fairness (finding 3) the damage is
bounded to queue depth, but multi-tenant fairness (e.g. per-client
round-robin within FCFS epochs) does not exist. Fine for single-operator
deployments; a gap only under multi-client load.

### 6. Queue-time observability is thin (GAP, cheap win)

`server_metrics.py` has no waiting-depth / queue-age gauges; HOL
symptoms are only visible as TTFT spikes client-side or via
`backpressure_ms` on boundaries. A `omlx_queue_depth` /
`omlx_waiting_head_age_s` pair (both trivially derivable in the
scheduler step) would make HOL incidents diagnosable without client
instrumentation.

## Verdict

Head-of-line blocking is present **by design** (strict FCFS admission,
vLLM-style), is bounded by the queue cap + preflight rejection +
per-step abort drain, and the real contention axis (prefill vs decode
GPU time) is already handled by the decode-fairness debt/hold system.
No fairness defect found. Two follow-ups worth a lane ticket each:
per-client fairness for multi-client deployments (finding 5), and
queue-depth/head-age metrics (finding 6).
