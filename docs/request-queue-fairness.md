# Request queue fairness audit

Audit of head-of-line (HOL) blocking in the request queues of
`omlx/scheduler.py`, read at `7b4b044fa`. Scope is the admission path —
`self.waiting`, `self.prefilling`, `self.running` — plus the API-layer
admission reservation and disconnect cleanup in `omlx/server.py`. This page
records what the scheduler actually does; findings are listed at the end.

## Queue shape

- `self.waiting: deque[Request]` — FCFS admission queue
  (scheduler.py:2661). `add_request` appends to the tail (:11913).
- `self.prefilling: deque[Request]` — in-flight chunked prefills (:2665).
- `self.running: dict[str, Request]` — decoding rows (:2662).
- Bound: `SchedulerConfig.max_waiting_requests` (:2101), default
  `max(max_num_seqs * 4, 32)` (:11890). Full queue →
  `SchedulerQueueFullError` → HTTP 503 with `current_depth`/`max_depth`.

## Admission order

`step()` (:16403) alternates `_schedule_waiting` (:13867) and
`_advance_chunked_prefills` (:8399) through `_admit_prefill_next`
(:16477): each side takes every other step when both have work, so
waiting requests cannot starve in-flight chunks and in-flight chunks
cannot starve admissions.

`_schedule_waiting` examines `waiting[0]` only. Any failed gate `break`s
the admission loop — the queue is strictly head-served with exactly one
FIFO bypass, `_promote_past_ssd_prefetch` (:11425).

### Documented reorderings

- Newly admitted short requests (`first` set) run before an in-flight
  long chunk when no decode contention exists and every waiting request
  fits one chunk (gate :16460-16475, sort :8429-8430). A single long
  waiter disables this.
- `too_short_to_pack` sort (:8420-8428): prefills whose remainder is
  below the packed row minimum are sorted ahead, since they can never
  ride the packed forward and would otherwise wait for a longer head's
  whole prefill.
- Inside `prefilling`, each request advances at most one chunk per call —
  round-robin; the sorts only change intra-step order, not progress.
- Memory-pressure requeue re-inserts preserving `arrival_time` order.

## Head-of-line gates and their bounds

Each gate `break`s `_schedule_waiting` until it clears. Bounds differ:

| Gate | Bound on the head | Pass-through for later requests |
|---|---|---|
| Admission paused (memory enforcer) | Head fails with `memory_admission_stalled` after `_MEMORY_ADMISSION_STALL_TIMEOUT_S = 60s` (:5244); only the head is popped, queue advances | none needed — queue drains one request per timeout |
| Decode-fairness (`_prefill_gate_open`) | Re-opens when decode debt is repaid; debt capped by `_DECODE_FAIR_SHARE = 0.5`, stall target `_DECODE_STALL_TARGET_MS = 500` (:1927-1936) | n/a |
| Store-cache gate + generation memory guard | Head fails after `_STORE_CACHE_ADMISSION_STALL_TIMEOUT_S = 60s` (:5245) | same as above |
| Cache-freshness defer (`_should_defer_for_cache_freshness`, :11437) | `_CACHE_FRESHNESS_WAIT_TIMEOUT_S = 4.0s` per wait (:11282, :11497); a new wait is created only while an in-flight `store_cache` overlaps >=8192 tokens or >=30% of the prompt (:11279-11281) | **none — true HOL block** while deferred |
| SSD-prefetch defer (`_should_defer_for_ssd_prefetch`, :11367) | **none** — `warm_files` future has no timeout; `_ssd_prefetch_stop` is set only at shutdown (:17025) | `_promote_past_ssd_prefetch` scans `waiting[1:]`, skips other deferred requests, moves the first eligible to the front — the only queue bypass |
| Batch homogeneity (specprefill / VLM / cache status) | `appendleft` + `break`; the deferred request stays head and defines the next step's batch type — self-resolving within a step or a prefill-batch drain | n/a |
| Active specprefill decode (`_specprefill_active_request_id`, :14068) | Bounded by the decoding request's remaining tokens; required for correctness — the offset RoPE wrapper is installed on the shared model (#766) | **none — queue-wide pause** |

## Findings

1. **`SchedulingPolicy` and `Request.priority` are dead code.**
   `SchedulerConfig.policy` (:2105) is never read and `waiting` is never
   sorted; `Request.priority` (request.py:194) and the
   priority-then-arrival `__lt__` (:389-391) are never consulted. Setting
   a request's priority has no effect; the effective policy is FCFS
   always. Either wire it or remove it to stop implying it works.

2. **Cache-freshness deferral is a real but bounded HOL block.** A head
   deferred on an in-flight `store_cache` `break`s the loop with no
   promote-past — unlike the SSD-prefetch head, which has one. Each wait
   is <=4s and only forms while a relevant store is actually in flight,
   so the worst case is a sequence of 4s blocks under sustained
   store traffic. Extending `_promote_past_ssd_prefetch`-style bypass to
   freshness-deferred heads would close it.

3. **An SSD-prefetch-deferred head has no bound on itself.** Others are
   promoted past it, so the queue keeps moving, but the deferred request
   waits until `warm_files` returns or the client aborts — a wedged disk
   leaves it waiting indefinitely. A timeout on `_SsdPrefetch.future`
   (or reusing the 60s stall-fail path) would bound it.

4. **Specprefill decode pauses the whole queue.** While a specprefill
   request decodes, all admissions break; symmetrically, a specprefill
   request at the head blocks everyone until `running`/`prefilling`
   drains. Correctness-required (#766) and bounded by decode length, but
   it is the widest HOL window in the queue.

5. **Stall breakers convert unbounded memory/store-cache HOL into
   bounded failures.** After 60s the head — and only the head — is
   failed with `memory_admission_stalled` plus ceiling advice; the next
   head restarts the clock (:6285-6370). The queue can drain
   request-by-request under persistent pressure rather than wedging.

6. **Abort/disconnect cleanup is complete.** `abort_request` (:12784)
   enqueues a deferred abort; `_do_abort_request` (:12933) then removes
   the request from `waiting`, prefilling state, and `running` at the
   next step boundary. Server-side disconnect is polled every 2s in
   `_with_sse_keepalive` and during long prefills (server.py:3105+). A
   queued request's slot frees on disconnect — verified end-to-end.

7. **Admission reservations carry no TTL.** `reserve_request_admission`
   (:11882) + `lease.hold_admission`/`release` in server.py release on
   every observed path, but a future caller that reserves and never
   lands a request would leak a slot toward the queue bound. Robustness
   note, not a confirmed leak.

## Recommendation summary

- Wire or delete `config.policy` / `Request.priority` (finding 1).
- Reuse the promote-past mechanism for freshness-deferred heads
  (finding 2).
- Bound `_SsdPrefetch.future` (finding 3).
- Specprefill's queue pause is inherent (#766); no change proposed.
