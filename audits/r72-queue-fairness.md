# R72 — omlx-server request queue fairness audit (head-of-line blocking)

Scope: `omlx/scheduler.py` request lifecycle — `add_request` → `waiting` (FCFS deque)
→ `_schedule_waiting` admission → `prefilling` (chunked) → `running` (decode batch).
Head `15574582` (upstream main, 2026-12-09).

## Summary

The queue is FCFS end to end with one deliberate reorder escape and several
head-of-line gates. Every gate I found is either individually bounded, forced
by a model-global invariant, or covered by an existing fairness mechanism —
with two real gaps where a head request stalls the whole queue behind it:
VLM prefills always run atomically, and the cache-freshness defer has no
promote-past where its SSD sibling does.

## Architecture

- `waiting: deque[Request]` strict FCFS; cap `max(max_num_seqs * 4, 32)` →
  `SchedulerQueueFullError` → HTTP 503 + Retry-After on the *incoming* request.
  Reject-newest is the fair policy; nothing queued is evicted.
- `_schedule_waiting` admits only `waiting[0]`; every defer does
  `appendleft` + `break`, so a blocked head stalls the whole admission pass.
- Admitted requests enter `prefilling` and advance ≤1 chunk per step in FCFS
  order; packed forwards pull companions from `prefilling` FCFS (cap 4 rows);
  under decode contention the contended budget splits shortest-remainder-first
  within the pack.
- Decode fairness inverts the usual risk: `_prefill_gate_open` stops *all*
  admissions while running decodes are owed `_decode_time_owed_s`
  (accrues `chunk_seconds * _DECODE_FAIR_SHARE` = 0.5 → ~⅓ prefill / ⅔ decode).
  A shared process-wide hold deadline keeps two engines from covering each
  other's holds. Embedding forwards get the same treatment via
  `ForwardFairnessGate` (`forward_fairness.py`).
- `_admit_prefill_next` alternates admission-first vs chunk-advance-first steps
  under contention (#3726) — neither admissions nor in-flight chunks starve.
- Non-contended short prompts may pass an in-flight chunk head
  (`admit_first`, #5148) — bounded overtaking, one chunk-end.
- Memory-pressure requeues (`_requeue_prefill_retry`, `_memory_requeue_ids`)
  `appendleft` — requeued requests jump the line ahead of cold arrivals.
  Bounded by `_MAX_MEMORY_REQUEUES = 2` / `_MAX_PREFILL_OOM_RETRIES`;
  justified (their prefill cost is already sunk and SSD-stored).

## Findings

1. **[fairness] VLM prefills are always atomic.** Both the packed path and
   `force_chunk` require `vlm_embeds is None` (scheduler.py ~14386-14418), so a
   VLM request always takes `_do_external_prefill`, which runs the entire
   prompt — image embeddings plus text — in one synchronous call inside
   `step()`. All running decodes and queued requests stall for the full
   prefill duration; the decode-fairness machinery only bounds *admission
   timing*, not in-step blocking. A VLM request admitted when idle can hold
   the GPU for seconds regardless of `decode_fairness`. This is the largest
   head-of-line exposure in the queue. (Note: a non-VLM prompt admitted while
   uncontended has the same atomic shape, but decodes that arrive after
   admission can only queue behind FCFS anyway — the VLM case differs because
   *live* decodes stall behind it for the full prompt.)

2. **[fairness] Cache-freshness defer blocks the whole queue; the promote-past
   escape is not invoked.** `_should_defer_for_cache_freshness(head)` → `break`
   (scheduler.py ~13974) with no reorder attempt, while the sibling
   SSD-prefetch defer calls `_promote_past_ssd_prefetch`, which scans
   `waiting[1:]` and promotes the first non-deferring request — and its scan
   already skips freshness-deferred entries, so it is built for this case and
   simply never called from this branch. A head waiting for a same-prefix
   `store_cache` stalls unrelated admissions behind it. Bounded by
   `_CACHE_FRESHNESS_WAIT_TIMEOUT_S = 4.0`, after which the head proceeds
   anyway — so the exposure is a repeated ≤4 s stall, not a deadlock.

3. **[note] No global starvation bound or wait-time metric.** Each individual
   defer is bounded (freshness 4 s, SSD prefetch read, eviction pause,
   specprefill drain, memory gates with "first request always passes"), and
   the queue cap 503s excess arrivals — but a tail request can sit behind an
   adversarial *sequence* of bounded blocks with no aging counter or max-wait
   promotion. TTFT is recorded per request (server.py), so queue wait is
   observable as `ttft − prefill_duration` after the fact, but nothing steers
   on it.

## Verified safe gates

- VLM/text and cache/no-cache homogeneity mismatches: `appendleft` + `break`
  resolves next step — the mismatched head leads the new batch. One-step stall.
- SpecPrefill: model-global offset RoPE forces mutual exclusion
  (`_specprefill_active_request_id`); blocking is necessary and bounded by the
  longest decode.
- `_pause_for_prefill_eviction`, admission pause, store-cache backpressure,
  generation memory guard: global resource bounds; first request always passes
  so the queue cannot wedge.
- `_helper_waiting_jobs` holds only when *every* prefilling row waits on a
  helper — one helper job can't starve a mixed set.

## Suggested follow-ups (out of scope for this audit)

- Route VLM prefills through the chunked path (mRoPE deltas + media
  placeholders are the blocker; `_finalize_chunked_prefill_cache_for_insert`
  already notes the VLM-MTP routing gap fixed for that path).
- Call `_promote_past_ssd_prefetch` (or a generalized `_promote_past_defers`)
  from the freshness-defer branch too, so unrelated requests proceed during a
  head's 4 s freshness wait.
- Optional: a `wait_seconds` field on `Request` + a debug counter for
  promote-past events would make residual HOL measurable in production.
