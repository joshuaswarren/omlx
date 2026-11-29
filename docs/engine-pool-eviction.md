# Resident-model warm-cache eviction policy

`omlx/engine_pool.py` keeps loaded engines warm between requests. This page is
the policy contract for when a resident model is unloaded; the same text lives
in code as `omlx.engine_pool.EVICTION_POLICY`, and
`tests/test_engine_pool_eviction_policy.py` pins each rule.

## Protections

A loaded entry is never evicted while any of these hold:

1. **`is_pinned`** — set at load (`pinned_models` in discovery, or the pinned
   preload set). Explicit `request_unload` is the only override.
2. **`in_use > 0`** — an `acquire()` lease is held, so an engine cannot be
   evicted mid-request even on exception.
3. **Active requests or scheduler work** — the engine reports in-flight
   generation, or deferred scheduler work has not drained yet.
4. **`is_loading`** — the load is still in flight.

## Victim order

Eviction is least-recently-used by `last_access`, which bumps on load,
acquire, release, and when a busy entry survives an unload attempt.

## Triggers

### 1. Pre-load admission (`get_engine`)

Before a new model's weights allocate, the pool projects
`current + admission_size` against `min(admission soft target, ceiling)` and
evicts LRU victims until the projection fits. Above the soft target with no
victim left, the load is still admitted under the ceiling — the soft target
only decides *when* eviction starts (#2319). Only above the ceiling does
admission refuse, after a committed-baseline re-test so residue from just-
evicted models cannot mask real capacity (#1623).

### 2. Prefill headroom (`_evict_idle_lru_for_prefill`)

When a prefill step cannot reserve its transient bytes: idle LRU engines —
excluding the requesting model — are evicted first. When none remain, the
pooled-buffer reclaim runs, then the requesting model's own ANE prefill
banks are shed. A request that already got a reclaim pass and comes back for
more headroom escalates straight to the bank release.

### 3. TTL (`check_ttl_expirations`)

A model idle longer than its per-model `ttl_seconds` — or the global
`idle_timeout_seconds` fallback — unloads. Pinned and loading entries are
exempt; a busy entry refreshes `last_access` instead of unloading, so a TTL
never interrupts in-flight work. `_suppress_ttl` disables the sweep during
benchmarks.

### 4. Explicit unload (`request_unload`)

Quiescent engine: unloads immediately, returns `True`. Busy engine: a
pending-unload marker is installed (new acquisitions fail with
`ModelBusyError`), active requests are aborted, and the engine unloads as
leases and scheduler work drain — the call returns `False`. This is the one
path that overrides `is_pinned`.

### 5. Opportunistic idle unload (`unload_if_idle_unpinned`)

Unloads a resident engine only when it is idle and unpinned; used when the
pool wants a model gone without a deadline or abort.

### 6. DFlash exclusivity (`_unload_other_dflash_engines`)

Starting a DFlash engine unloads other idle DFlash engines — they share
process-global hook state, so two resident DFlash engines can leak state
across model switches.

### 7. Shutdown (`shutdown`)

Every resident engine unloads regardless of pin or lease state.

## Knobs

| Setting | Effect |
|---|---|
| `ttl_seconds` (per model) | Idle seconds before the TTL sweep unloads the model; `None` = no per-model TTL |
| `idle_timeout_seconds` (global) | Fallback TTL when a model has no `ttl_seconds`; `None` = no global TTL |
| `pinned_models` (discovery/preload) | Marks entries `is_pinned`; exempt from every trigger except `request_unload` and `shutdown` |
| `hot_cache_max_size` / `hot_cache_budget` | Process-wide shared prefix-cache budget; counts against admission sizing but is never an eviction victim |

The hot (prefix/KV) cache is model-adjacent, not a resident model: it shares
one process-wide budget via `hot_cache_budget`, counts against admission
sizing, and is released on its own schedule — never as an eviction victim.
