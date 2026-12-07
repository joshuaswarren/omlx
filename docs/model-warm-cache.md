# Model warm-cache eviction

A loaded model is warm. The policy id is `lru-unpinned-idle`. The rules live in `omlx/model_warm_cache.py`. This page states the same rules.

## Admission

When a load would pass the memory ceiling, the victim is the loaded model with the oldest `last_access` that is all of these:

- not pinned
- not in use
- has no active request

No victim means the load is admitted only if the projection still fits the ceiling. A pinned model is never the victim.

## Idle TTL

A loaded model unloads when it is not pinned, not loading, and idle at least its own `ttl_seconds`. If the model has no TTL, the global idle timeout is the clock. If neither clock is set, the model stays loaded.

A model in use, or with an active request, is not unloaded. Its `last_access` refreshes instead.

A benchmark that suppresses TTL unloads nothing.
