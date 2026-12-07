"""Warm-cache eviction for loaded models.

A loaded model is warm. Two clocks remove one. Both clocks live here so
the serve path and the docs name the same rules.

Admission. When a load would pass the memory ceiling, the victim is the
loaded model with the oldest last_access that is not pinned, not in use,
and has no active request. No victim means the caller admits only if the
projection still fits the ceiling.

Idle TTL. A loaded model unloads when it is not pinned, not loading, and
idle at least its own ttl_seconds, or the global idle timeout when the
model has none. A model in use, or with an active request, is not unloaded.
Its last_access refreshes instead. No TTL on either clock unloads nothing.
"""

POLICY = "lru-unpinned-idle"


def admission_eligible(loaded: bool, pinned: bool, in_use: int, active: bool) -> bool:
    return loaded and not pinned and in_use <= 0 and not active


def ttl_seconds(model_ttl: int | None, global_ttl: int | None) -> int | None:
    if model_ttl is not None:
        return model_ttl
    return global_ttl


def ttl_action(
    idle_seconds: float,
    ttl: int | None,
    *,
    loaded: bool,
    pinned: bool,
    loading: bool,
    in_use: int,
    active: bool,
) -> str:
    """Return 'keep', 'refresh', or 'unload'."""
    if not loaded or loading or pinned or ttl is None or idle_seconds < ttl:
        return "keep"
    if in_use > 0 or active:
        return "refresh"
    return "unload"
