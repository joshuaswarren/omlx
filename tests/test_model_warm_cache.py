"""Pin the warm-cache eviction rules in omlx.model_warm_cache."""

from omlx.model_warm_cache import POLICY, admission_eligible, ttl_action, ttl_seconds


def test_policy_id():
    assert POLICY == "lru-unpinned-idle"


def test_admission_skips_unloaded_pinned_busy_and_active():
    assert admission_eligible(True, False, 0, False)
    assert not admission_eligible(False, False, 0, False)
    assert not admission_eligible(True, True, 0, False)
    assert not admission_eligible(True, False, 1, False)
    assert not admission_eligible(True, False, 0, True)


def test_ttl_prefers_the_model_clock():
    assert ttl_seconds(30, 90) == 30
    assert ttl_seconds(None, 90) == 90
    assert ttl_seconds(None, None) is None


def test_ttl_unload_refresh_and_keep():
    assert ttl_action(40, 30, loaded=True, pinned=False, loading=False, in_use=0, active=False) == "unload"
    assert ttl_action(40, 30, loaded=True, pinned=False, loading=False, in_use=1, active=False) == "refresh"
    assert ttl_action(40, 30, loaded=True, pinned=False, loading=False, in_use=0, active=True) == "refresh"
    assert ttl_action(10, 30, loaded=True, pinned=False, loading=False, in_use=0, active=False) == "keep"
    assert ttl_action(40, 30, loaded=True, pinned=True, loading=False, in_use=0, active=False) == "keep"
    assert ttl_action(40, None, loaded=True, pinned=False, loading=False, in_use=0, active=False) == "keep"
    assert ttl_action(40, 30, loaded=False, pinned=False, loading=False, in_use=0, active=False) == "keep"
    assert ttl_action(40, 30, loaded=True, pinned=False, loading=True, in_use=0, active=False) == "keep"
