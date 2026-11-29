# SPDX-License-Identifier: Apache-2.0
"""Contract pins for the resident-model warm-cache eviction policy (R79).

Every rule stated in `omlx.engine_pool.EVICTION_POLICY` and
docs/engine-pool-eviction.md is pinned here so the text and the
implementation cannot drift apart silently. Mechanism-level behaviour has
finer-grained coverage in test_engine_pool.py; this file pins the policy as
one contract.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from omlx.engine_pool import EVICTION_POLICY, EnginePool
from omlx.exceptions import ModelBusyError


def _make_pool() -> EnginePool:
    """EnginePool with no admission ceiling (admission admits unconditionally)."""
    pool = EnginePool()
    pool._get_final_ceiling = lambda: 0
    return pool


@pytest.fixture
def mock_model_dir(tmp_path):
    """Two tiny model directories so discovery creates real entries."""
    for name, size in (("model-a", 1024), ("model-b", 2048)):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (d / "model.safetensors").write_bytes(b"0" * size)
    return tmp_path


@pytest.fixture
def pool(mock_model_dir):
    pool = _make_pool()
    pool.discover_models(str(mock_model_dir))
    return pool


def _load(pool, model_id, *, last_access, pinned=False, in_use=0, active=False):
    """Fabricate a loaded entry without running a real load."""
    entry = pool._entries[model_id]
    engine = MagicMock(spec=[])
    engine.stop = AsyncMock()
    engine.abort_all_requests = AsyncMock()
    engine.has_active_requests = MagicMock(return_value=active)
    entry.engine = engine
    entry.last_access = last_access
    entry.is_pinned = pinned
    entry.in_use = in_use
    return entry


class TestPolicyTextCoversEveryMechanism:
    """The stated policy names each mechanism that implements it."""

    MECHANISMS = [
        "_find_lru_victim",
        "_evict_idle_lru_for_prefill",
        "_find_lru_prefill_eviction_victim",
        "check_ttl_expirations",
        "request_unload",
        "unload_if_idle_unpinned",
        "_unload_other_dflash_engines",
        "_mark_pending_unload_locked",
        "_find_pending_unload_ready_locked",
        "_entry_is_quiescent",
        "shutdown",
    ]

    def test_policy_constant_exists_and_names_each_protection(self):
        for word in ("is_pinned", "in_use", "is_loading", "last_access"):
            assert word in EVICTION_POLICY

    def test_policy_names_each_trigger(self):
        for phrase in (
            "admission",
            "prefill",
            "TTL",
            "request_unload",
            "unload_if_idle_unpinned",
            "DFlash",
            "shutdown",
            "hot_cache_budget",
        ):
            assert phrase in EVICTION_POLICY

    def test_each_policy_mechanism_exists_on_the_pool(self):
        for name in self.MECHANISMS:
            assert callable(getattr(EnginePool, name)), name


class TestProtections:
    """Protections: pinned, leased, busy, and loading entries are never victims."""

    def test_protected_entries_are_never_lru_victims(self, pool):
        # model-a carries every protection at once and is also the oldest.
        _load(pool, "model-a", last_access=50, pinned=True, in_use=1, active=True)
        _load(pool, "model-b", last_access=200)
        assert pool._find_lru_victim() == "model-b"

    @pytest.mark.parametrize(
        "kwargs",
        [{"pinned": True}, {"in_use": 1}, {"active": True}],
        ids=["pinned", "lease", "active-requests"],
    )
    def test_each_protection_alone_exempts(self, pool, kwargs):
        _load(pool, "model-a", last_access=50, **kwargs)
        _load(pool, "model-b", last_access=200)
        assert pool._find_lru_victim() == "model-b"

    def test_oldest_last_access_is_the_victim(self, pool):
        _load(pool, "model-a", last_access=200)
        _load(pool, "model-b", last_access=50)
        assert pool._find_lru_victim() == "model-b"

    def test_no_victim_when_everything_is_protected(self, pool):
        _load(pool, "model-a", last_access=50, pinned=True)
        _load(pool, "model-b", last_access=100, in_use=2)
        assert pool._find_lru_victim() is None


class TestPendingUnloadDrain:
    """Trigger 4: explicit unload drains busy engines deterministically."""

    def test_ready_scan_picks_oldest_quiescent(self, pool):
        a = _load(pool, "model-a", last_access=200)
        b = _load(pool, "model-b", last_access=50)
        a.pending_unload_reason = b.pending_unload_reason = "test"
        a.pending_unload_allow_pinned = b.pending_unload_allow_pinned = True
        assert pool._find_pending_unload_ready_locked() == "model-b"

    def test_pinned_entry_waits_for_allow_pinned_marker(self, pool):
        a = _load(pool, "model-a", last_access=50, pinned=True)
        a.pending_unload_reason = "test"
        # Pin honoured while the marker does not opt out.
        assert pool._find_pending_unload_ready_locked() is None
        a.pending_unload_allow_pinned = True
        assert pool._find_pending_unload_ready_locked() == "model-a"

    def test_busy_entry_is_not_ready(self, pool):
        a = _load(pool, "model-a", last_access=50, active=True)
        a.pending_unload_reason = "test"
        a.pending_unload_allow_pinned = True
        assert pool._find_pending_unload_ready_locked() is None

    @pytest.mark.asyncio
    async def test_request_unload_quiescent_unloads_now(self, pool):
        _load(pool, "model-a", last_access=50)
        assert await pool.request_unload("model-a") is True
        assert pool._entries["model-a"].engine is None

    @pytest.mark.asyncio
    async def test_explicit_unload_overrides_pin(self, pool):
        _load(pool, "model-a", last_access=50, pinned=True)
        assert await pool.request_unload("model-a") is True
        assert pool._entries["model-a"].engine is None

    @pytest.mark.asyncio
    async def test_request_unload_busy_marks_pending_and_blocks_acquires(self, pool):
        _load(pool, "model-a", last_access=50, in_use=1)
        assert await pool.request_unload("model-a", reason="row-test") is False
        entry = pool._entries["model-a"]
        assert entry.pending_unload_reason == "row-test"
        assert entry.abort_requested is True
        with pytest.raises(ModelBusyError):
            await pool.get_engine("model-a")


class TestOpportunisticUnload:
    """Trigger 5: unload_if_idle_unpinned only unloads idle, unpinned entries."""

    @pytest.mark.asyncio
    async def test_pinned_idle_entry_is_not_unloaded(self, pool):
        _load(pool, "model-a", last_access=50, pinned=True)
        assert await pool.unload_if_idle_unpinned("model-a") is False
        assert pool._entries["model-a"].engine is not None

    @pytest.mark.asyncio
    async def test_busy_entry_refreshes_last_access_instead(self, pool):
        entry = _load(pool, "model-a", last_access=50, active=True)
        with patch("time.time", return_value=900.0):
            assert await pool.unload_if_idle_unpinned("model-a") is False
        assert entry.last_access == 900.0
        assert entry.engine is not None

    @pytest.mark.asyncio
    async def test_idle_unpinned_entry_unloads(self, pool):
        _load(pool, "model-a", last_access=50)
        assert await pool.unload_if_idle_unpinned("model-a") is True
        assert pool._entries["model-a"].engine is None


class TestTtlSweep:
    """Trigger 3: TTL unloads idle models past their timeout, never busy ones."""

    def _settings_manager(self, ttl):
        manager = MagicMock()
        settings = MagicMock()
        settings.ttl_seconds = ttl
        manager.get_settings.return_value = settings
        return manager

    @pytest.mark.asyncio
    async def test_global_fallback_applies_when_model_ttl_is_none(self, pool):
        _load(pool, "model-a", last_access=100.0)
        with patch("time.time", return_value=200.0):
            expired = await pool.check_ttl_expirations(
                self._settings_manager(None), global_idle_timeout_seconds=60
            )
        assert expired == ["model-a"]
        assert pool._entries["model-a"].engine is None

    @pytest.mark.asyncio
    async def test_per_model_ttl_beats_global(self, pool):
        _load(pool, "model-a", last_access=100.0)
        with patch("time.time", return_value=200.0):
            expired = await pool.check_ttl_expirations(
                self._settings_manager(300), global_idle_timeout_seconds=60
            )
        assert expired == []

    @pytest.mark.asyncio
    async def test_busy_entry_refreshes_instead_of_unloading(self, pool):
        entry = _load(pool, "model-a", last_access=100.0, active=True)
        with patch("time.time", return_value=200.0):
            expired = await pool.check_ttl_expirations(self._settings_manager(60))
        assert expired == []
        assert entry.last_access == 200.0

    @pytest.mark.asyncio
    async def test_suppress_ttl_disables_the_sweep(self, pool):
        _load(pool, "model-a", last_access=100.0)
        pool._suppress_ttl = True
        with patch("time.time", return_value=99999.0):
            expired = await pool.check_ttl_expirations(
                self._settings_manager(1), global_idle_timeout_seconds=1
            )
        assert expired == []
        assert pool._entries["model-a"].engine is not None
