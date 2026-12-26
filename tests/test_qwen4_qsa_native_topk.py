"""Lossless native Qwen4 QSA FP32 top-512 regression tests."""

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from omlx.custom_kernels.sparse_index import fast

TOPK = 512


def _native_available() -> bool:
    return fast.is_native_available() and fast.has_symbol("qsa_topk_indices")


def _reference_indices(scores: mx.array) -> mx.array:
    return mx.argpartition(scores, kth=-TOPK, axis=-1)[..., -TOPK:]


def _sorted_sets(indices: mx.array) -> mx.array:
    return mx.sort(indices.astype(mx.int32), axis=-1)


@pytest.mark.skipif(
    not _native_available(),
    reason="native Qwen4 QSA top-k ABI is unavailable",
)
@pytest.mark.parametrize("blocks", [12_500, 25_000])
def test_qwen4_qsa_topk_matches_argpartition_at_50k_100k_equivalent(blocks):
    """50K/100K tokens at Qwen4's four-token compression ratio.

    The prefill caller skips its sort, so rows must come back ascending.
    """
    rng = np.random.default_rng(41 + blocks)
    scores = rng.standard_normal((1, 4, blocks), dtype=np.float32)
    actual = fast.qsa_topk_indices(mx.array(scores))
    expected = _reference_indices(mx.array(scores))
    mx.eval(actual, expected)

    assert actual.shape == (1, 4, TOPK)
    assert actual.dtype == mx.uint32
    assert mx.array_equal(actual.astype(mx.int32), _sorted_sets(expected)).item()


@pytest.mark.skipif(
    not _native_available(),
    reason="native Qwen4 QSA top-k ABI is unavailable",
)
def test_qwen4_qsa_topk_cutoff_ties_match_argpartition_membership():
    """MLX keeps the highest indices when a tie crosses the top-k cutoff."""
    scores = np.full((1, 1, 2048), -4.0, dtype=np.float32)
    tie_indices = np.arange(200, 1600, dtype=np.int32)
    strict_indices = np.concatenate(
        (
            np.arange(0, 73, dtype=np.int32),
            np.arange(1800, 1887, dtype=np.int32),
        )
    )
    scores[0, 0, tie_indices] = np.float32(0.5)
    scores[0, 0, strict_indices] = np.float32(1.0)

    actual = fast.qsa_topk_indices(mx.array(scores))
    reference = _reference_indices(mx.array(scores))
    mx.eval(actual, reference)

    tie_budget = TOPK - strict_indices.size
    expected = np.sort(np.concatenate((strict_indices, tie_indices[-tie_budget:])))
    actual_set = np.sort(np.asarray(actual, dtype=np.uint32)[0, 0])
    reference_set = np.sort(np.asarray(reference, dtype=np.uint32)[0, 0])
    np.testing.assert_array_equal(actual_set, expected)
    np.testing.assert_array_equal(actual_set, reference_set)


@pytest.mark.skipif(
    not _native_available(),
    reason="native Qwen4 QSA top-k ABI is unavailable",
)
def test_qwen4_qsa_topk_treats_signed_zero_as_one_numeric_tie():
    scores = np.empty((1, 1, 1024), dtype=np.float32)
    scores[..., ::2] = np.float32(-0.0)
    scores[..., 1::2] = np.float32(0.0)
    actual = fast.qsa_topk_indices(mx.array(scores))
    reference = _reference_indices(mx.array(scores))
    mx.eval(actual, reference)
    assert mx.array_equal(_sorted_sets(actual), _sorted_sets(reference)).item()


@pytest.mark.skipif(
    not _native_available(),
    reason="native Qwen4 QSA top-k ABI is unavailable",
)
@pytest.mark.parametrize("sentinel", [float("-inf"), np.finfo(np.float32).min])
def test_qwen4_qsa_topk_matches_causal_sentinel_rows(sentinel):
    """Sentinels sort below valid ties and keep MLX's tie membership."""
    blocks = 2048
    valid_counts = (257, 513, 617, 1025, 1537)
    scores = np.full((1, len(valid_counts), blocks), sentinel, dtype=np.float32)
    # Exact zero bands exercise QSA's ReLU ties at the same time as the mask.
    for row, valid in enumerate(valid_counts):
        scores[0, row, :valid] = np.float32(0.0)

    actual = fast.qsa_topk_indices(mx.array(scores))
    reference = _reference_indices(mx.array(scores))
    mx.eval(actual, reference)

    assert mx.array_equal(_sorted_sets(actual), _sorted_sets(reference)).item()
    actual_np = np.asarray(actual, dtype=np.uint32)[0]
    for row, valid in enumerate(valid_counts):
        if valid >= TOPK:
            assert np.all(actual_np[row] < valid)
            expected = np.arange(valid - TOPK, valid, dtype=np.uint32)
        else:
            # The ranked branch is discarded by QSA's canonical short-row
            # selection, but the native primitive itself still matches MLX:
            # every valid zero plus the highest-index sentinel ties.
            expected = np.concatenate(
                (
                    np.arange(valid, dtype=np.uint32),
                    np.arange(blocks - (TOPK - valid), blocks, dtype=np.uint32),
                )
            )
        np.testing.assert_array_equal(np.sort(actual_np[row]), expected)


@pytest.mark.skipif(
    not _native_available(),
    reason="native Qwen4 QSA top-k ABI is unavailable",
)
@pytest.mark.parametrize("blocks", [512, 513, 515, 1001, 2051])
def test_fp32_topk_unaligned_row_widths_and_exact_k_match_reference(blocks):
    """Multi-row odd widths cover all mod-4 row alignments and K == TOPK."""
    rng = np.random.default_rng(700 + blocks)
    scores = rng.standard_normal((1, 5, blocks), dtype=np.float32)

    qsa_actual = fast.qsa_topk_indices(mx.array(scores))
    qsa_expected = _sorted_sets(_reference_indices(mx.array(scores)))
    mx.eval(qsa_actual, qsa_expected)
    assert mx.array_equal(qsa_actual.astype(mx.int32), qsa_expected).item()

    if fast.has_symbol("fp32_topk_indices"):
        ds_actual = fast.fp32_topk_indices(mx.array(scores[0]), TOPK)
        mx.eval(ds_actual)
        assert mx.array_equal(ds_actual.astype(mx.int32), qsa_expected[0]).item()


@pytest.mark.skipif(
    not _native_available(),
    reason="native Qwen4 QSA top-k ABI is unavailable",
)
def test_fp32_topk_resolves_22bit_collisions_and_cross_block_ties():
    """Exercise Pass 3 (low-10-bit differences) and tie policies across 1024-wide blocks."""
    blocks = 3075
    rng = np.random.default_rng(911)
    base_val = np.float32(1.5)
    # Row 0: distinct values sharing the top 22 IEEE-754 bits (low-10-bit order).
    # Row 1: exact ties spanning multiple 1024-element emit blocks.
    scores = np.full((2, blocks), np.float32(-2.0), dtype=np.float32)
    base_bits = np.uint32(base_val.view(np.uint32)) & np.uint32(0xFFFFFC00)
    low_bits = rng.integers(0, 1024, size=blocks, dtype=np.uint32)
    scores[0] = (base_bits | low_bits).view(np.float32)

    strict_idx = np.array([3, 1023, 1024, 2047, 2048, 3074], dtype=np.int32)
    tie_idx = np.setdiff1d(np.arange(100, 2900, 2, dtype=np.int32), strict_idx)
    scores[1, tie_idx] = base_val
    scores[1, strict_idx] = np.float32(2.0)

    qsa_actual = fast.qsa_topk_indices(mx.array(scores[None]))
    qsa_expected = _sorted_sets(_reference_indices(mx.array(scores[None])))
    mx.eval(qsa_actual, qsa_expected)
    assert mx.array_equal(qsa_actual.astype(mx.int32), qsa_expected).item()

    if fast.has_symbol("fp32_topk_indices"):
        ds_actual = fast.fp32_topk_indices(mx.array(scores), TOPK)
        mx.eval(ds_actual)
        ds_np = np.asarray(ds_actual, dtype=np.uint32)
        tie_budget = TOPK - strict_idx.size
        # Row 0: lowest-index ties when low_bits collide.
        order0 = np.lexsort((np.arange(blocks), -scores[0].astype(np.float64)))
        np.testing.assert_array_equal(ds_np[0], np.sort(order0[:TOPK]))
        # Row 1: lowest-index tie members across block boundaries.
        expected1 = np.sort(np.concatenate((strict_idx, tie_idx[:tie_budget])))
        np.testing.assert_array_equal(ds_np[1], expected1)


@pytest.mark.skipif(
    not _native_available(),
    reason="native Qwen4 QSA top-k ABI is unavailable",
)
@pytest.mark.parametrize(
    ("scores", "topk"),
    [
        (mx.zeros((2, 1, 512), dtype=mx.float32), 512),
        (mx.zeros((1, 512), dtype=mx.float32), 512),
        (mx.zeros((1, 1, 512), dtype=mx.float16), 512),
        (mx.zeros((1, 1, 511), dtype=mx.float32), 512),
        (mx.zeros((1, 1, 512), dtype=mx.float32), 256),
    ],
)
def test_qwen4_qsa_topk_fails_closed_outside_fixed_contract(scores, topk):
    with pytest.raises(ValueError, match="qsa_topk_indices"):
        fast.qsa_topk_indices(scores, topk)
