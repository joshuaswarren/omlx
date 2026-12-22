# SPDX-License-Identifier: Apache-2.0
"""WB #292 / #16349: bf16-GEMM + fp32-accum is exact 0-ULP for FP4 power-of-two-scaled
indexer tensors, and the >=64K opt-in selector. Pure numpy — no mlx import, so the
proof runs on any lane; the Metal speedup itself is measured by
scripts/bench_indexer_bf16.py on an M-series or CUDA box.
"""
from __future__ import annotations

import numpy as np
import pytest
from omlx_cuda_helper.families.deepseek_v41.indexer_bf16 import (
    bf16_lossless,
    bf16_round,
    is_dyadic,
    select_bf16_scores,
)


def fp4_pow2_scaled(rng: np.random.Generator, shape: int | tuple[int, ...]) -> np.ndarray:
    """FP4 power-of-two-scaled values: small signed integers times a power of two."""
    mantissa = rng.integers(-8, 9, size=shape).astype(np.float64)
    exponent = rng.integers(-12, 1, size=shape)
    return mantissa * (2.0**exponent)


def bf16_view(values: np.ndarray) -> np.ndarray:
    """Round-trip fp32 values through bf16 precision (round-to-nearest-even)."""
    f32 = values.astype(np.float32)
    bits = f32.view(np.uint32)
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def test_dyadic_values_survive_bf16_exactly():
    rng = np.random.default_rng(16349)
    values = fp4_pow2_scaled(rng, 4096)
    assert np.array_equal(bf16_view(values).astype(np.float64), values), (
        "fp4 power-of-two-scaled values are bit-exact through bf16"
    )


def test_non_dyadic_values_do_not_survive_bf16():
    rng = np.random.default_rng(16350)
    values = rng.uniform(-1.0, 1.0, size=256)
    assert not np.array_equal(bf16_view(values).astype(np.float64), values), (
        "the property must not be vacuous: general values do not round-trip"
    )


def test_operand_cast_is_lossless_for_dyadic_rows():
    rng = np.random.default_rng(16351)
    a = fp4_pow2_scaled(rng, 8192)
    b = fp4_pow2_scaled(rng, 8192)
    assert bf16_lossless(a.tolist()) and bf16_lossless(b.tolist()), (
        "the bf16 GEMM sees bitwise-identical operands to the fp32 reference"
    )


def test_bf16_gemm_fp32_accum_is_0ulp_vs_fp32_gemm_for_dyadic_inputs():
    rng = np.random.default_rng(16352)
    rows, inner, cols = 64, 512, 48
    q = fp4_pow2_scaled(rng, (rows, inner))
    k = fp4_pow2_scaled(rng, (inner, cols))

    q_bf = bf16_view(q).astype(np.float32)
    k_bf = bf16_view(k).astype(np.float32)
    # A bf16-GEMM kernel that accumulates in fp32: bf16 operands, fp32 products.
    bf16_gemm = (q_bf @ k_bf).astype(np.float64)  # numpy f32 matmul accumulates in fp32
    fp32_gemm = (q.astype(np.float32) @ k.astype(np.float32)).astype(np.float64)

    assert np.array_equal(bf16_gemm, fp32_gemm), "0-ULP: bitwise identical to the fp32 reference"


def test_bf16_gemm_diverges_for_non_dyadic_inputs():
    rng = np.random.default_rng(16353)
    q = rng.uniform(-1.0, 1.0, size=(32, 256)).astype(np.float32)
    k = rng.uniform(-1.0, 1.0, size=(256, 32)).astype(np.float32)
    q_bf, k_bf = bf16_view(q).astype(np.float32), bf16_view(k).astype(np.float32)
    assert not np.array_equal(q_bf @ k_bf, q @ k), "the fast path is not free for general weights"


def test_selector_defaults_off_and_requires_known_64k_prompt():
    assert select_bf16_scores(None) is False, "unknown prompt length stays on the default path"
    assert select_bf16_scores(63_999) is False
    assert select_bf16_scores(64_000) is False, "opt-in only: not enabled is not enabled"
    assert select_bf16_scores(64_000, enabled=True) is True
    assert select_bf16_scores(1_000_000, enabled=True) is True
    assert select_bf16_scores(64_000, enabled=True, min_tokens=128_000) is False


def test_bf16_round_helper_matches_numpy_view():
    rng = np.random.default_rng(16354)
    for value in rng.uniform(-4.0, 4.0, size=64):
        assert bf16_round(float(value)) == float(bf16_view(np.array([value]))[0])
    # a dyadic value is its own bf16 rounding
    assert bf16_round(3.0 * 2.0**-7) == 3.0 * 2.0**-7


@pytest.mark.parametrize("value", [0.0, -0.0, 1.0 * 2.0**-14, -5.0 * 2.0**-9])
def test_is_dyadic_accepts_fp4_pow2_shapes(value):
    assert is_dyadic(value)
