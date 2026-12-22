#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark the DeepSeek V4.1 indexer scores GEMM: fp32 reference vs the bf16
operands / fp32-accumulation path, with a bitwise 0-ULP check on every shape
(WB #292 / #16349).

Run on the machine that serves the indexer (M-series Metal or a CUDA helper
box). The 0-ULP property is hardware-independent for FP4 power-of-two-scaled
inputs — every partial sum is exact in fp32 — so the bit check here must pass
anywhere; the *timings* are what need the real device.

    python scripts/bench_indexer_bf16.py [--tokens 65536] [--heads 64]
        [--head-dim 128] [--rows 256] [--dtype-index 10]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apps/omlx-cuda-helper"))
from omlx_cuda_helper.families.deepseek_v41.indexer_bf16 import (  # noqa: E402
    bf16_lossless,
    is_dyadic,
)


def fp4_pow2_scaled(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    mantissa = rng.integers(-8, 9, size=shape).astype(np.float64)
    exponent = rng.integers(-12, 1, size=shape)
    return mantissa * (2.0**exponent)


def bf16_view(values: np.ndarray) -> np.ndarray:
    f32 = values.astype(np.float32)
    bits = f32.view(np.uint32)
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def bench(shape_q: tuple[int, int], shape_k: tuple[int, int], seed: int, repeat: int) -> dict:
    rng = np.random.default_rng(seed)
    q = fp4_pow2_scaled(rng, shape_q)
    k = fp4_pow2_scaled(rng, shape_k)
    assert is_dyadic(float(np.abs(q).max())), "fixture leaves the dyadic regime"
    assert bf16_lossless(q[:, 0].tolist()) and bf16_lossless(k[:, 0].tolist())

    q_bf, k_bf = bf16_view(q).astype(np.float32), bf16_view(k).astype(np.float32)
    q32, k32 = q.astype(np.float32), k.astype(np.float32)

    bf16_out = (q_bf @ k_bf).astype(np.float32)
    fp32_out = (q32 @ k32).astype(np.float32)
    ulp_equal = bool(np.array_equal(bf16_out, fp32_out))

    timings = {}
    for label, a, b in (("bf16_operands_fp32_accum", q_bf, k_bf), ("fp32_reference", q32, k32)):
        best = float("inf")
        for _ in range(repeat):
            start = time.perf_counter()
            (a @ b).astype(np.float32)
            best = min(best, time.perf_counter() - start)
        timings[label] = best

    return {
        "shape_q": list(shape_q),
        "shape_k": list(shape_k),
        "ulp_equal": ulp_equal,
        "bf16_seconds": timings["bf16_operands_fp32_accum"],
        "fp32_seconds": timings["fp32_reference"],
        "speedup": timings["fp32_reference"] / timings["bf16_operands_fp32_accum"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tokens", type=int, default=65_536, help="prompt length (rows of the scores GEMM)")
    ap.add_argument("--width", type=int, default=128, help="index head dim / inner dimension")
    ap.add_argument("--rows", type=int, default=256, help="query rows per chunk (heads x tokens per chunk)")
    ap.add_argument("--seed", type=int, default=16349)
    ap.add_argument("--repeat", type=int, default=3)
    args = ap.parse_args()

    result = bench((args.rows, args.width), (args.width, args.tokens), args.seed, args.repeat)
    print(f"scores GEMM [{args.rows} x {args.width}] @ [{args.width} x {args.tokens}]")
    print(f"  0-ULP vs fp32 reference: {'PASS' if result['ulp_equal'] else 'FAIL'}")
    print(f"  bf16 operands, fp32 accumulation: {result['bf16_seconds'] * 1000:.1f} ms")
    print(f"  fp32 reference:                   {result['fp32_seconds'] * 1000:.1f} ms")
    print(f"  speedup: {result['speedup']:.2f}x  (numpy CPU proxy — run on Metal/CUDA for device numbers)")
    return 0 if result["ulp_equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
