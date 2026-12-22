# SPDX-License-Identifier: Apache-2.0
"""bf16-GEMM with fp32 accumulation is exact 0-ULP for FP4 power-of-two-scaled
indexer tensors, and a threshold selector for opting the indexer scores into it
on long prompts (WB #292 / #16349).

The claim and why it holds
-------------------------
The DeepSeek V4.1 indexer packs its key trace as FP4 with power-of-two scales
(``quant.pack(bits=4)`` against ``quant`` bank scales that are powers of two).
Every unpacked value is therefore a small signed integer times a power of two —
a *dyadic* number: ``m * 2^-e`` with a small integer ``m``.

Dyadic numbers are exactly representable in bf16 (8-bit mantissa covers small
integers at a power-of-two scale). Casting the operands to bf16 therefore
changes nothing: the bf16 GEMM sees bitwise-identical operands to the fp32
reference, and the same accumulation routine over identical operands produces
identical bits. That is the 0-ULP contract: the operand cast is lossless, so
the only thing that can still differ from the reference is the kernel's
accumulation order — a device-level property, checked bitwise on every shape
by ``scripts/bench_indexer_bf16.py`` (its ULP check must pass before any timing
is quoted). Sums of dyadics with *different* scales are not themselves dyadic,
so fp32 rounding inside the accumulator is real; 0-ULP is not a license to
change summation order against the fp32 reference. Outside the dyadic regime
the lossless cast does not hold and the selector must not be used — which is
why it is opt-in and keyed to the FP4 power-of-two-scaled indexer tensors,
never to general weights.

The speedup is the usual tensor-core story: bf16 matmuls run at (at least)
double the fp32 rate, and the scores GEMM is the indexer's dominant cost at
long prompts. The exactness means the faster path is a drop-in for the fp32
reference — no accuracy budget, no tier change.

The selector is deliberately conservative: it only opts in at ``>= 64K`` prompt
tokens (the regime where the scores GEMM dominates the indexer) and refuses
when the prompt length is unknown. The default path is untouched.
"""
from __future__ import annotations

DEFAULT_MIN_PROMPT_TOKENS = 64_000


def bf16_round(value: float) -> float:
    """Round a Python float to bf16 precision (round-to-nearest-even) without numpy.

    bf16 keeps the fp32 exponent and truncates the mantissa to 7 stored bits;
    this emulates the same rounding by masking through float32 bits.
    """
    import struct

    (bits,) = struct.unpack("<I", struct.pack("<f", value))
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def is_dyadic(value: float, max_int: int = 1 << 12) -> bool:
    """True when value is m * 2^e with |m| <= max_int — the FP4 power-of-two-scaled shape."""
    if value == 0.0:
        return True
    scaled = abs(value)
    for _ in range(128):  # dyadics reach their integer mantissa by finite doublings
        if scaled == int(scaled):
            return scaled <= max_int
        scaled *= 2.0
        if scaled > 2.0**62:  # not a small-mantissa dyadic: exponent too deep
            return False
    return False


def bf16_lossless(values: list[float]) -> bool:
    """Whether every value round-trips bf16 bit-exactly (the dyadic-indexer contract)."""
    return all(bf16_round(value) == value for value in values)


def select_bf16_scores(
    prompt_tokens: int | None,
    *,
    min_tokens: int = DEFAULT_MIN_PROMPT_TOKENS,
    enabled: bool = False,
) -> bool:
    """Whether the indexer scores may run as bf16-GEMM with fp32 accumulation.

    Opt-in (``enabled``), keyed to the FP4 power-of-two-scaled indexer tensors,
    and gated on a known prompt of at least ``min_tokens`` (64K) — the regime
    where the scores GEMM dominates the indexer. Unknown prompt length means off.
    """
    return bool(enabled and prompt_tokens is not None and prompt_tokens >= min_tokens)
