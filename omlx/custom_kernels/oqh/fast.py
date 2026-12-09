"""oQh kernels.

A weight row stores uniform codes in MLX affine packing and one scale,
``w = scale * (q - (2**bits - 1) / 2)``, in a basis rotated by a signed block
Walsh-Hadamard on the input axis. Producer ops (norms, activations, the gated
norm) write their output in that basis, so the matrix products need no extra
pass. Decode uses the native GEMVs; many rows go through the stock quantized
matmul with unit scales, so NAX is used where the hardware has it.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from .._loader import load_extension, native_stream_kwargs

_ext, _IMPORT_ERROR = load_extension(__package__, Path(__file__).parent)


def has_native() -> bool:
    return _ext is not None


def is_native_available() -> bool:
    return has_native()


def import_error() -> Exception | None:
    return _IMPORT_ERROR


def _require():
    if _ext is None:
        raise RuntimeError(f"oQh native extension unavailable: {_IMPORT_ERROR}")
    return _ext


# Without the native extension the kernels run through mx.fast.metal_kernel;
# backends that translate MSL (e.g. the Omarchy Vulkan backend) then run them
# directly. The GEMV side needs no kernel at all: it decomposes onto the stock
# quantized matmuls.

_ROTATE_SRC = """
  const uint tid = thread_index_in_threadgroup;
  const uint tg = threadgroup_position_in_grid.x;
  const uint lane = thread_index_in_simdgroup;
  const size_t base = size_t(tg) * BLK + tid * 4;
  const int col = (int(tg) % (L / BLK)) * BLK + int(tid) * 4;

  threadgroup float sh[BLK];
  float v[4];
  for (int j = 0; j < 4; ++j) {
    v[j] = float(a[base + j]) * float(sg[col + j]);
  }

  {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
  }
  for (ushort s = 1; s < 32 && s * 4 < BLK; s <<= 1) {
    const bool up = (lane & s) != 0;
    for (int j = 0; j < 4; ++j) {
      const float p = simd_shuffle_xor(v[j], s);
      v[j] = up ? (p - v[j]) : (v[j] + p);
    }
  }
  if (BLK == 256) {
    for (int j = 0; j < 4; ++j) {
      sh[tid * 4 + j] = v[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < 4; ++j) {
      const uint e = tid * 4 + j;
      const float p = sh[e ^ 128];
      v[j] = (e & 128) != 0 ? (p - v[j]) : (v[j] + p);
    }
  }
  const float scale = metal::precise::rsqrt(float(BLK));
  for (int j = 0; j < 4; ++j) {
    out[base + j] = static_cast<T>(v[j] * scale);
  }
"""

_rotate_kernel = None


def _get_rotate_kernel():
    global _rotate_kernel
    if _rotate_kernel is None:
        _rotate_kernel = mx.fast.metal_kernel(
            "oqh_rotate",
            ["a", "sg", "L"],
            ["out"],
            header="#include <metal_stdlib>\nusing namespace metal;\n",
            source=_ROTATE_SRC,
        )
    return _rotate_kernel


def _rotate_fallback(x, signs, block: int, stream):
    xf = mx.contiguous(mx.reshape(x, (-1,)))
    sg = mx.contiguous(mx.reshape(signs, (-1,)))
    (out,) = _get_rotate_kernel()(
        inputs=[xf, sg, x.shape[-1]],
        template=[("T", x.dtype), ("BLK", block)],
        grid=(xf.shape[0] // 4, 1, 1),
        threadgroup=(block // 4, 1, 1),
        output_shapes=[xf.shape],
        output_dtypes=[x.dtype],
        **({"stream": stream} if stream is not None else {}),
    )
    return mx.reshape(out, x.shape)


def _swiglu(a, b, limit):
    af = a.astype(mx.float32)
    bf = b.astype(mx.float32)
    if limit is None:
        return (af / (1 + mx.exp(-af))) * bf
    sig = mx.where(af > 0, 1 / (1 + mx.exp(-af)), mx.exp(af) / (1 + mx.exp(af)))
    return (mx.minimum(af, limit) * sig) * mx.clip(bf, -limit, limit)


def qmv(
    x: mx.array,
    w: mx.array,
    rscale: mx.array,
    bits: int,
    w_b: mx.array | None = None,
    rscale_b: mx.array | None = None,
    stream=None,
) -> mx.array:
    """One matrix-vector product per row of x. w: [N, K * bits / 32] uint32, rscale: [N].

    With ``w_b`` / ``rscale_b`` (e.g. up next to gate) one call returns [..., 2N].
    """
    if _ext is not None:
        return _ext.qmv(
            x, w, rscale, bits, w_b, rscale_b, **native_stream_kwargs(stream)
        )
    ya = qmm(x, w, rscale, bits, stream=stream)
    if w_b is None:
        return ya
    yb = qmm(x, w_b, rscale_b, bits, stream=stream)
    return mx.concatenate([ya, yb], axis=-1)


def gather_qmv(
    x: mx.array,
    w: mx.array,
    rscale: mx.array,
    indices: mx.array,
    bits: int,
    w_b: mx.array | None = None,
    rscale_b: mx.array | None = None,
    stream=None,
) -> mx.array:
    """Routed experts: x has 1 row (shared) or one row per index. Returns [P, N],
    or [P, 2N] with ``w_b`` / ``rscale_b`` as in qmv."""
    if _ext is not None:
        return _ext.gather_qmv(
            x, w, rscale, indices, bits, w_b, rscale_b, **native_stream_kwargs(stream)
        )
    ya = gather_qmm(x, w, rscale, indices, bits, stream=stream)
    if w_b is None:
        return ya
    yb = gather_qmm(x, w_b, rscale_b, indices, bits, stream=stream)
    return mx.concatenate([ya, yb], axis=-1)


_UNIT_VIEWS: dict = {}


def unit_view(w: mx.array, bits: int, dtype) -> tuple[mx.array, mx.array, int]:
    """All-ones scales and -center biases, shared by every weight of one shape and bit width."""
    k = w.shape[-1] * 32 // bits
    gs = next(g for g in (128, 64, 32) if k % g == 0)
    key = (tuple(w.shape[:-1]), k, gs, bits, dtype)
    view = _UNIT_VIEWS.get(key)
    if view is None:
        center = float((1 << bits) - 1) / 2.0
        shape = (*w.shape[:-1], k // gs)
        view = (mx.ones(shape, dtype), mx.full(shape, -center, dtype))
        _UNIT_VIEWS[key] = view
    return view[0], view[1], gs


# Up to this width the row scale rides in the stock kernel's group scale and
# bias. The bias -center * rscale rounds to the activation dtype; above 5 bits
# that error grows past a few percent of the rounding step, so wider codes keep
# unit scales and multiply the output.
_FOLD_MAX_BITS = 5


def _row_view(w, rscale, bits: int, dtype):
    """Group scales and biases that carry each row's scale."""
    k = w.shape[-1] * 32 // bits
    gs = next(g for g in (128, 64, 32) if k % g == 0)
    center = float((1 << bits) - 1) / 2.0
    scales = mx.broadcast_to(
        mx.expand_dims(rscale.astype(dtype), -1), (*rscale.shape, k // gs)
    )
    return scales, scales * -center, gs


def qmm(x: mx.array, w: mx.array, rscale: mx.array, bits: int, stream=None) -> mx.array:
    """Many rows of x (prefill) through the stock quantized_matmul."""
    if bits <= _FOLD_MAX_BITS:
        s, b, gs = _row_view(w, rscale, bits, x.dtype)
        return mx.quantized_matmul(
            x, w, s, b, transpose=True, group_size=gs, bits=bits, stream=stream
        )
    s1, b1, gs = unit_view(w, bits, x.dtype)
    y = mx.quantized_matmul(
        x, w, s1, b1, transpose=True, group_size=gs, bits=bits, stream=stream
    )
    return y * rscale


def gather_qmm(
    x: mx.array,
    w: mx.array,
    rscale: mx.array,
    indices: mx.array,
    bits: int,
    sorted_indices: bool = False,
    stream=None,
) -> mx.array:
    """Routed experts for many rows through the stock gather_qmm. w: [E, N, ...], rscale: [E, N]."""
    if bits <= _FOLD_MAX_BITS:
        s, b, gs = _row_view(w, rscale, bits, x.dtype)
        return mx.gather_qmm(
            x,
            w,
            s,
            b,
            rhs_indices=indices,
            transpose=True,
            group_size=gs,
            bits=bits,
            sorted_indices=sorted_indices,
            stream=stream,
        )
    s1, b1, gs = unit_view(w, bits, x.dtype)
    y = mx.gather_qmm(
        x,
        w,
        s1,
        b1,
        rhs_indices=indices,
        transpose=True,
        group_size=gs,
        bits=bits,
        sorted_indices=sorted_indices,
        stream=stream,
    )
    return y * mx.expand_dims(rscale[indices], -2)


def rmsnorm_had(x, weight, signs, eps: float, stream=None):
    """(rotated, plain): RMSNorm(x) * weight as MLX rounds it, and its 256-block rotation."""
    if _ext is not None:
        rot, plain = _ext.rmsnorm_had(
            x, weight, signs, eps, **native_stream_kwargs(stream)
        )
        return rot, plain
    plain = mx.fast.rms_norm(x, weight, eps, stream=stream)
    return _rotate_fallback(plain, signs, 256, stream), plain


def act_split_had(y, signs, block: int, limit=None, stream=None) -> mx.array:
    """y holds gate | up halves: rotated silu(gate) * up.

    With ``limit``, the clamped SwiGLU silu(min(gate, limit)) * clamp(up, -limit, limit).
    """
    if _ext is not None:
        return _ext.act_split_had(
            y, signs, block, limit, **native_stream_kwargs(stream)
        )
    n = y.shape[-1] // 2
    return _rotate_fallback(
        _swiglu(y[..., :n], y[..., n:], limit), signs, block, stream
    )


def act_pair_had(a, b, signs, block: int, limit=None, stream=None) -> mx.array:
    """act_split_had for gate and up as two separate inputs."""
    if _ext is not None:
        return _ext.act_pair_had(
            a, b, signs, block, limit, **native_stream_kwargs(stream)
        )
    return _rotate_fallback(_swiglu(a, b, limit), signs, block, stream)


def gnorm_had(x, z, weight, signs, eps: float, block: int, stream=None):
    """(rotated, plain) of the gated RMSNorm over 128-wide heads."""
    if _ext is not None:
        rot, plain = _ext.gnorm_had(
            x, z, weight, signs, eps, block, **native_stream_kwargs(stream)
        )
        return rot, plain
    heads = x.shape[-1] // 128
    xh = mx.reshape(x, (*x.shape[:-1], heads, 128))
    zh = mx.reshape(z, (*z.shape[:-1], heads, 128))
    ss = (xh.astype(mx.float32) ** 2).mean(axis=-1, keepdims=True)
    inv = mx.rsqrt(ss + eps)
    n = (xh.astype(mx.float32) * inv * weight.astype(mx.float32)).astype(x.dtype)
    zf = zh.astype(mx.float32)
    g = (n * (zf / (1 + mx.exp(-zf)))).astype(z.dtype)
    plain = mx.reshape(g, x.shape)
    return _rotate_fallback(plain, signs, block, stream), plain


def rotate(x, signs, block: int, stream=None) -> mx.array:
    """The input rotation alone, for callers that pass an unrotated activation."""
    if _ext is not None:
        return _ext.rotate(x, signs, block, **native_stream_kwargs(stream))
    return _rotate_fallback(x, signs, block, stream)
