"""Linux /dev/accel (omarchy-ane KMD) fp16 transport for the hybrid CPU leg.

The macOS build of this package splits a projection's fp16 rows onto
Accelerate through a native Metal extension. On Linux hosts carrying the
experimental ANE kernel module the same fp16 leg can run on the Neural Engine
through the raw task-descriptor ABI: one canonical 512x256 fp16 tile GEMV,
weights packed once per tile program, activations rewritten per call.

Userspace port of the omarchy-ane parity runtime (ane-runtime.py), same
authors, Apache-2.0.
"""

from __future__ import annotations

import base64
import ctypes
import mmap
import os
import threading
import time
import weakref
import zlib
from fcntl import ioctl

import mlx.core as mx
import numpy as np

_ACCEL_PATH = "/dev/accel/accel0"

_TILE_ROWS = 512
_TILE_COLS = 256
_ANE_TILE_COUNT = 0x20
_DRM_ANE_BO_INIT = 0x41
_DRM_ANE_BO_FREE = 0x42
_DRM_ANE_SUBMIT = 0x43
_TD_SIZE = 0x274
_WEIGHT_OFFSET = 0x274
_WEIGHT_BYTES = 0x80000
_SRC_BYTES = 0x4000
_OUT_BYTES = 0x8000
_OUT_ALLOC = 0x10000
_WAIT_S = 1.0
_SPIN_ITERS = 256
# Marker written past the tile's output region: the HW only fills _OUT_BYTES,
# so the flag can never collide with a real fp16 result (e.g. +inf 0x7c00).
_SENTINEL = b"\x00\x7c"

# BTSP task descriptor for the canonical 512x256 fp16 tile GEMV, frozen from
# the omarchy-ane operation builder (gemm_btsp). zlib + base85.
_DESCRIPTOR_B85 = (
    "c-rmIA#%b{5XSNEK~oGOvH}r0tq(4uBAtmq<{V5F3K>uwp$F*&a2yDMYj^XKDN_(I$"
    "o_wsFPrzW$!sE(1DWRswHC+kc=4&+%WFAErhah@hce#L`p&c(KLx86*$9n~F|=xt4b%8QiB"
    "*dpty(m)I*QNUk-uA4cnk8w{*&Uko_=rorTRVlUH6je#m;G56yalC4ApGovg~rr0JE%nZP0D"
    "zs=O>i-7bBS+~!oD3%u8Ryf-`T-D-T+yjQyMI!RCdlw}p3cDnqXvn;>$D*ylh00000000000"
    "0000000000002sU-$t+5i5E"
)
_DESCRIPTOR = zlib.decompress(base64.b85decode(_DESCRIPTOR_B85))


class _BoInit(ctypes.Structure):
    _fields_ = [
        ("handle", ctypes.c_uint32),
        ("pad", ctypes.c_uint32),
        ("size", ctypes.c_uint64),
        ("offset", ctypes.c_uint64),
    ]


class _BoFree(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint32), ("pad", ctypes.c_uint32)]


class _Submit(ctypes.Structure):
    _fields_ = [
        ("tsk_size", ctypes.c_uint64),
        ("td_count", ctypes.c_uint32),
        ("td_size", ctypes.c_uint32),
        ("handles", ctypes.c_uint32 * _ANE_TILE_COUNT),
        ("btsp_handle", ctypes.c_uint32),
        ("pad", ctypes.c_uint32),
    ]


def _iowr(nr: int, size: int) -> int:
    return (3 << 30) | (0x64 << 8) | (size << 16) | nr


_IOCTL_BO_INIT = _iowr(_DRM_ANE_BO_INIT, ctypes.sizeof(_BoInit))
_IOCTL_BO_FREE = _iowr(_DRM_ANE_BO_FREE, ctypes.sizeof(_BoFree))
_IOCTL_SUBMIT = _iowr(_DRM_ANE_SUBMIT, ctypes.sizeof(_Submit))


class _Buffer:
    def __init__(self, fd: int, size: int):
        self.fd = fd
        self.size = size
        self.bo = _BoInit(size=size)
        ioctl(fd, _IOCTL_BO_INIT, self.bo)
        try:
            self.map = mmap.mmap(
                fd,
                size,
                mmap.MAP_SHARED,
                mmap.PROT_READ | mmap.PROT_WRITE,
                offset=self.bo.offset,
            )
        except BaseException:
            ioctl(fd, _IOCTL_BO_FREE, _BoFree(handle=self.bo.handle))
            raise
        self.closed = False

    def write(self, data: bytes) -> None:
        if len(data) > self.size:
            raise ValueError(f"buffer overflow: {len(data)} > {self.size}")
        self.map.seek(0)
        self.map.write(data)

    def close(self) -> None:
        if self.closed:
            return
        self.map.close()
        ioctl(self.fd, _IOCTL_BO_FREE, _BoFree(handle=self.bo.handle))
        self.closed = True


def _pack_weights(matrix: np.ndarray, out: np.ndarray) -> None:
    packed = matrix.reshape(16, 32, 256).transpose(0, 2, 1).reshape(16, -1)
    out.reshape(-1, 16384)[:16, 6 : 6 + 256 * 32] = packed


class _Device:
    def __init__(self, path: str = _ACCEL_PATH):
        self.fd = os.open(path, os.O_RDWR)

    def buffer(self, size: int) -> _Buffer:
        return _Buffer(self.fd, size)

    def open_tile(self, weights: np.ndarray):
        packed = np.zeros(_WEIGHT_BYTES // 2, dtype=np.float16)
        _pack_weights(weights, packed)
        command = bytearray(_WEIGHT_OFFSET + packed.nbytes)
        command[: len(_DESCRIPTOR)] = _DESCRIPTOR
        command[_WEIGHT_OFFSET:] = packed.tobytes()
        bufs = []
        try:
            cmd = self.buffer(len(command))
            bufs.append(cmd)
            out = self.buffer(_OUT_ALLOC)
            bufs.append(out)
            src = self.buffer(_SRC_BYTES)
            bufs.append(src)
            btsp = self.buffer(len(_DESCRIPTOR))
            bufs.append(btsp)
            cmd.write(bytes(command))
            btsp.write(bytes(_DESCRIPTOR))
        except BaseException:
            for buf in bufs:
                buf.close()
            raise
        request = _Submit(
            tsk_size=_TD_SIZE,
            td_count=1,
            td_size=_TD_SIZE,
            btsp_handle=btsp.bo.handle,
            pad=0,
        )
        request.handles[0] = cmd.bo.handle
        request.handles[4] = out.bo.handle
        request.handles[5] = src.bo.handle
        return _TileProgram(self.fd, cmd, out, src, btsp, request)

    def close(self) -> None:
        os.close(self.fd)


class _TileProgram:
    __slots__ = ("fd", "cmd", "out", "src", "btsp", "request")

    def __init__(self, fd, cmd, out, src, btsp, request):
        self.fd = fd
        self.cmd = cmd
        self.out = out
        self.src = src
        self.btsp = btsp
        self.request = request

    def eval(self, activation: np.ndarray) -> np.ndarray:
        source = np.zeros(_SRC_BYTES // 2, dtype=np.float16)
        source[: _TILE_COLS * 32 : 32] = activation
        self.src.write(source.tobytes())
        self.out.map[_OUT_BYTES : _OUT_BYTES + 2] = _SENTINEL
        ioctl(self.fd, _IOCTL_SUBMIT, self.request)
        deadline = time.monotonic() + _WAIT_S
        spins = 0
        while self.out.map[_OUT_BYTES : _OUT_BYTES + 2] == _SENTINEL:
            if time.monotonic() >= deadline:
                raise TimeoutError("ANE output was not written before timeout")
            spins += 1
            if spins > _SPIN_ITERS:
                time.sleep(1e-4)
        self.out.map.seek(0)
        raw = self.out.map.read(_OUT_BYTES)
        return np.frombuffer(raw, dtype=np.float16)[: _TILE_ROWS * 32 : 32].copy()

    def close(self) -> None:
        for buf in (self.cmd, self.out, self.src, self.btsp):
            buf.close()


class _WeightProgram:
    def __init__(self, device: _Device, weights: np.ndarray):
        rows, cols = weights.shape
        self.rows = rows
        self.col_tiles = (cols + _TILE_COLS - 1) // _TILE_COLS
        self.tiles: list[list[_TileProgram]] = []
        padded = np.zeros((_TILE_ROWS, _TILE_COLS), dtype=np.float16)
        try:
            for r0 in range(0, rows, _TILE_ROWS):
                row_tiles = []
                for c0 in range(0, cols, _TILE_COLS):
                    padded.fill(0)
                    r = min(_TILE_ROWS, rows - r0)
                    c = min(_TILE_COLS, cols - c0)
                    padded[:r, :c] = weights[r0 : r0 + r, c0 : c0 + c]
                    row_tiles.append(device.open_tile(padded.copy()))
                self.tiles.append(row_tiles)
        except BaseException:
            self.close()
            raise

    def gemv(self, activation: np.ndarray) -> np.ndarray:
        out = np.zeros(self.rows, dtype=np.float32)
        act = np.zeros(_TILE_COLS, dtype=np.float16)
        for ri, row_tiles in enumerate(self.tiles):
            r0 = ri * _TILE_ROWS
            acc = np.zeros(_TILE_ROWS, dtype=np.float32)
            for ci, tile in enumerate(row_tiles):
                c0 = ci * _TILE_COLS
                act.fill(0)
                c = min(_TILE_COLS, activation.shape[0] - c0)
                act[:c] = activation[c0 : c0 + c]
                acc += tile.eval(act).astype(np.float32)
            r = min(_TILE_ROWS, self.rows - r0)
            out[r0 : r0 + r] = acc[:r]
        return out

    def close(self) -> None:
        for row_tiles in self.tiles:
            for tile in row_tiles:
                tile.close()
        self.tiles.clear()


_device: _Device | None = None
_device_lock = threading.Lock()
_weight_programs: dict[int, _WeightProgram] = {}
_programs_lock = threading.Lock()


def _get_device() -> _Device:
    global _device
    with _device_lock:
        if _device is None:
            _device = _Device()
        return _device


def _drop_program(key: int, program: _WeightProgram) -> None:
    with _programs_lock:
        if _weight_programs.get(key) is program:
            del _weight_programs[key]
    program.close()


def available() -> bool:
    """Whether the omarchy-ane device node can be opened on this host."""
    try:
        fd = os.open(_ACCEL_PATH, os.O_RDWR)
    except OSError:
        return False
    os.close(fd)
    return True


def shutdown() -> None:
    """Close every cached weight program and the device fd."""
    global _device
    with _programs_lock:
        programs = list(_weight_programs.values())
        _weight_programs.clear()
    for program in programs:
        program.close()
    with _device_lock:
        device, _device = _device, None
    if device is not None:
        device.close()


def _program_for(cpu_weight: mx.array) -> _WeightProgram:
    key = id(cpu_weight)
    with _programs_lock:
        program = _weight_programs.get(key)
        if program is None:
            weights = np.asarray(cpu_weight, dtype=np.float16)
            program = _WeightProgram(_get_device(), weights)
            _weight_programs[key] = program
            weakref.finalize(cpu_weight, _drop_program, key, program)
    return program


def cpu_fp16_affine_qmm_t(
    x: mx.array,
    cpu_weight: mx.array,
    gpu_weight: mx.array,
    gpu_scales: mx.array,
    gpu_biases: mx.array,
    bits: int,
    variant: int = 8,
    group_size: int = 128,
    cpu_threads: int = 0,
    cpu_shared_resource: bool = False,
) -> mx.array:
    """CPU-leg fp16 rows on the ANE plus the affine qmm leg on the GPU."""
    K = x.shape[-1]
    M = x.size // K
    cpu_n = cpu_weight.shape[0]
    gpu_n = gpu_weight.shape[0]
    if (
        M <= 0
        or cpu_n <= 0
        or gpu_n <= 0
        or x.ndim < 2
        or x.dtype not in (mx.float16, mx.bfloat16)
        or cpu_weight.ndim != 2
        or cpu_weight.dtype != mx.float16
        or cpu_weight.shape[1] != K
        or gpu_weight.ndim != 2
        or gpu_weight.dtype != mx.uint32
        or gpu_weight.shape[1] * 32 != K * bits
        or gpu_scales.dtype != x.dtype
        or gpu_scales.shape != gpu_biases.shape
        or gpu_scales.shape[0] != gpu_n
        or gpu_scales.shape[1] != K // group_size
        or bits not in (4, 5, 6, 8)
        or group_size not in (64, 128)
        or variant != 8
        or cpu_n % 64
        or gpu_n % 64
    ):
        raise RuntimeError("CPU/GPU fp16 hybrid qmm shape mismatch.")
    y_gpu = mx.quantized_matmul(
        x,
        gpu_weight,
        scales=gpu_scales,
        biases=gpu_biases,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode="affine",
    )
    if M == 1:
        act = np.asarray(x.reshape(K).astype(mx.float16))
        y_np = _program_for(cpu_weight).gemv(act)
        y_cpu = mx.array(y_np.astype(np.float32)).astype(x.dtype)
    else:
        with mx.stream(mx.cpu):
            y_cpu = (
                x.astype(mx.float32) @ cpu_weight.astype(mx.float32).T
            ).astype(x.dtype)
    y_cpu = y_cpu.reshape(*x.shape[:-1], cpu_n)
    return mx.concatenate([y_cpu, y_gpu], axis=-1)
